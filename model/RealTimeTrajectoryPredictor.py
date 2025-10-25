import os
import json
import torch
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import re
import time
from datetime import datetime
import cv2

from transformers import (
    AutoConfig,
    AutoModelForSeq2SeqLM,
    AutoTokenizer
)
from accelerate import Accelerator

from utils.converter import batch_text2traj, batch_traj2txt
from utils.config import get_exp_config, DotDict
from model.ego_agent import PredictiveEgoAgent
from utils.memory_bank import MemoryBank


class RealTimeTrajectoryPredictor:
    
    def __init__(self, config_path=None, checkpoint_path=None, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        if config_path:
            self.cfg = DotDict(get_exp_config(config_path).__dict__)
        else:
            self.cfg = DotDict({
                'obs_len': 8,
                'pred_len': 12,
                'max_target_length': 128,
                'num_beams': 3,
                'two_stage': True,
                'iterative_prediction': False,
                'max_iterations': 3,
                'checkpoint_path': './checkpoints',
                'checkpoint_name': 'LMTraj',
                'dataset_name': 'eth',
                'training_mode': 'ego'
            })
        
        if not hasattr(self.cfg, 'obs_len') or self.cfg.obs_len is None:
            self.cfg.obs_len = 8
        
        if not hasattr(self.cfg, 'pred_len') or self.cfg.pred_len is None:
            self.cfg.pred_len = 12
        
        if checkpoint_path:
            self.checkpoint_path = checkpoint_path
        else:
            self.checkpoint_path = os.path.join(
                self.cfg.checkpoint_path, 
                self.cfg.checkpoint_name
            )
        
        self.accelerator = Accelerator()
        self.load_model()
        self.memory_bank = MemoryBank()
        self.ego_agent = PredictiveEgoAgent(
            cfg=self.cfg,
            model=self.model,
            tokenizer=self.tokenizer,
            memory_bank=self.memory_bank
        )
        
        self.prediction_count = 0
        self.total_time = 0
        self.last_update_time = time.time()
        
        self.prediction_colors = [
            (0, 255, 0),      # 绿色
            (0, 255, 255),    # 黄色
            (255, 0, 255),    # 粉色
            (255, 255, 0),    # 青色
            (128, 0, 128),    # 紫色
            (0, 165, 255),    # 橙色
        ]
    
    def load_model(self):
        try:
            print(f"Loading model from {self.checkpoint_path}")
            
            # 首先检查文件是否存在
            if not os.path.exists(self.checkpoint_path):
                print(f"Warning: Checkpoint path {self.checkpoint_path} does not exist")
                raise FileNotFoundError(f"Checkpoint path {self.checkpoint_path} does not exist")
            
            # 加载tokenizer
            print("Loading tokenizer...")
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.checkpoint_path,
                use_fast=False,  # 强制使用慢速tokenizer以避免add_prefix_space警告
                local_files_only=True  # 确保只使用本地文件
            )
            
            # 加载config
            print("Loading config...")
            config = AutoConfig.from_pretrained(self.checkpoint_path)
            
            # 加载模型
            print("Loading model...")
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                self.checkpoint_path,
                config=config,
                local_files_only=True
            )
            
            self.model.eval()
            self.model.to(self.device)
            print("Model loaded successfully")
            
        except Exception as e:
            print(f"Error loading model: {str(e)}")
            print("Falling back to default T5 model...")
            
            # 这里保持原有的fallback逻辑
            from transformers import PreTrainedTokenizerFast, T5Config, T5ForConditionalGeneration
            
            self.tokenizer = PreTrainedTokenizerFast(
                tokenizer_file=None,
                bos_token="<s>",
                eos_token="</s>",
                unk_token="<unk>",
                pad_token="<pad>",
                cls_token="<cls>",
                sep_token="<sep>",
                mask_token="<mask>",
                model_max_length=512
            )
            
            config = T5Config(
                vocab_size=32100,
                d_model=512,
                d_kv=64,
                d_ff=2048,
                num_layers=6,
                num_heads=8,
                relative_attention_num_buckets=32,
                dropout_rate=0.1,
                layer_norm_epsilon=1e-6,
                initializer_factor=1.0,
                feed_forward_proj="relu",
                is_encoder_decoder=True,
                use_cache=True,
                pad_token_id=0,
                eos_token_id=1,
                decoder_start_token_id=0
            )
            
            self.model = T5ForConditionalGeneration(config)
            self.model.eval()
            self.model.to(self.device)
            print("Default T5 model initialized")
    
    def predict_single(self, obs_traj, ped_id=None, scene_id=None, frame_id=None):
        start_time = time.time()
        
        # 添加调试输出
        print(f"=== predict_single called ===")
        print(f"ped_id: {ped_id}, scene_id: {scene_id}, frame_id: {frame_id}")
        print(f"obs_traj type: {type(obs_traj)}, shape: {getattr(obs_traj, 'shape', 'No shape')}")
        print(f"obs_traj content: {obs_traj}")
        
        if not self.validate_trajectory(obs_traj, self.cfg.obs_len):
            print(f"Trajectory validation failed!")
            pred_trajectory = self._simple_prediction(obs_traj, self.cfg.pred_len)
            return pred_trajectory
        
        # 确保数据类型正确
        if isinstance(obs_traj, list):
            obs_traj = np.array(obs_traj)
            print(f"Converted list to numpy array: {obs_traj.shape}")
        
        # 确保数据精度
        obs_traj = obs_traj.astype(np.float32)
        print(f"Final obs_traj shape: {obs_traj.shape}, dtype: {obs_traj.dtype}")
        
        motion_pattern = self.analyze_motion_pattern(obs_traj)
        print(f"Motion pattern: {motion_pattern}")
        
        if motion_pattern == "high_speed_linear":
            print("Using physics-based prediction")
            pred_trajectory = self.physics_based_prediction(
                obs_traj, 
                self.cfg.pred_len,
                decay_factor=0.98
            )
        else:
            if self.cfg.iterative_prediction:
                print("Using iterative prediction")
                pred_trajectory = self.ego_agent.predict_trajectory(
                    ego_obs=obs_traj,
                    neighbors_obs=np.array([]),
                    scene_id=scene_id or "unknown",
                    frame=frame_id or 0,
                    ego_id=ped_id or 0
                )
            elif self.cfg.two_stage:
                print("Using two-stage prediction")
                pred_trajectory = self.ego_agent.predict_trajectory(
                    ego_obs=obs_traj,
                    neighbors_obs=np.array([]),
                    scene_id=scene_id or "unknown",
                    frame=frame_id or 0,
                    ego_id=ped_id or 0
                )
            else:
                print("Using single-stage prediction")
                pred_trajectory = self.single_stage_prediction(obs_traj)
        
        print(f"Raw prediction shape: {getattr(pred_trajectory, 'shape', 'No shape')}")
        print(f"Raw prediction content: {pred_trajectory}")
        
        if motion_pattern != "high_speed_linear":
            if not self.check_direction_consistency(obs_traj, pred_trajectory):
                print("Direction inconsistency detected, correcting...")
                corrected_pred = self.correct_direction_inconsistency(obs_traj, pred_trajectory)
                if corrected_pred is not None and len(corrected_pred) == self.cfg.pred_len:
                    pred_trajectory = corrected_pred
                    print("Direction corrected")
        
        if pred_trajectory is None or len(pred_trajectory) != self.cfg.pred_len:
            print("Prediction invalid, using simple fallback")
            pred_trajectory = self._simple_prediction(obs_traj, self.cfg.pred_len)
        
        print(f"Final prediction shape: {getattr(pred_trajectory, 'shape', 'No shape')}")
        self.update_performance_stats(start_time)
        
        return pred_trajectory
    
    def predict_batch(self, batch_obs_trajs, ped_ids=None, scene_ids=None, frame_ids=None):
        predictions = []
        
        for i, obs_traj in enumerate(batch_obs_trajs):
            ped_id = ped_ids[i] if ped_ids and i < len(ped_ids) else None
            scene_id = scene_ids[i] if scene_ids and i < len(scene_ids) else None
            frame_id = frame_ids[i] if frame_ids and i < len(frame_ids) else None
            
            pred = self.predict_single(obs_traj, ped_id, scene_id, frame_id)
            predictions.append(pred)
        
        return predictions
    
    def single_stage_prediction(self, obs_traj):
        print("=== single_stage_prediction called ===")
        print(f"Input obs_traj shape: {obs_traj.shape}")
        
        input_text = f"My positions: {batch_traj2txt([obs_traj])[0]}\n"
        input_text += f"Predict my next {self.cfg.pred_len} steps trajectory:"
        
        print(f"Input text: {input_text}")
        
        inputs = self.tokenizer(input_text, return_tensors="pt").to(self.device)
        print(f"Tokenized inputs: {inputs}")
        
        max_length = 128
        

        num_beams = 2
        
        try:
            # 检查模型是否支持生成配置
            generation_kwargs = {
                "max_length": max_length,
                "num_beams": num_beams,
                "early_stopping": True
            }
            
            # 对于某些版本的 transformers，需要额外的参数
            if hasattr(self.model, 'generation_config'):
                if self.model.generation_config is None:
                    from transformers import GenerationConfig
                    self.model.generation_config = GenerationConfig()
                
                # 设置生成配置
                self.model.generation_config.max_length = max_length
                self.model.generation_config.num_beams = num_beams
                self.model.generation_config.early_stopping = True
                
                generation_kwargs.update({
                    "generation_config": self.model.generation_config
                })
            
            print(f"Generation kwargs: {generation_kwargs}")
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    **generation_kwargs
                )
            
            pred_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            print(f"Generated text: {pred_text}")
            
            if "My predicted trajectory:" in pred_text:
                start_idx = pred_text.find("My predicted trajectory:") + len("My predicted trajectory:")
                traj_text = pred_text[start_idx:].split("\n")[0].strip()
                pred_trajectory = batch_text2traj([traj_text], self.cfg.pred_len, 2)[0]
                print(f"Parsed trajectory from text: {pred_trajectory}")
            else:
                print("No predicted trajectory found in text, trying to extract numbers...")
                try:
                    numbers = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", pred_text)
                    print(f"Extracted numbers: {numbers}")
                    if numbers:
                        coords = [float(x) for x in numbers]
                        if len(coords) >= 2 * self.cfg.pred_len:
                            pred_trajectory = np.array(coords[:2 * self.cfg.pred_len]).reshape(-1, 2)
                        else:
                            pred_trajectory = None
                    else:
                        pred_trajectory = None
                except Exception as e:
                    print(f"Error extracting numbers: {str(e)}")
                    pred_trajectory = None
            
            return pred_trajectory
            
        except Exception as e:
            print(f"Error in model generation: {str(e)}")
            import traceback
            traceback.print_exc()
            
            # 使用简单回退方法
            print("Using fallback prediction method")
            return self._simple_prediction(obs_traj, self.cfg.pred_len)
    
    def validate_trajectory(self, traj, expected_len):
        print(f"=== validate_trajectory called ===")
        print(f"Input traj type: {type(traj)}, expected_len: {expected_len}")
        
        if traj is None:
            print("Trajectory is None")
            return False
        
        if not isinstance(traj, np.ndarray):
            print(f"Trajectory is not numpy array: {type(traj)}")
            return False
        
        print(f"Trajectory shape: {traj.shape}")
        
        if len(traj.shape) != 2 or traj.shape[1] != 2:
            print(f"Invalid trajectory shape: {traj.shape}")
            return False
        
        if expected_len is not None and len(traj) != expected_len:
            print(f"Trajectory length mismatch: {len(traj)} != {expected_len}")
            return False
        
        if np.isnan(traj).any() or np.isinf(traj).any():
            print("Trajectory contains NaN or Inf values")
            return False
        
        print("Trajectory validation passed")
        return True
    
    def analyze_motion_pattern(self, traj):
        if len(traj) < 3:
            return "unknown"
        
        speeds = []
        directions = []
        for i in range(1, len(traj)):
            dx = traj[i][0] - traj[i - 1][0]
            dy = traj[i][1] - traj[i - 1][1]
            speed = np.sqrt(dx ** 2 + dy ** 2)
            speeds.append(speed)
            
            if speed > 0:
                direction = np.arctan2(dy, dx)
                directions.append(direction)
        
        avg_speed = np.mean(speeds)
        speed_std = np.std(speeds)
        
        direction_changes = 0
        if len(directions) > 1:
            for i in range(1, len(directions)):
                angle_diff = abs(directions[i] - directions[i - 1])
                if angle_diff > np.pi:
                    angle_diff = 2 * np.pi - angle_diff
                
                if angle_diff > np.pi / 6:
                    direction_changes += 1
        
        if avg_speed > 0.8 and speed_std < 0.2 and direction_changes < 2:
            return "high_speed_linear"
        elif avg_speed < 0.3:
            return "low_speed"
        elif direction_changes > len(traj) / 3:
            return "turning"
        else:
            return "variable"
    
    def physics_based_prediction(self, obs, pred_len, decay_factor=0.98):
        if len(obs) < 2:
            return np.zeros((pred_len, 2))
        
        last_obs = obs[-1]
        second_last = obs[-2]
        vx = last_obs[0] - second_last[0]
        vy = last_obs[1] - second_last[1]
        
        pred = []
        for i in range(pred_len):
            current_decay = decay_factor ** (i + 1)
            pred_point = [
                last_obs[0] + vx * (i + 1) * current_decay,
                last_obs[1] + vy * (i + 1) * current_decay
            ]
            pred.append(pred_point)
        
        return np.array(pred)
    
    def check_direction_consistency(self, obs, pred):
        if len(obs) < 2 or len(pred) < 1:
            return True
        
        last_obs = obs[-1]
        second_last = obs[-2]
        avg_vx = last_obs[0] - second_last[0]
        avg_vy = last_obs[1] - second_last[1]
        
        pred_start = pred[0]
        pred_vx = pred_start[0] - last_obs[0]
        pred_vy = pred_start[1] - last_obs[1]
        
        dot_product = avg_vx * pred_vx + avg_vy * pred_vy
        
        if dot_product < 0:
            return False
        return True
    
    def correct_direction_inconsistency(self, obs, pred):
        if len(obs) < 2 or len(pred) < 1:
            return pred
        
        last_obs = obs[-1]
        second_last = obs[-2]
        avg_vx = last_obs[0] - second_last[0]
        avg_vy = last_obs[1] - second_last[1]
        
        corrected_pred = []
        for i in range(len(pred)):
            corrected_point = [
                last_obs[0] + avg_vx * (i + 1),
                last_obs[1] + avg_vy * (i + 1)
            ]
            corrected_pred.append(corrected_point)
        
        return np.array(corrected_pred)
    
    def _simple_prediction(self, obs_traj, pred_len):
        if pred_len is None:
            pred_len = 12
        
        if obs_traj is None or len(obs_traj) == 0:
            return np.zeros((pred_len, 2))
        
        if len(obs_traj) < 2:
            velocity = np.array([0.5, 0.0])
        else:
            velocity = (obs_traj[-1] - obs_traj[-2])
        
        last_pos = obs_traj[-1]
        pred_traj = np.array([last_pos + velocity * (t + 1) for t in range(pred_len)])
        return pred_traj
    
    def draw_predictions(self, frame, predictions):
        if not predictions or frame is None:
            return frame
            
        annotated_frame = frame.copy()
        
        for ped_id, pred_data in predictions.items():
            pred_traj = pred_data['trajectory']
            if pred_traj is None or len(pred_traj) == 0:
                continue
                
            color_idx = ped_id % len(self.prediction_colors)
            color = self.prediction_colors[color_idx]
            
            points = []
            for point in pred_traj:
                points.append((int(point[0]), int(point[1])))
                
            for i in range(1, len(points)):
                cv2.line(annotated_frame, points[i-1], points[i], color, 2)
                
            if len(points) > 0:
                cv2.circle(annotated_frame, points[0], 5, color, -1)
                cv2.circle(annotated_frame, points[-1], 5, (0, 0, 255), -1)
                
                label = f"Ped {ped_id} Pred"
                cv2.putText(annotated_frame, label, (points[0][0], points[0][1] - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                
                steps_label = f"{len(pred_traj)} steps"
                cv2.putText(annotated_frame, steps_label, (points[-1][0], points[-1][1] + 15), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        
        return annotated_frame
    
    def update_performance_stats(self, start_time):
        elapsed_time = time.time() - start_time
        self.prediction_count += 1
        self.total_time += elapsed_time
        
        current_time = time.time()
        if current_time - self.last_update_time > 5.0:
            avg_time = self.total_time / self.prediction_count if self.prediction_count > 0 else 0
            fps = 1.0 / avg_time if avg_time > 0 else 0
            print(f"Prediction performance: {avg_time*1000:.2f}ms per prediction, {fps:.1f} FPS")
            self.last_update_time = current_time
    
    def get_performance_stats(self):
        avg_time = self.total_time / self.prediction_count if self.prediction_count > 0 else 0
        fps = 1.0 / avg_time if avg_time > 0 else 0
        
        return {
            "total_predictions": self.prediction_count,
            "total_time": self.total_time,
            "average_time": avg_time,
            "fps": fps
        }
    
    def reset_stats(self):
        self.prediction_count = 0
        self.total_time = 0
        self.last_update_time = time.time()


def test_predictor():
    predictor = RealTimeTrajectoryPredictor(
        config_path="./config/config-meter.json",
        checkpoint_path="./checkpoints/LMTraj"
    )
    
    test_obs_traj = np.array([
        [1.0, 2.0], [1.2, 2.1], [1.4, 2.3], [1.6, 2.5],
        [1.8, 2.7], [2.0, 2.9], [2.2, 3.1], [2.4, 3.3]
    ])
    
    start_time = time.time()
    prediction = predictor.predict_single(test_obs_traj, ped_id=1, scene_id="test", frame_id=100)
    elapsed_time = time.time() - start_time
    
    print(f"Prediction completed in {elapsed_time*1000:.2f}ms")
    print(f"Input trajectory: {test_obs_traj}")
    print(f"Predicted trajectory: {prediction}")
    
    test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    test_predictions = {
        1: {'trajectory': prediction, 'steps': 12, 'timestamp': datetime.now()}
    }
    annotated_frame = predictor.draw_predictions(test_frame, test_predictions)
    cv2.imwrite("test_prediction.png", annotated_frame)
    print("Test prediction image saved as 'test_prediction.png'")
    
    batch_obs_trajs = [test_obs_traj, test_obs_traj + 0.5]
    start_time = time.time()
    predictions = predictor.predict_batch(
        batch_obs_trajs, 
        ped_ids=[1, 2], 
        scene_ids=["test", "test"], 
        frame_ids=[100, 101]
    )
    elapsed_time = time.time() - start_time
    
    print(f"Batch prediction completed in {elapsed_time*1000:.2f}ms")
    for i, pred in enumerate(predictions):
        print(f"Prediction {i+1}: {pred}")
    
    stats = predictor.get_performance_stats()
    print(f"Performance statistics: {stats}")


if __name__ == "__main__":
    test_predictor()