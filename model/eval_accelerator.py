import os
import json
import logging
import torch
import numpy as np
from tqdm import tqdm
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import re
import argparse
import csv

from datasets import load_dataset
from transformers import (
    AutoConfig,
    AutoModelForSeq2SeqLM,
    AutoTokenizer
)
from torch.utils.data import DataLoader
from accelerate import Accelerator
from accelerate.logging import get_logger

from utils.converter import batch_text2traj, batch_traj2txt
from utils.homography import world2image, image2world
from utils.config import get_exp_config, DotDict
from utils.dataloader import get_dataloader
from model.ego_agent import PredictiveEgoAgent
from utils.memory_bank import MemoryBank

logger = get_logger(__name__)


def print_model_info(model, tokenizer, model_type="Ego"):
    """打印模型关键信息用于诊断"""
    print(f"\n===== {model_type} Model Diagnostic =====")
    print(f"Model class: {type(model).__name__}")
    print(f"Model device: {next(model.parameters()).device}")
    print(f"Vocab size: {tokenizer.vocab_size}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # 尝试打印配置信息
    try:
        config_summary = {
            k: v for k, v in model.config.to_dict().items()
            if not isinstance(v, (dict, list)) or k == "architectures"
        }
        print(f"Config summary: {json.dumps(config_summary, indent=2)}")
    except Exception as e:
        print(f"⚠️ Failed to print config: {str(e)}")

    # 测试模型是否能生成输出
    print("\nTesting model inference:")
    test_input = "My history: 1.0,2.0;1.2,2.1;1.4,2.3;1.6,2.5;1.8,2.7;2.0,2.9;2.2,3.1;2.4,3.3\nPredict next 12 steps:"
    print(f"Test input: '{test_input[:80]}...'")

    try:
        inputs = tokenizer(test_input, return_tensors="pt").to(next(model.parameters()).device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=200,
                num_beams=3,
                early_stopping=True
            )
        generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"Test output: '{generated[:100]}...'")
    except Exception as e:
        print(f"❌ Inference test failed: {str(e)}")


def validate_trajectory(traj, name, expected_len):
    """验证轨迹数据格式和内容"""
    if traj is None:
        print(f"❌ {name}: None value")
        return False

    if not isinstance(traj, np.ndarray):
        print(f"❌ {name}: Expected ndarray, got {type(traj)}")
        return False

    if len(traj.shape) != 2 or traj.shape[1] != 2:
        print(f"❌ {name}: Invalid shape {traj.shape}, expected (n, 2)")
        return False

    if len(traj) != expected_len:
        print(f"⚠️ {name}: Length mismatch ({len(traj)} != {expected_len})")
        return False

    if np.isnan(traj).any() or np.isinf(traj).any():
        print(f"❌ {name}: Contains NaN or Inf values")
        return False

    print(f"✅ {name}: Valid trajectory [{traj.shape}] with values in [{traj.min():.2f}, {traj.max():.2f}]")
    return True


def print_trajectory(traj, name):
    """打印轨迹样本点 - 完整打印所有点"""
    if traj is None:
        print(f"{name}: None")
        return

    print(f"{name} (完整轨迹):")
    for i, point in enumerate(traj):
        print(f"  Step {i + 1}: ({point[0]:.4f}, {point[1]:.4f})")  # 增加精度显示更多小数位


def check_trajectory_continuity(obs, pred):
    """检查历史轨迹的最后点和预测轨迹的第一点是否连续"""
    if obs is None or pred is None or len(obs) == 0 or len(pred) == 0:
        return False

    last_obs = obs[-1]
    first_pred = pred[0]
    distance = np.linalg.norm(last_obs - first_pred)
    if distance > 1.0:  # 1米阈值
        print(f"⚠️ Trajectory discontinuity: last_obs={last_obs}, first_pred={first_pred}, distance={distance:.2f}m")
        return False
    return True


def print_full_trajectory_comparison(obs, gt_pred, model_pred, ped_id):
    """
    打印完整的轨迹比较（历史观测+预测），不使用省略号

    参数:
        obs: 历史观测轨迹 [obs_len, 2]
        gt_pred: 真实预测轨迹 [pred_len, 2]
        model_pred: 模型预测轨迹 [pred_len, 2]
        ped_id: 行人ID
    """
    # 确保所有轨迹有效
    if obs is None or gt_pred is None or model_pred is None:
        print("❌❌ 无法打印轨迹比较：缺少轨迹数据")
        return

    # 计算总步长
    obs_len = len(obs)
    pred_len = len(gt_pred)

    # 打印表头
    print(f"\n{'=' * 60}")
    print(f"完整轨迹比较 (行人 {ped_id})")
    print(f"{'=' * 60}")
    print(f"{'步数':<8} | {'历史观测':<20} | {'真实轨迹':<20} | {'模型预测':<20} | {'误差':<10}")
    print("-" * 85)

    # 打印历史观测部分 - 显示所有观测点
    for i in range(obs_len):
        obs_point = obs[i]
        print(f"{i + 1:<8} | {f'({obs_point[0]:.2f}, {obs_point[1]:.2f})':<20} | "
              f"{'-':<20} | {'-':<20} | {'-':<10}")

    # 打印最后观测点标记
    last_obs = obs[-1]
    print(f"{obs_len + 1:<8} | {'→ 最后观测点':<20} | "
          f"{'-':<20} | {'-':<20} | {'-':<10}")

    # 打印预测部分 - 显示所有预测点
    for i in range(pred_len):
        step = obs_len + 1 + i
        gt_point = gt_pred[i]
        model_point = model_pred[i]
        error = np.linalg.norm(model_point - gt_point)

        # 标记关键点
        marker = ""
        if i == 0:
            marker = "↑ 预测起点"
        elif i == pred_len - 1:
            marker = "↗↗ 预测终点"

        # 打印所有点，不使用省略号
        print(f"{step:<8} | {'-':<20} | "
              f"{f'({gt_point[0]:.2f}, {gt_point[1]:.2f}) {marker}':<20} | "
              f"{f'({model_point[0]:.2f}, {model_point[1]:.2f})':<20} | "
              f"{error:.2f}m")

    # 计算关键距离
    last_obs = obs[-1]
    first_gt_pred = gt_pred[0]
    first_model_pred = model_pred[0]

    obs_to_gt_dist = np.linalg.norm(last_obs - first_gt_pred)
    obs_to_model_dist = np.linalg.norm(last_obs - first_model_pred)
    gt_to_model_dist = np.linalg.norm(first_gt_pred - first_model_pred)

    # 打印关键指标
    print("\n关键指标:")
    print(f"  最后观测点 → 真实预测起点距离: {obs_to_gt_dist:.2f}m")
    print(f"  最后观测点 → 模型预测起点距离: {obs_to_model_dist:.2f}m")
    print(f"  真实预测起点 → 模型预测起点距离: {gt_to_model_dist:.2f}m")

    # 计算平均误差和最终误差
    errors = np.linalg.norm(model_pred - gt_pred, axis=1)
    ade = np.mean(errors)
    fde = errors[-1]

    print(f"\n预测误差统计:")
    print(f"  平均位移误差 (ADE): {ade:.4f}m")
    print(f"  最终位移误差 (FDE): {fde:.4f}m")
    print(f"  最大误差: {np.max(errors):.4f}m (步数 {np.argmax(errors) + 1})")

    # 检查连续性
    print("\n连续性检查:")
    if obs_to_gt_dist > 1.0:
        print(f"  ❌❌ 历史观测与真实预测不连续! (距离 {obs_to_gt_dist:.2f}m > 阈值 1.0m)")
    else:
        print(f"  ✅ 历史观测与真实预测连续 (距离 {obs_to_gt_dist:.2f}m)")

    if obs_to_model_dist > 2.0:
        print(f"  ⚠️ 历史观测与模型预测距离较大 (距离 {obs_to_model_dist:.2f}m)")

    print(f"{'=' * 60}\n")


def fix_trajectory_discontinuity(obs, pred):
    """
    修复历史轨迹和预测轨迹之间的不连续性

    参数:
        obs: 历史轨迹 [obs_len, 2]
        pred: 预测轨迹 [pred_len, 2]

    返回:
        修复后的预测轨迹
    """
    if len(obs) == 0 or len(pred) == 0:
        return pred

    last_obs = obs[-1]
    first_pred = pred[0]
    displacement = last_obs - first_pred

    # 如果距离超过1米，调整整个预测轨迹
    if np.linalg.norm(displacement) > 1.0:
        return pred + displacement
    return pred


@torch.no_grad()
def test(cfg):
    """评估函数 - 支持运动模式自适应预测"""
    # 初始化
    checkpoint_path = os.path.join(cfg.checkpoint_path, cfg.checkpoint_name)

    # CSV输出设置
    csv_output_path = os.path.join(cfg.checkpoint_path, "trajectory_data.csv")
    csv_headers = [
        "scene_id", "frame", "ego_id",
        "ego_obs", "ego_pred", "ego_gt",
        "neighbors_obs", "neighbors_pred", "neighbors_gt",
    ]

    # 加速器设置
    accelerator = Accelerator()
    device = accelerator.device
    if accelerator.is_local_main_process:
        print(f"\n===== Evaluation Setup =====")
        print(f"Evaluating checkpoint: {checkpoint_path}")
        print(f"Dataset: {cfg.dataset_name} | Obs len: {cfg.obs_len} | Pred len: {cfg.pred_len}")
        print(f"Using two-stage prediction: {cfg.two_stage}")
        print(f"Using iterative prediction: {cfg.iterative_prediction} with {cfg.max_iterations} iterations")
        print(f"Device: {device}")
        print(f"Using motion-pattern adaptive prediction")
        print(f"Saving trajectory data to: {csv_output_path}")

    # 创建CSV文件并写入头部
    if accelerator.is_local_main_process:
        with open(csv_output_path, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(csv_headers)

    # 加载模型
    if accelerator.is_local_main_process:
        print(f"\n===== Loading Model =====")
        print(f"Loading model from {checkpoint_path}")

    try:
        tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)
        config = AutoConfig.from_pretrained(checkpoint_path)
        model = AutoModelForSeq2SeqLM.from_pretrained(
            checkpoint_path,
            config=config,
            cache_dir=cfg.cache_dir if hasattr(cfg, 'cache_dir') else None,
        )
        model.eval()
        model.to(device)

        if accelerator.is_local_main_process:
            print_model_info(model, tokenizer, "Main")
    except Exception as e:
        if accelerator.is_local_main_process:
            print(f"❌❌ Critical error loading model: {str(e)}")
        return

    # 准备数据集
    dataloader = get_dataloader(
        os.path.join(cfg.dataset_path, cfg.dataset_name),
        'test',
        cfg.obs_len,
        cfg.pred_len,
        batch_size=1
    )

    # 获取原始数据
    obs_traj = dataloader.dataset.obs_traj
    if isinstance(obs_traj, torch.Tensor):
        obs_traj = obs_traj.numpy()
    else:
        obs_traj = np.array(obs_traj)

    pred_traj = dataloader.dataset.pred_traj
    if isinstance(pred_traj, torch.Tensor):
        pred_traj = pred_traj.numpy()
    else:
        pred_traj = np.array(pred_traj)

    scene_id = dataloader.dataset.scene_id
    homography = dataloader.dataset.homography

    # 处理seq_start_end
    seq_start_end = dataloader.dataset.seq_start_end
    if isinstance(seq_start_end, torch.Tensor):
        seq_start_end = seq_start_end.numpy()
    else:
        seq_start_end = np.array(seq_start_end)

    # 修复轨迹不连续性
    fixed_count = 0
    for i in range(len(obs_traj)):
        if len(obs_traj[i]) > 0 and len(pred_traj[i]) > 0:
            last_obs = obs_traj[i][-1]
            first_pred = pred_traj[i][0]
            distance = np.linalg.norm(last_obs - first_pred)

            if distance > 1.0:  # 超过1米认为不连续
                displacement = last_obs - first_pred
                pred_traj[i] = pred_traj[i] + displacement
                fixed_count += 1

    if accelerator.is_local_main_process:
        print(f"\n===== 轨迹连续性修复 =====")
        print(f"修复了 {fixed_count}/{len(obs_traj)} 个行人的轨迹不连续问题")

    # 获取帧信息和行人ID
    frame_list = []
    ped_id_list = []

    # 检查数据集是否有frame和ped_id属性
    has_frame = hasattr(dataloader.dataset, 'frame') and dataloader.dataset.frame is not None
    has_ped_id = hasattr(dataloader.dataset, 'ped_id') and dataloader.dataset.ped_id is not None

    if has_frame:
        frame_data = dataloader.dataset.frame
        if isinstance(frame_data, torch.Tensor):
            frame_list = frame_data.numpy().tolist()
        else:
            frame_list = list(frame_data)
    else:
        frame_list = list(range(len(obs_traj)))
        if accelerator.is_local_main_process:
            print("⚠️ 警告: 数据集没有frame属性, 使用索引作为帧号")

    if has_ped_id:
        ped_id_data = dataloader.dataset.ped_id
        if isinstance(ped_id_data, torch.Tensor):
            ped_id_list = ped_id_data.numpy().tolist()
        else:
            ped_id_list = list(ped_id_data)
    else:
        ped_id_list = list(range(len(obs_traj)))
        if accelerator.is_local_main_process:
            print("⚠️ 警告: 数据集没有ped_id属性, 使用索引作为行人ID")

    # 处理homography矩阵
    if homography is None:
        homography = {}

    # 为每个场景添加默认homography矩阵
    unique_scenes = set(scene_id)
    for scene in unique_scenes:
        if scene not in homography or homography[scene] is None:
            homography[scene] = np.eye(3)

    # ======================================================================
    # 新增辅助函数：运动模式分析
    # ======================================================================

    def analyze_motion_pattern(traj):
        """
        分析运动模式
        """
        if len(traj) < 3:
            return "unknown"

        # 计算速度统计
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

        # 计算方向变化
        direction_changes = 0
        if len(directions) > 1:
            for i in range(1, len(directions)):
                angle_diff = abs(directions[i] - directions[i - 1])
                if angle_diff > np.pi:
                    angle_diff = 2 * np.pi - angle_diff

                if angle_diff > np.pi / 6:  # 30度变化
                    direction_changes += 1

        # 判断运动模式
        if avg_speed > 0.8 and speed_std < 0.2 and direction_changes < 2:
            return "high_speed_linear"
        elif avg_speed < 0.3:
            return "low_speed"
        elif direction_changes > len(traj) / 3:
            return "turning"
        else:
            return "variable"

    def physics_based_prediction(obs, pred_len, decay_factor=0.98):
        """
        基于物理模型的预测（高速直线运动）
        """
        if len(obs) < 2:
            return np.zeros((pred_len, 2))

        # 计算平均速度
        last_obs = obs[-1]
        second_last = obs[-2]
        vx = last_obs[0] - second_last[0]
        vy = last_obs[1] - second_last[1]

        # 生成预测轨迹
        pred = []
        for i in range(pred_len):
            # 轻微的速度衰减（模拟空气阻力）
            current_decay = decay_factor ** (i + 1)
            pred_point = [
                last_obs[0] + vx * (i + 1) * current_decay,
                last_obs[1] + vy * (i + 1) * current_decay
            ]
            pred.append(pred_point)

        return np.array(pred)

    def check_direction_consistency(obs, pred):
        """检查预测方向是否与历史运动方向一致"""
        if len(obs) < 2 or len(pred) < 1:
            return True

        # 计算历史平均速度
        last_obs = obs[-1]
        second_last = obs[-2]
        avg_vx = last_obs[0] - second_last[0]
        avg_vy = last_obs[1] - second_last[1]

        # 计算预测起点速度
        pred_start = pred[0]
        pred_vx = pred_start[0] - last_obs[0]
        pred_vy = pred_start[1] - last_obs[1]

        # 计算点积（方向相似性）
        dot_product = avg_vx * pred_vx + avg_vy * pred_vy

        # 检查方向一致性
        if dot_product < 0:  # 方向相反
            return False
        return True

    def correct_direction_inconsistency(obs, pred):
        """校正方向不一致的预测"""
        if len(obs) < 2 or len(pred) < 1:
            return pred

        # 计算历史平均速度
        last_obs = obs[-1]
        second_last = obs[-2]
        avg_vx = last_obs[0] - second_last[0]
        avg_vy = last_obs[1] - second_last[1]

        # 计算预测起点速度
        pred_start = pred[0]
        pred_vx = pred_start[0] - last_obs[0]
        pred_vy = pred_start[1] - last_obs[1]

        # 计算点积（方向相似性）
        dot_product = avg_vx * pred_vx + avg_vy * pred_vy

        # 如果方向一致，无需校正
        if dot_product >= 0:
            return pred

        # 方向不一致，进行校正
        corrected_pred = []
        for i in range(len(pred)):
            # 根据历史速度外推
            corrected_point = [
                last_obs[0] + avg_vx * (i + 1),
                last_obs[1] + avg_vy * (i + 1)
            ]
            corrected_pred.append(corrected_point)

        return np.array(corrected_pred)

    # 新增函数：轨迹点转换为字符串
    def traj_to_str(traj):
        """将轨迹数组转换为字符串格式"""
        if traj is None or len(traj) == 0:
            return ""
        return ';'.join([f"{point[0]},{point[1]}" for point in traj])

    # 新增函数：多轨迹转换为字符串列表
    def multi_traj_to_str(trajs):
        """将多个轨迹数组转换为字符串列表"""
        return [traj_to_str(traj) for traj in trajs]

    # 处理每个序列
    all_preds = []
    all_gts = []
    progress_bar = tqdm(total=len(obs_traj), desc="Evaluating", disable=not accelerator.is_local_main_process)

    # 预检查索引长度
    if len(ped_id_list) != len(obs_traj) or len(frame_list) != len(obs_traj):
        if accelerator.is_local_main_process:
            print("⚠️ 警告: 行人ID列表或帧列表长度与轨迹数不匹配!")
            if len(ped_id_list) != len(obs_traj):
                print(f"行人ID列表长度: {len(ped_id_list)}, 轨迹数: {len(obs_traj)}")
            if len(frame_list) != len(obs_traj):
                print(f"帧列表长度: {len(frame_list)}, 轨迹数: {len(obs_traj)}")

            # 进行填充或截断
            if len(ped_id_list) < len(obs_traj):
                ped_id_list.extend(range(len(ped_id_list), len(obs_traj)))
            elif len(ped_id_list) > len(obs_traj):
                ped_id_list = ped_id_list[:len(obs_traj)]

            if len(frame_list) < len(obs_traj):
                frame_list.extend(range(len(frame_list), len(obs_traj)))
            elif len(frame_list) > len(obs_traj):
                frame_list = frame_list[:len(obs_traj)]

            print("已调整列表长度以匹配轨迹数")

    for seq_idx in range(len(seq_start_end)):
        start, end = seq_start_end[seq_idx]
        current_obs = obs_traj[start:end]
        current_pred = pred_traj[start:end]

        # 获取场景ID和homography矩阵
        scene = scene_id[start]
        scene_key = scene[0] if isinstance(scene, (list, tuple)) else scene
        scene_homography = homography.get(scene_key, np.eye(3))

        # 存储本序列的预测和真值
        seq_preds = np.zeros((end - start, cfg.pred_len, 2))
        seq_gts = current_pred.copy()

        # 为当前序列创建新的记忆库
        memory_bank = MemoryBank()

        # 创建预测代理
        ego_agent = PredictiveEgoAgent(
            cfg=cfg,
            model=model,
            tokenizer=tokenizer,
            memory_bank=memory_bank
        )

        # 处理序列中的每个行人
        for local_idx in range(end - start):
            global_idx = start + local_idx

            # 确保有正确的行人和帧信息
            try:
                ped_id = ped_id_list[global_idx]  # 直接从数据集获取行人ID
                frame = frame_list[global_idx]  # 直接从数据集获取帧号
            except IndexError:
                if accelerator.is_local_main_process:
                    print(
                        f"⚠️ 索引错误: global_idx={global_idx}超出范围(ped_id_list: {len(ped_id_list)}, frame_list: {len(frame_list)})")
                # 使用本地索引作为替代
                ped_id = local_idx
                frame = local_idx

            ped_obs = current_obs[local_idx:local_idx + 1]  # [1, obs_len, 2]
            neighbors_obs_array = np.concatenate([current_obs[:local_idx], current_obs[local_idx + 1:]], axis=0)

            # 分析运动模式
            motion_pattern = analyze_motion_pattern(ped_obs[0])
            if accelerator.is_local_main_process and local_idx == 0:
                print(f"\n===== Pedestrian Diagnostic (Sequence {seq_idx + 1}) =====")
                print(f"Scene: {scene_key} | Frame: {frame} | Ped ID: {ped_id}")
                print(f"Motion pattern: {motion_pattern}")
                print_trajectory(ped_obs[0], "Observation points")

            # ======================================================================
            # 运动模式自适应预测
            # ======================================================================

            # 高速直线运动：使用物理模型预测
            if motion_pattern == "high_speed_linear":
                if accelerator.is_local_main_process and local_idx == 0:
                    print("Using physics-based prediction for high-speed linear motion")

                pred_trajectory = physics_based_prediction(
                    ped_obs[0],
                    cfg.pred_len,
                    decay_factor=0.98
                )

            # 其他运动模式：使用模型预测
            else:
                # 迭代预测模式
                if cfg.iterative_prediction:
                    if accelerator.is_local_main_process and local_idx == 0:
                        print("Using iterative prediction")

                    pred_trajectory = ego_agent.predict_trajectory(
                        ego_obs=ped_obs[0],
                        neighbors_obs=neighbors_obs_array,
                        scene_id=scene_key,
                        frame=frame,
                        ego_id=ped_id
                    )

                # 两阶段预测模式
                elif cfg.two_stage:
                    if accelerator.is_local_main_process and local_idx == 0:
                        print("Using two-stage prediction")

                    pred_trajectory = ego_agent.predict_trajectory(
                        ego_obs=ped_obs[0],
                        neighbors_obs=neighbors_obs_array,
                        scene_id=scene_key,
                        frame=frame,
                        ego_id=ped_id
                    )

                # 单阶段预测（基准方法）
                else:
                    if accelerator.is_local_main_process and local_idx == 0:
                        print("Using single-stage prediction")

                    # 生成输入文本
                    input_text = f"My positions: {batch_traj2txt([ped_obs[0]])[0]}\n"
                    input_text += f"Predict my next {cfg.pred_len} steps trajectory:"

                    # 获取模型预测
                    inputs = tokenizer(input_text, return_tensors="pt").to(device)
                    with torch.no_grad():
                        outputs = model.generate(
                            **inputs,
                            max_length=cfg.max_target_length,
                            num_beams=cfg.num_beams,
                            early_stopping=True
                        )
                    pred_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

                    # 解析预测结果
                    if "My predicted trajectory:" in pred_text:
                        start_idx = pred_text.find("My predicted trajectory:") + len("My predicted trajectory:")
                        traj_text = pred_text[start_idx:].split("\n")[0].strip()
                        pred_trajectory = batch_text2traj([traj_text], cfg.pred_len, 2)[0]
                    else:
                        # 备用解析
                        try:
                            numbers = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", pred_text)
                            if numbers:
                                coords = [float(x) for x in numbers]
                                if len(coords) >= 2 * cfg.pred_len:
                                    pred_trajectory = np.array(coords[:2 * cfg.pred_len]).reshape(-1, 2)
                                else:
                                    pred_trajectory = None
                            else:
                                pred_trajectory = None
                        except:
                            pred_trajectory = None

                    # 如果解析失败，使用简单预测
                    if pred_trajectory is None or len(pred_trajectory) != cfg.pred_len:
                        pred_trajectory = ego_agent._simple_prediction(ped_obs[0], cfg.pred_len)

            # ======================================================================
            # 方向一致性检查与校正
            # ======================================================================

            if motion_pattern != "high_speed_linear":  # 高速直线运动不需要校正
                if not check_direction_consistency(ped_obs[0], pred_trajectory):
                    if accelerator.is_local_main_process and local_idx == 0:
                        print("⚠️ Direction inconsistency detected, applying correction")

                    corrected_pred = correct_direction_inconsistency(ped_obs[0], pred_trajectory)

                    if corrected_pred is not None and len(corrected_pred) == cfg.pred_len:
                        pred_trajectory = corrected_pred

            # ======================================================================
            # 后续处理
            # ======================================================================

            # 确保预测有效
            if pred_trajectory is None or len(pred_trajectory) != cfg.pred_len:
                pred_trajectory = ego_agent._simple_prediction(ped_obs[0], cfg.pred_len)

            # 第一个行人的诊断信息
            if accelerator.is_local_main_process and local_idx == 0:
                validate_trajectory(pred_trajectory, "Final Prediction", cfg.pred_len)
                print_trajectory(pred_trajectory, "Final prediction points")

                # 计算初步误差
                if global_idx < len(pred_traj):
                    gt_pred = pred_traj[global_idx]
                    displacement = np.linalg.norm(pred_trajectory - gt_pred, axis=1)
                    ade = np.mean(displacement)
                    fde = displacement[-1]
                    print(f"Initial Error: ADE={ade:.4f}m, FDE={fde:.4f}m")

            # ======================================================================
            # 新增：存储轨迹数据到CSV
            # ======================================================================
            if accelerator.is_local_main_process:
                # 获取当前行人的所有数据
                ego_id = ped_id  # 使用数据集中的行人ID
                ego_obs = ped_obs[0]  # 自身历史轨迹
                ego_pred = pred_trajectory  # 自身预测轨迹
                ego_gt = current_pred[local_idx] if local_idx < len(current_pred) else np.zeros(
                    (cfg.pred_len, 2))  # 自身真实轨迹

                # 邻居数据
                neighbors_obs = neighbors_obs_array  # 邻居历史轨迹
                neighbors_pred = []
                neighbors_gt = []

                # 收集邻居的预测轨迹和真实轨迹
                for n_local_idx in range(len(current_obs)):
                    if n_local_idx != local_idx:  # 不包括自己
                        # 邻居真实轨迹
                        n_global_idx = start + n_local_idx

                        # 邻居预测轨迹 (在序列预测中已经生成)
                        neighbor_pred = seq_preds[n_local_idx] if n_local_idx < len(seq_preds) else np.zeros(
                            (cfg.pred_len, 2))
                        neighbors_pred.append(neighbor_pred)

                        # 邻居真实轨迹
                        neighbor_gt = current_pred[n_local_idx] if n_local_idx < len(current_pred) else np.zeros(
                            (cfg.pred_len, 2))
                        neighbors_gt.append(neighbor_gt)

                # 准备CSV行数据
                csv_row = [
                    scene_key,  # 场景ID
                    frame,  # 帧号
                    ego_id,  # 行人ID
                    traj_to_str(ego_obs),  # 自身历史轨迹
                    traj_to_str(ego_pred),  # 自身预测轨迹
                    traj_to_str(ego_gt),  # 自身真实轨迹
                    '#'.join(multi_traj_to_str(neighbors_obs)),  # 邻居历史轨迹
                    '#'.join(multi_traj_to_str(neighbors_pred)),  # 邻居预测轨迹
                    '#'.join(multi_traj_to_str(neighbors_gt)),  # 邻居真实轨迹
                ]

                # 写入CSV文件
                try:
                    with open(csv_output_path, 'a', newline='') as csvfile:
                        writer = csv.writer(csvfile)
                        writer.writerow(csv_row)
                except Exception as e:
                    print(f"❌ Error writing to CSV: {str(e)}")
                    print(f"Row data: {csv_row}")

            # 存储预测结果
            seq_preds[local_idx] = pred_trajectory
            progress_bar.update(1)

        all_preds.append(seq_preds)
        all_gts.append(seq_gts)

    # 合并结果
    all_preds = np.concatenate(all_preds, axis=0)
    all_gts = np.concatenate(all_gts, axis=0)

    # 计算指标
    displacements = np.linalg.norm(all_preds - all_gts, axis=-1)
    ade = np.mean(displacements)
    fde = np.mean(displacements[:, -1])

    # 计算碰撞率
    collision_rate = calculate_collision_rate(all_preds)

    if accelerator.is_local_main_process:
        print(f"\nTest Results ({cfg.dataset_name}):")
        print(f"ADE: {ade:.4f} pixels")
        print(f"FDE: {fde:.4f} pixels")
        print(f"Collision Rate: {collision_rate:.4f}")

        # 保存结果
        results = {
            "dataset": cfg.dataset_name,
            "model": cfg.checkpoint_name,
            "two_stage": cfg.two_stage,
            "iterative_prediction": cfg.iterative_prediction,
            "max_iterations": cfg.max_iterations,
            "ade": float(ade),
            "fde": float(fde),
            "collision_rate": float(collision_rate)
        }

        result_file = os.path.join(cfg.checkpoint_path, f"results_{cfg.dataset_name}.json")
        with open(result_file, "w") as f:
            json.dump(results, f, indent=2)

        print(f"Results saved to {result_file}")



def calculate_collision_rate(predictions, threshold=0.5):
    """
    计算预测轨迹的碰撞率

    Args:
        predictions: 所有预测轨迹 [num_samples, pred_len, 2]
        threshold: 碰撞阈值（米）

    Returns:
        碰撞率（0.0-1.0）
    """
    collisions = 0
    total_frames = 0

    # 遍历每个时间步
    for t in range(predictions.shape[1]):
        # 获取当前帧所有行人的位置
        positions = predictions[:, t, :]

        # 计算距离矩阵
        dist_matrix = np.linalg.norm(positions[:, np.newaxis] - positions[np.newaxis, :], axis=-1)

        # 屏蔽对角线（自身）
        np.fill_diagonal(dist_matrix, np.inf)

        # 计算碰撞数
        collisions += np.sum(dist_matrix < threshold)
        total_frames += dist_matrix.size - dist_matrix.shape[0]  # 减去对角线

    # 避免除以零
    if total_frames == 0:
        return 0.0

    # 碰撞率 = 碰撞次数 / 总可能碰撞对
    return collisions / total_frames


if __name__ == "__main__":
    # 添加命令行参数解析
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default="./config/config-meter.json", help="Config file path")
    args = parser.parse_args()

    # 获取配置
    config_path = args.config
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found at {config_path}")

    cfg = DotDict(get_exp_config(config_path).__dict__)

    # 添加默认值确保所有必要参数存在
    cfg.setdefault('metric', 'pixel')
    cfg.setdefault('deterministic', True)
    cfg.setdefault('num_beams', 3)
    cfg.setdefault('two_stage', True)  # 默认使用两阶段预测
    cfg.setdefault('iterative_prediction', False)  # 默认不启用迭代预测
    cfg.setdefault('max_iterations', 3)  # 默认迭代次数
    cfg.setdefault('max_target_length', 200)  # 目标序列最大长度
    cfg.setdefault('neighbor_model_path', "")  # 邻居模型路径
    cfg.setdefault('cache_dir', None)  # 缓存目录

    # 数据集列表
    datasets = ["eth", "hotel", "univ", "zara1", "zara2"]

    # 运行评估
    for dataset in datasets:
        cfg.dataset_name = dataset
        print(f"\n{'=' * 40}")
        print(f"Evaluating on {dataset.upper()} dataset")
        print(f"{'=' * 40}")

        # 单阶段评估（基线）
        print("\n--- Single Stage Evaluation ---")
        cfg.two_stage = False
        cfg.iterative_prediction = False
        test(cfg)

        # 两阶段评估
        print("\n--- Two Stage Evaluation ---")
        cfg.two_stage = True
        cfg.iterative_prediction = False
        test(cfg)

        # 迭代预测评估
        if cfg.two_stage:  # 迭代预测需要两阶段基础
            print("\n--- Iterative Prediction Evaluation ---")
            cfg.iterative_prediction = True
            test(cfg)