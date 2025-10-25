import os
import json
import logging
import re
import numpy as np
import torch
from typing import List, Optional, Dict
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from utils.converter import batch_text2traj, batch_traj2txt
from utils.homography import world2image, image2world
from utils.config import get_exp_config, DotDict
from utils.memory_bank import MemoryBank  # 导入记忆库

logger = logging.getLogger(__name__)


class PredictiveEgoAgent:
    """支持迭代预测的轨迹预测器，包含记忆库集成"""

    # 精简后的模板（使用位置参数）
    TEMPLATES = {
        "self_history": "My history: {0}",
        "neighbor_hist": "Neighbor {0} history: {1}",
        "neighbor_pred": "Neighbor {0} prediction: {1}",
        "prediction_query": "Predict my next {0} steps trajectory:",
        "answer_format": "My predicted trajectory: {0}"
    }

    def __init__(self, cfg, model=None, tokenizer=None, memory_bank=None):
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.obs_len = cfg.obs_len
        self.pred_len = cfg.pred_len  # 修复：使用统一的 pred_len 属性
        self.max_iterations = getattr(cfg, "max_iterations", 3)  # 默认3次迭代
        self.iterative = getattr(cfg, "iterative_prediction", False)  # 是否启用迭代预测

        # 初始化记忆库
        self.memory = memory_bank or MemoryBank()

        # 初始化模型
        self.model = model or self._load_pretrained_model(cfg)
        self.model.to(self.device)
        self.model.eval()

        # 初始化tokenizer
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(
            os.path.join(cfg.checkpoint_path, cfg.checkpoint_name),
            cache_dir=cfg.cache_dir
        )

        # 安全参数
        self.safety_thresh = cfg.get("safety_threshold", 0.8)
        self.min_speed = 0.1  # 最小速度(m/s)

    def _load_pretrained_model(self, cfg):
        """加载预训练模型"""
        return AutoModelForSeq2SeqLM.from_pretrained(
            os.path.join(cfg.checkpoint_path, cfg.checkpoint_name),
            cache_dir=cfg.cache_dir
        )

    def predict_trajectory(self, ego_obs: np.ndarray, neighbors_obs: List[np.ndarray],
                           scene_id: str, frame: int, ego_id: int = 0) -> np.ndarray:
        """
        预测指定行人的未来轨迹（支持迭代预测）

        Args:
            ego_obs: 自身历史轨迹 [obs_len, 2]
            neighbors_obs: 邻居历史轨迹列表 [num_neighbors, obs_len, 2]
            scene_id: 场景标识符
            frame: 当前帧序号
            ego_id: 自身行人ID (默认0)

        Returns:
            预测轨迹 [pred_len, 2]
        """
        # 迭代预测模式
        if self.iterative:
            return self.iterative_predict(ego_obs, neighbors_obs, scene_id, frame, ego_id)

        # 两阶段预测模式
        neighbor_preds = self._predict_neighbors(neighbors_obs, scene_id, frame)
        return self.predict_ego_trajectory(ego_obs, neighbor_preds, scene_id, frame)

    def iterative_predict(self, ego_obs: np.ndarray, neighbors_obs: List[np.ndarray],
                          scene_id: str, frame: int, ego_id: int = 0) -> np.ndarray:
        """
        迭代预测方法（多轮预测）

        流程:
        1. 第0轮：使用真实邻居轨迹预测自身轨迹
        2. 第1-N轮：使用上一轮自身预测更新邻居预测
        3. 融合多轮预测结果

        Args:
            ego_obs: 自身历史轨迹 [obs_len, 2]
            neighbors_obs: 邻居历史轨迹列表 [num_neighbors, obs_len, 2]
            scene_id: 场景标识符
            frame: 当前帧序号
            ego_id: 自身行人ID (默认0)

        Returns:
            融合后的预测轨迹 [pred_len, 2]
        """
        # 存储各轮预测结果
        predictions = []

        # 第0轮：使用真实邻居轨迹
        neighbor_preds = self._predict_neighbors(neighbors_obs, scene_id, frame)
        ego_pred = self.predict_ego_trajectory(ego_obs, neighbor_preds, scene_id, frame)
        predictions.append(ego_pred)

        # 保存到记忆库
        self.memory.save_prediction(scene_id, frame, ego_id, 0, ego_pred)

        # 后续迭代轮次
        for iteration in range(1, self.max_iterations):
            # 更新邻居预测：使用上一轮的自身预测
            updated_neighbors = []
            for i, obs in enumerate(neighbors_obs):
                # 从记忆库获取邻居的最新预测
                neighbor_pred = self.memory.get_prediction(scene_id, frame, i, iteration - 1)
                if neighbor_pred is None:
                    # 如果记忆库中没有，使用简单预测
                    neighbor_pred = self._simple_prediction(obs, self.pred_len)
                updated_neighbors.append(neighbor_pred)

            # 生成新预测
            new_pred = self.predict_ego_trajectory(ego_obs, updated_neighbors, scene_id, frame)
            predictions.append(new_pred)

            # 保存到极忆库
            self.memory.save_prediction(scene_id, frame, ego_id, iteration, new_pred)

        # 融合多轮预测结果（加权平均）
        weights = np.linspace(0.1, 0.9, num=len(predictions))  # 后期轮次权重更高
        weights /= weights.sum()  # 归一化
        fused_pred = np.zeros_like(predictions[0])
        for i, pred in enumerate(predictions):
            fused_pred += weights[i] * pred

        return fused_pred

    def _predict_neighbors(self, neighbors_obs: List[np.ndarray], scene_id: str, frame: int) -> List[np.ndarray]:
        """
        预测所有邻居的轨迹

        Args:
            neighbors_obs: 邻居历史轨迹列表 [num_neighbors, obs_len, 2]
            scene_id: 场景ID
            frame: 当前帧序号

        Returns:
            邻居预测轨迹列表 [num_neighbors, pred_len, 2]
        """
        neighbor_preds = []
        for neighbor_id, obs_traj in enumerate(neighbors_obs):
            # 检查记忆库中是否有现有预测
            if self.iterative:
                cached_pred = self.memory.get_prediction(scene_id, frame, neighbor_id)
                if cached_pred is not None:
                    neighbor_preds.append(cached_pred)
                    continue

            # 生成新预测
            pred = self.predict_neighbor_trajectory(obs_traj, scene_id, neighbor_id)
            neighbor_preds.append(pred)

            # 保存到记忆库
            if self.iterative:
                self.memory.save_prediction(scene_id, frame, neighbor_id, 0, pred)

        return neighbor_preds

    def predict_neighbor_trajectory(self, obs_traj: np.ndarray, scene_id: str, neighbor_id: int) -> np.ndarray:
        """
        预测单个邻居的未来轨迹

        Args:
            obs_traj: 历史轨迹 [obs_len, 2]
            scene_id: 场景ID
            neighbor_id: 邻居ID

        Returns:
            预测轨迹 [pred_len, 2]
        """
        # 生成邻居输入文本
        input_text = self._create_neighbor_text(obs_traj, neighbor_id)

        # 获取模型预测
        pred_text = self._generate_prediction(input_text)

        # 解析预测结果
        pred_traj = self._parse_prediction(pred_text)

        # 如果解析失败，使用简单预测
        if pred_traj is None or len(pred_traj) != self.pred_len:
            return self._simple_prediction(obs_traj, self.pred_len)

        return pred_traj

    def predict_ego_trajectory(self, ego_traj: np.ndarray, neighbor_preds: List[np.ndarray],
                               scene_id: str, frame: int) -> np.ndarray:
        """
        预测自身轨迹（单次预测）

        Args:
            ego_traj: 自身历史轨迹 [obs_len, 2]
            neighbor_preds: 邻居预测轨迹列表 [num_neighbors, pred_len, 2]
            scene_id: 场景ID
            frame: 当前帧序号

        Returns:
            预测轨迹 [pred_len, 2]
        """
        # 生成输入文本
        input_text = self._create_input_text(ego_traj, neighbor_preds)

        # 获取模型预测
        pred_text = self._generate_prediction(input_text)

        # 解析预测结果
        pred_traj = self._parse_prediction(pred_text)

        # 如果解析失败，使用简单预测
        if pred_traj is None or len(pred_traj) != self.pred_len:
            pred_traj = self._simple_prediction(ego_traj, self.pred_len)

        # 应用社会力调整
        return self._apply_social_force(
            current_pos=ego_traj[-1],
            pred_traj=pred_traj,
            neighbor_preds=neighbor_preds
        )

    def _create_input_text(self, ego_traj: np.ndarray, neighbor_preds: List[np.ndarray]) -> str:
        """生成输入文本 - 精简版"""
        parts = [
            self.TEMPLATES["self_history"].format(
                batch_traj2txt([ego_traj])[0]  # 位置参数 {0}
            )
        ]

        # 添加邻居历史信息
        for i, neighbor_obs in enumerate(neighbor_preds, start=1):
            # 只取历史部分（前obs_len帧）
            neighbor_history = neighbor_obs[:self.obs_len] if len(neighbor_obs) >= self.obs_len else neighbor_obs
            parts.append(
                self.TEMPLATES["neighbor_hist"].format(
                    i,  # 位置参数 {0}
                    batch_traj2txt([neighbor_history])[0]  # 位置参数 {1}
                )
            )

        # 添加邻居预测信息
        for i, neighbor_pred in enumerate(neighbor_preds, start=1):
            pred_text = batch_traj2txt([neighbor_pred])[0]
            parts.append(
                self.TEMPLATES["neighbor_pred"].format(
                    i,  # 位置参数 {0}
                    pred_text  # 位置参数 {1}
                )
            )

        # 添加预测查询
        parts.append(self.TEMPLATES["prediction_query"].format(self.pred_len))

        return "\n".join(parts)

    def _create_neighbor_text(self, traj: np.ndarray, neighbor_id: int) -> str:
        """生成邻居轨迹描述文本 - 精简版"""
        return "\n".join([
            self.TEMPLATES["neighbor_hist"].format(
                neighbor_id,  # 位置参数 {0}
                batch_traj2txt([traj])[0]  # 位置参数 {1}
            ),
            f"Predict the next {self.pred_len} steps for neighbor {neighbor_id}:"  # 使用 self.pred_len
        ])

    def _generate_prediction(self, input_text: str) -> str:
        """生成预测文本"""
        inputs = self.tokenizer(input_text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=self.cfg.max_target_length,
                num_beams=self.cfg.num_beams,
                early_stopping=True
            )
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

    def _parse_prediction(self, text: str) -> Optional[np.ndarray]:
        """
        解析预测文本为轨迹

        Args:
            text: 模型输出的原始文本

        Returns:
            解析后的轨迹数组 [pred_len, 2] 或 None
        """
        # 尝试匹配标准格式
        if "My predicted trajectory:" in text:
            start_idx = text.find("My predicted trajectory:") + len("My predicted trajectory:")
            traj_text = text[start_idx:].split("\n")[0].strip()
            return batch_text2traj([traj_text], self.pred_len, 2)[0]

        # 尝试匹配带坐标的轨迹
        if "trajectory:" in text:
            start_idx = text.find("trajectory:") + len("trajectory:")
            traj_text = text[start_idx:].split("\n")[0].strip()
            return batch_text2traj([traj_text], self.pred_len, 2)[0]

        # 备用方案：提取所有坐标点
        try:
            # 匹配所有(x,y)格式的坐标
            pattern = r"$([^)]+)$"
            matches = re.findall(pattern, text)

            if matches:
                coords = []
                for match in matches:
                    parts = match.split(",")
                    if len(parts) >= 2:
                        try:
                            x = float(parts[0].strip())
                            y = float(parts[1].strip())
                            coords.append([x, y])
                        except ValueError:
                            continue

                if coords:
                    traj = np.array(coords)
                    if len(traj) > self.pred_len:
                        return traj[:self.pred_len]
                    elif len(traj) < self.pred_len:
                        # 填充轨迹
                        last_point = traj[-1]
                        padding = np.tile(last_point, (self.pred_len - len(traj), 1))
                        return np.vstack([traj, padding])
                    return traj

            # 最终备用方案：提取所有数字
            numbers = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", text)
            if numbers:
                coords = []
                for i in range(0, len(numbers), 2):
                    if i + 1 < len(numbers):
                        try:
                            x = float(numbers[i])
                            y = float(numbers[i + 1])
                            coords.append([x, y])
                        except ValueError:
                            continue

                if coords:
                    traj = np.array(coords)
                    if len(traj) > self.pred_len:
                        return traj[:self.pred_len]
                    elif len(traj) < self.pred_len:
                        # 填充轨迹
                        last_point = traj[-1]
                        padding = np.tile(last_point, (self.pred_len - len(traj), 1))
                        return np.vstack([traj, padding])
                    return traj

            return None
        except Exception as e:
            logger.error(f"Prediction parsing error: {e}")
            return None

    def _simple_prediction(self, obs_traj: np.ndarray, pred_len: int) -> np.ndarray:
        """
        简单线性外推预测（回退方法）

        Args:
            obs_traj: 历史轨迹 [obs_len, 2]
            pred_len: 预测长度

        Returns:
            预测轨迹 [pred_len, 2]
        """
        if len(obs_traj) < 2:
            # 如果只有一帧，使用默认速度
            velocity = np.array([0.5, 0.0])
        else:
            # 计算最后两帧的平均速度
            velocity = (obs_traj[-1] - obs_traj[-2])

        # 生成预测轨迹
        last_pos = obs_traj[-1]
        pred_traj = np.array([last_pos + velocity * (t + 1) for t in range(pred_len)])
        return pred_traj

    def _apply_social_force(self, current_pos: np.ndarray, pred_traj: np.ndarray,
                            neighbor_preds: List[np.ndarray]) -> np.ndarray:
        """
        应用社会力调整预测轨迹

        Args:
            current_pos: 当前位置 [2]
            pred_traj: 原始预测轨迹 [pred_len, 2]
            neighbor_preds: 邻居预测轨迹列表 [num_neighbors, pred_len, 2]

        Returns:
            调整后的轨迹 [pred_len, 2]
        """
        if pred_traj is None:
            return self._simple_prediction(np.array([current_pos]), self.pred_len)

        # 确保邻居预测是有效数组
        valid_neighbors = [n for n in neighbor_preds if n is not None and len(n) == self.pred_len]

        # 如果没有有效邻居，直接返回原始预测
        if not valid_neighbors:
            return pred_traj

        adjusted = pred_traj.copy()

        for t in range(len(adjusted)):
            for neighbor in valid_neighbors:
                if t < len(neighbor):
                    dist = np.linalg.norm(adjusted[t] - neighbor[t])
                    if dist < self.safety_thresh:
                        # 计算避让方向
                        direction = (adjusted[t] - neighbor[t])
                        if np.linalg.norm(direction) > 1e-5:
                            direction = direction / np.linalg.norm(direction)
                        else:
                            direction = np.array([1.0, 0.0])  # 默认向右避让

                        # 应用避让调整
                        adjustment = 0.3 * direction * (self.safety_thresh - dist)
                        adjusted[t] += adjustment

                        # 确保后续帧也适当调整
                        if t + 1 < len(adjusted):
                            adjusted[t + 1] += adjustment * 0.7
        return adjusted


# 测试代码
if __name__ == "__main__":
    # 模拟配置
    class MockConfig:
        def __init__(self):
            self.checkpoint_path = "./checkpoint"
            self.checkpoint_name = "test_model"
            self.cache_dir = "./cache"
            self.obs_len = 8
            self.pred_len = 12  # 添加 pred_len 属性
            self.max_target_length = 100
            self.num_beams = 3
            self.iterative_prediction = True
            self.max_iterations = 3


    # 创建模拟配置
    cfg = MockConfig()

    # 初始化记忆库
    memory_bank = MemoryBank()

    # 创建代理
    agent = PredictiveEgoAgent(cfg, memory_bank=memory_bank)

    print("===== 迭代预测测试 =====")
    # 模拟数据
    ego_obs = np.array([[1.0, 2.0], [1.2, 2.1], [1.4, 2.3]])
    neighbors_obs = [
        np.array([[3.0, 4.0], [3.1, 4.1], [3.3, 4.2]]),
        np.array([[0.5, 1.0], [0.6, 1.1], [0.7, 1.2]])
    ]
    scene_id = "eth_scene1"
    frame = 100

    # 执行迭代预测
    final_pred = agent.predict_trajectory(ego_obs, neighbors_obs, scene_id, frame)
    print(f"迭代预测结果: {final_pred}")

    # 检查记忆库
    print("\n===== 记忆库检查 =====")
    ego_pred = memory_bank.get_prediction(scene_id, frame, 0)
    print(f"自身预测: {ego_pred}")

    neighbor1_pred = memory_bank.get_prediction(scene_id, frame, 1)
    print(f"邻居1预测: {neighbor1_pred}")

    neighbor2_pred = memory_bank.get_prediction(scene_id, frame, 2)
    print(f"邻居2预测: {neighbor2_pred}")