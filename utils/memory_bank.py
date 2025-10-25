import numpy as np
from collections import defaultdict
from scipy.spatial import KDTree
import torch


class MemoryBank:
    """
    轻量级记忆库实现，用于存储和检索迭代预测过程中的轨迹信息

    功能：
    1. 按场景存储多轮预测结果
    2. 支持按行人ID和迭代轮次检索预测
    3. 空间索引加速邻居查询
    4. 预测置信度计算
    5. 轨迹版本管理

    结构：
    {
        scene_id: {
            frame: {
                ped_id: {
                    iteration: {
                        "prediction": np.array,  # 预测轨迹 [pred_len, 2]
                        "position": np.array,     # 预测终点位置 [2]
                        "confidence": float      # 预测置信度
                    }
                }
            }
        }
    }
    """

    def __init__(self):
        # 主存储结构：嵌套字典
        self.store = defaultdict(
            lambda: defaultdict(
                lambda: defaultdict(dict)
            )
        )

        # 空间索引：{scene_id: {frame: KDTree}}
        self.spatial_index = defaultdict(
            lambda: defaultdict(lambda: None)
        )

        # 位置缓存：{scene_id: {frame: {ped_id: position}}}
        self.position_cache = defaultdict(
            lambda: defaultdict(dict)
        )

    def save_prediction(self, scene_id, frame, ped_id, iteration, prediction):
        """
        保存预测到记忆库

        参数:
            scene_id: 场景ID
            frame: 帧序号
            ped_id: 行人ID
            iteration: 迭代轮次
            prediction: 预测轨迹 [pred_len, 2]
        """
        # 提取终点位置
        position = prediction[-1].copy()

        # 计算置信度
        confidence = self._calculate_confidence(prediction)

        # 存储预测信息
        self.store[scene_id][frame][ped_id][iteration] = {
            "prediction": prediction.copy(),
            "position": position,
            "confidence": confidence
        }

        # 更新位置缓存
        self.position_cache[scene_id][frame][ped_id] = position

        # 标记需要重建空间索引
        self.spatial_index[scene_id][frame] = None

    def get_prediction(self, scene_id, frame, ped_id, iteration=None):
        """
        获取指定行人的预测

        参数:
            scene_id: 场景ID
            frame: 帧序号
            ped_id: 行人ID
            iteration: 迭代轮次（None表示最新预测）

        返回:
            预测轨迹或None（如果不存在）
        """
        ped_data = self.store[scene_id][frame].get(ped_id)
        if not ped_data:
            return None

        if iteration is None:
            # 获取最高轮次的预测
            iterations = sorted(ped_data.keys())
            if not iterations:
                return None
            return ped_data[iterations[-1]]["prediction"]

        # 获取指定轮次的预测
        pred_entry = ped_data.get(iteration)
        return pred_entry["prediction"] if pred_entry else None

    def get_neighbors(self, scene_id, frame, position, radius=5.0, iteration=None):
        """
        获取指定位置附近的预测

        参数:
            scene_id: 场景ID
            frame: 帧序号
            position: 查询位置 [x, y]
            radius: 查询半径（单位：米）
            iteration: 迭代轮次（None表示最新预测）

        返回:
            邻居预测列表 [prediction1, prediction2, ...]
        """
        # 确保空间索引已构建
        self._build_spatial_index(scene_id, frame)

        # 获取KDTree索引
        tree = self.spatial_index[scene_id][frame]
        if tree is None:
            return []

        # 查询半径内的邻居
        indices = tree.query_ball_point(position, radius)
        neighbors = []

        # 获取每个邻居的预测
        for idx in indices:
            ped_id = self.index_mapping[scene_id][frame][idx]
            pred = self.get_prediction(scene_id, frame, ped_id, iteration)
            if pred is not None:
                neighbors.append(pred)

        return neighbors

    def get_confidence(self, scene_id, frame, ped_id, iteration=None):
        """
        获取预测的置信度

        参数:
            scene_id: 场景ID
            frame: 帧序号
            ped_id: 行人ID
            iteration: 迭代轮次（None表示最新预测）

        返回:
            置信度分数（0.0-1.0）或None（如果不存在）
        """
        ped_data = self.store[scene_id][frame].get(ped_id)
        if not ped_data:
            return None

        if iteration is None:
            # 获取最高轮次的置信度
            iterations = sorted(ped_data.keys())
            if not iterations:
                return None
            return ped_data[iterations[-1]]["confidence"]

        # 获取指定轮次的置信度
        pred_entry = ped_data.get(iteration)
        return pred_entry["confidence"] if pred_entry else None

    def get_all_predictions(self, scene_id, frame, iteration=None):
        """
        获取场景中所有行人的预测

        参数:
            scene_id: 场景ID
            frame: 帧序号
            iteration: 迭代轮次（None表示最新预测）

        返回:
            字典：{ped_id: prediction}
        """
        predictions = {}
        for ped_id in self.store[scene_id][frame].keys():
            pred = self.get_prediction(scene_id, frame, ped_id, iteration)
            if pred is not None:
                predictions[ped_id] = pred
        return predictions

    def clear_scene(self, scene_id):
        """清空指定场景的所有数据"""
        if scene_id in self.store:
            del self.store[scene_id]
        if scene_id in self.spatial_index:
            del self.spatial_index[scene_id]
        if scene_id in self.position_cache:
            del self.position_cache[scene_id]
        if hasattr(self, 'index_mapping') and scene_id in self.index_mapping:
            del self.index_mapping[scene_id]

    def _build_spatial_index(self, scene_id, frame):
        """构建或更新空间索引"""
        # 如果索引已存在且有效，则跳过
        if self.spatial_index[scene_id][frame] is not None:
            return

        # 获取当前位置缓存
        positions = self.position_cache[scene_id].get(frame)
        if not positions:
            return

        # 准备索引数据
        ped_ids = list(positions.keys())
        points = np.array([positions[pid] for pid in ped_ids])

        # 为当前场景和帧创建映射
        if not hasattr(self, 'index_mapping'):
            self.index_mapping = defaultdict(
                lambda: defaultdict(dict)
            )

        # 创建映射：索引位置 -> 行人ID
        self.index_mapping[scene_id][frame] = {
            i: ped_ids[i] for i in range(len(ped_ids))
        }

        # 构建KDTree
        if len(points) > 0:
            self.spatial_index[scene_id][frame] = KDTree(points)

    def _calculate_confidence(self, prediction):
        """
        计算预测置信度

        基于：
        1. 轨迹平滑度
        2. 速度一致性
        3. 加速度合理性

        返回:
            0.0-1.0之间的置信度分数
        """
        if len(prediction) < 2:
            return 0.5  # 默认值

        # 计算速度向量
        velocities = prediction[1:] - prediction[:-1]

        # 1. 轨迹平滑度（速度变化率）
        speed_changes = np.linalg.norm(velocities[1:] - velocities[:-1], axis=1)
        smoothness = np.exp(-np.mean(speed_changes))

        # 2. 速度一致性（方向变化）
        directions = velocities / (np.linalg.norm(velocities, axis=1, keepdims=True) + 1e-6)
        dir_diffs = np.arccos(np.clip(np.sum(directions[1:] * directions[:-1], axis=1), -1, 1))
        dir_consistency = np.exp(-np.mean(np.abs(dir_diffs)))

        # 3. 加速度合理性（避免过大加速度）
        accels = velocities[1:] - velocities[:-1]
        accel_magnitudes = np.linalg.norm(accels, axis=1)
        accel_score = np.exp(-np.mean(accel_magnitudes))

        # 综合评分
        confidence = (smoothness + dir_consistency + accel_score) / 3
        return float(confidence)

    def get_prediction_history(self, scene_id, frame, ped_id):
        """
        获取行人所有迭代轮次的预测历史

        参数:
            scene_id: 场景ID
            frame: 帧序号
            ped_id: 行人ID

        返回:
            字典：{iteration: prediction}
        """
        history = {}
        ped_data = self.store[scene_id][frame].get(ped_id)
        if ped_data:
            for iter_num, pred_entry in ped_data.items():
                history[iter_num] = pred_entry["prediction"].copy()
        return history

    def fuse_predictions(self, scene_id, frame, ped_id, weights=None):
        """
        融合多轮预测结果

        参数:
            scene_id: 场景ID
            frame: 帧序号
            ped_id: 行人ID
            weights: 各轮次的权重（None表示平均加权）

        返回:
            融合后的预测轨迹
        """
        history = self.get_prediction_history(scene_id, frame, ped_id)
        if not history:
            return None

        iterations = sorted(history.keys())
        predictions = [history[iter] for iter in iterations]

        # 默认权重：越新的预测权重越高
        if weights is None:
            weights = np.linspace(0.1, 0.9, num=len(predictions))
            weights /= weights.sum()  # 归一化

        # 加权平均
        fused = np.zeros_like(predictions[0])
        for i, pred in enumerate(predictions):
            fused += weights[i] * pred

        return fused

    def get_all_data(self, scene_id=None, frame=None):
        """
        获取所有数据（用于调试或保存）

        参数:
            scene_id: 可选，指定场景
            frame: 可选，指定帧

        返回:
            字典格式的完整数据
        """
        if scene_id is not None:
            if frame is not None:
                return self.store[scene_id][frame]
            return self.store[scene_id]
        return dict(self.store)