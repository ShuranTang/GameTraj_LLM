import os
import sys

# 获取当前脚本的绝对路径
current_script_path = os.path.abspath(__file__)
# 获取项目根目录
project_root = os.path.dirname(os.path.dirname(current_script_path))
# 添加到 Python 搜索路径
sys.path.insert(0, project_root)

import json
import copy
import argparse
import numpy as np
from tqdm import tqdm
from typing import List, Dict, Any, Optional, Tuple
from utils.dataloader import get_dataloader
from utils.converter import batch_traj2txt, change_template
from utils.utils import reproducibility_settings, round_floats
from utils.homography import world2image, image2world, generate_homography

# Constants
IMAGE_SCALE_DOWN = 0.25
AUGMENTATION_SHIFT = [-2, -1, 0, 1, 2]
NUMPED_THRESHOLD = 5
COORD_PRECISION = {"meter": "{:.2f}", "pixel": "{:.1f}"}  # 像素坐标保留1位小数
DIRECTION_RADIUS_THRESHOLD = 0.2
DIRECTION_BACKWARD_THRESHOLD = 90
DIRECTION_FORWARD_THRESHOLD = 30
GROUP_DIST_THRESHOLD = 1.0
COLLISION_DIST_THRESHOLD = 0.3
MIMICRY_DISP_THRESHOLD = 0.1

# 精简后的轨迹模板（移除非必要字段）
hist_ped_template = "Pedestrian {} history: {}"
pred_ped_template = "Pedestrian {} prediction: {}"

# Ego预测专用模板（使用位置参数）
ego_templates = {
    "self_intro": "I am Pedestrian {0} in scene {1}",
    "self_history": "My history: {0}",
    "neighbor_hist": "Neighbor {0} history: {1}",
    "neighbor_pred": "Neighbor {0} prediction: {1}",  # 关键字段：邻居预测
    "prediction_query": "Predict my next {0} steps trajectory:",
    "answer_format": "My predicted trajectory: {0}"
}


def get_direction_type(obs_traj: np.ndarray, pred_traj: np.ndarray) -> int:
    """Determine movement direction type"""
    full_traj = np.concatenate([obs_traj, pred_traj], axis=1)[0]
    full_traj_disp = full_traj[1:] - full_traj[:-1]

    if np.linalg.norm(full_traj[-1] - full_traj[0]) < DIRECTION_RADIUS_THRESHOLD:
        return 4  # Stopped

    dir_vec = full_traj[1] - full_traj[0]
    rot = np.arctan2(dir_vec[1], dir_vec[0])
    rot_mat = np.array([
        [np.cos(rot), np.sin(-rot)],
        [np.sin(rot), np.cos(rot)]
    ])
    future_disp = full_traj_disp[-pred_traj.shape[1]:] @ rot_mat
    future_dir = np.arctan2(future_disp[:, 1], future_disp[:, 0]).mean() * 180 / np.pi

    if future_dir < -DIRECTION_BACKWARD_THRESHOLD or future_dir > DIRECTION_BACKWARD_THRESHOLD:
        return 1  # Backward
    elif future_dir > DIRECTION_FORWARD_THRESHOLD:
        return 2  # Left
    elif future_dir < -DIRECTION_FORWARD_THRESHOLD:
        return 3  # Right
    return 0  # Forward


def get_group_id(obs_traj: np.ndarray, pred_traj: np.ndarray) -> Optional[int]:
    """Find group member ID if exists"""
    full_traj = np.concatenate([obs_traj, pred_traj], axis=1)
    distances = np.linalg.norm(full_traj[1:] - full_traj[:1], axis=-1)
    mask = np.all(distances < GROUP_DIST_THRESHOLD, axis=-1)
    nearest = distances.mean(axis=-1).argsort()
    for idx in nearest:
        if mask[idx]:
            return idx + 1
    return None


def get_collision_id(obs_traj: np.ndarray, pred_traj: np.ndarray) -> Optional[int]:
    """Find collision risk ID if exists"""
    distances = np.linalg.norm(pred_traj[1:] - pred_traj[:1], axis=-1)
    mask = np.any(distances < COLLISION_DIST_THRESHOLD, axis=-1)
    nearest = distances.min(axis=-1).argsort()
    for idx in nearest:
        if mask[idx]:
            return idx + 1
    return None


def get_mimicry_id(obs_traj: np.ndarray, pred_traj: np.ndarray) -> Optional[int]:
    """Find mimicry pedestrian ID if exists"""
    full_traj = np.concatenate([obs_traj, pred_traj], axis=1)
    displacements = full_traj[:, 1:] - full_traj[:, :-1]
    dist = np.linalg.norm(displacements[1:] - displacements[:1], axis=-1)
    mask = dist.mean(axis=-1) < MIMICRY_DISP_THRESHOLD
    nearest = dist.mean(axis=-1).argsort()
    for idx in nearest:
        if mask[idx]:
            return idx + 1
    return None


def _simple_prediction(obs_traj: np.ndarray, pred_len: int) -> np.ndarray:
    """
    使用简单线性外推生成邻居预测轨迹（预处理阶段伪标签）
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


def ensure_serializable(data):
    """
    递归确保所有数据可被JSON序列化
    处理所有NumPy类型和Python原生类型的转换
    """
    if isinstance(data, (np.integer, int)):
        return int(data)
    elif isinstance(data, (np.floating, float)):
        return float(data)
    elif isinstance(data, (np.bool_, bool)):
        return bool(data)
    elif isinstance(data, np.ndarray):
        return [ensure_serializable(x) for x in data.tolist()]
    elif isinstance(data, dict):
        return {k: ensure_serializable(v) for k, v in data.items()}
    elif isinstance(data, (list, tuple)):
        return [ensure_serializable(v) for v in data]
    else:
        return data


def preprocess_dataset(
        dataset: str,
        phase: str,
        obs_len: int,
        pred_len: int,
        coord_system: str = "meter",
        use_scene_context: bool = True,
        multimodal: List[str] = ["neighbor_forecast", "ego_forecast"],  # 只保留两种任务类型
        augment: List[str] = ["shuffle", "shift", "flip", "swap", "reverse"],
        postfix: str = "-multimodal"
) -> None:
    """预处理数据集并保存为JSON格式"""
    # 初始化路径和目录
    data_dir = os.path.join("./datasets", dataset)
    os.makedirs("./datasets/preprocessed", exist_ok=True)
    dst_file = os.path.join(
        "./datasets/preprocessed",
        f"{dataset}-{phase}-{obs_len}-{pred_len}-{coord_system}{postfix}.json"
    )

    if phase != "train":
        augment = []  # 验证和测试集不做数据增强

    # 设置可复现性
    reproducibility_settings()

    # 更新坐标精度模板
    change_template({"coord_template": COORD_PRECISION[coord_system]})

    # 获取数据加载器
    dataloader = get_dataloader(data_dir, phase, obs_len, pred_len, batch_size=1)

    # 获取场景相关信息
    homography = dataloader.dataset.homography
    scene_img = dataloader.dataset.scene_img
    scene_desc = dataloader.dataset.scene_desc

    # 像素坐标系统下的homography转换
    if coord_system == "pixel":
        for k, v in homography.items():
            homography[k] = ensure_serializable(v @ generate_homography(scale=IMAGE_SCALE_DOWN))

    processed_data = {m: [] for m in multimodal}

    # 处理每个batch
    for batch in tqdm(dataloader, desc=f"Processing {dataset} {phase}"):
        # 保持numpy数组形式以便处理
        obs_traj = batch['obs_traj'].numpy()
        pred_traj = batch['pred_traj'].numpy()
        non_linear_ped = batch['non_linear_ped'].numpy()
        seq_start_end = batch['seq_start_end'].numpy()
        frame = batch['frame'].numpy()
        scene_id = batch['scene_id']
        n_ped = obs_traj.shape[0]  # 获取行人数量

        # 生成数据增强参数
        aug_params = [{"shift": np.array([0, 0]), "flip": False, "swap": False, "reverse": False}]
        if "shift" in augment:
            aug_params += [
                {"shift": np.array([x, y]), "flip": False, "swap": False, "reverse": False}
                for x in AUGMENTATION_SHIFT for y in AUGMENTATION_SHIFT
            ]
        if "flip" in augment:
            aug_params += [{"shift": ap["shift"], "flip": True, "swap": False, "reverse": False}
                           for ap in copy.deepcopy(aug_params)]
        if "swap" in augment:
            aug_params += [{"shift": ap["shift"], "flip": ap["flip"], "swap": True, "reverse": False}
                           for ap in copy.deepcopy(aug_params)]
        if "reverse" in augment:
            aug_params += [{"shift": ap["shift"], "flip": ap["flip"], "swap": ap["swap"], "reverse": True}
                           for ap in copy.deepcopy(aug_params)]

        # 处理每个行人作为潜在的ego agent
        for ped_id in range(n_ped):
            obs_traj_trunc = obs_traj.copy()
            pred_traj_trunc = pred_traj.copy()

            # 选择附近的行人
            obs_target = obs_traj_trunc[[ped_id]]
            distances = np.linalg.norm(obs_traj_trunc - obs_target, axis=-1)[:, -1]
            nearest = distances.argsort()
            selected = nearest[:NUMPED_THRESHOLD]
            if "shuffle" in augment and len(selected) > 2:
                np.random.shuffle(selected[1:])
            obs_traj_trunc = obs_traj_trunc[selected]
            pred_traj_trunc = pred_traj_trunc[selected]
            n_ped_temp = obs_traj_trunc.shape[0]

            # 找到当前行人在邻居集合中的位置
            ego_index_in_neighbors = np.where(selected == ped_id)[0][0]

            # 应用数据增强前生成邻居预测伪标签（简单线性外推）
            neighbor_preds = []
            for i in range(n_ped_temp):
                if i != ego_index_in_neighbors:  # 排除ego自身
                    pred = _simple_prediction(obs_traj_trunc[i], pred_len)
                    neighbor_preds.append(pred)
                else:
                    neighbor_preds.append(None)  # ego自身占位

            # 坐标转换
            if coord_system == "pixel":
                H = homography[scene_id[ped_id]]
                obs_traj_trunc = world2image(obs_traj_trunc, H).astype(np.int32)
                pred_traj_trunc = world2image(pred_traj_trunc, H).astype(np.int32)
                # 转换邻居预测伪标签
                for i in range(len(neighbor_preds)):
                    if neighbor_preds[i] is not None:
                        neighbor_preds[i] = world2image(neighbor_preds[i], H).astype(np.int32)

            # 应用数据增强
            for ap in aug_params:
                obs_aug = obs_traj_trunc.copy()
                pred_aug = pred_traj_trunc.copy()
                neighbor_preds_aug = copy.deepcopy(neighbor_preds)  # 复制邻居预测

                # 应用几何变换
                obs_aug += ap["shift"][None, None, :]
                pred_aug += ap["shift"][None, None, :]

                # 邻居预测也应用相同变换
                for i in range(len(neighbor_preds_aug)):
                    if neighbor_preds_aug[i] is not None:
                        neighbor_preds_aug[i] += ap["shift"]

                if ap["flip"]:
                    if coord_system == "pixel":
                        img_size = (np.array(scene_img[scene_id[ped_id]].size) * IMAGE_SCALE_DOWN).astype(np.int32)
                    else:
                        mid = [3.0, 5.0] if scene_id[ped_id] == "biwi_eth" else [2.5, -3.0] if scene_id[
                                                                                                   ped_id] == "biwi_hotel" else [
                            7.5, 7.5]
                        img_size = np.array(mid)
                    obs_aug = -obs_aug + img_size
                    pred_aug = -pred_aug + img_size
                    # 邻居预测也应用翻转
                    for i in range(len(neighbor_preds_aug)):
                        if neighbor_preds_aug[i] is not None:
                            neighbor_preds_aug[i] = -neighbor_preds_aug[i] + img_size

                if ap["swap"]:
                    obs_aug = obs_aug[:, :, [1, 0]]
                    pred_aug = pred_aug[:, :, [1, 0]]
                    # 邻居预测也应用坐标交换
                    for i in range(len(neighbor_preds_aug)):
                        if neighbor_preds_aug[i] is not None:
                            neighbor_preds_aug[i] = neighbor_preds_aug[i][:, [1, 0]]

                if ap["reverse"]:
                    full_aug = np.concatenate([obs_aug, pred_aug], axis=1)[:, ::-1]
                    obs_aug = full_aug[:, :obs_len]
                    pred_aug = full_aug[:, obs_len:]
                    # 邻居预测也应用时序反转
                    for i in range(len(neighbor_preds_aug)):
                        if neighbor_preds_aug[i] is not None:
                            neighbor_preds_aug[i] = neighbor_preds_aug[i][::-1]

                # 生成文本数据
                scene_context = scene_desc[scene_id[ped_id]] if use_scene_context else ""


                if "neighbor_forecast" in multimodal:
                    # 为每个邻居生成预测任务数据（跳过ego自身）
                    for neighbor_idx in range(n_ped_temp):
                        if neighbor_idx == ego_index_in_neighbors:  # 跳过ego自身
                            continue

                        neighbor_sample = {
                            "task_type": "neighbor_forecast",
                            "scene": scene_id[ped_id],
                            "frame": int(frame[ped_id]),
                            "ped_id": neighbor_idx,
                            "obs_traj": ensure_serializable(obs_aug[neighbor_idx]),
                            "pred_traj": ensure_serializable(pred_aug[neighbor_idx]),
                            "non_linear_ped": int(non_linear_ped[ped_id]),
                            "is_ego": False,
                            "context": scene_context
                        }
                        processed_data["neighbor_forecast"].append(neighbor_sample)

                if "ego_forecast" in multimodal:
                    # 收集邻居信息（包括历史轨迹和预测轨迹，跳过ego自身）
                    neighbors_info = []
                    for i in range(n_ped_temp):
                        if i == ego_index_in_neighbors:  # 跳过ego自身
                            continue

                        neighbor_info = {
                            "ped_id": i,
                            "obs_traj": ensure_serializable(obs_aug[i]),
                            "pred_traj": ensure_serializable(neighbor_preds_aug[i]) if neighbor_preds_aug[
                                                                                           i] is not None else None
                        }
                        neighbors_info.append(neighbor_info)

                    ego_sample = {
                        "task_type": "ego_forecast",
                        "scene": scene_id[ped_id],
                        "frame": int(frame[ped_id]),
                        "ped_id": ped_id,
                        "obs_traj": ensure_serializable(obs_aug[ego_index_in_neighbors]),
                        "pred_traj": ensure_serializable(pred_aug[ego_index_in_neighbors]),
                        "neighbors": neighbors_info,
                        "non_linear_ped": int(non_linear_ped[ped_id]),
                        "is_ego": True,
                        "context": scene_context
                    }
                    processed_data["ego_forecast"].append(ego_sample)

    # 保存到JSON文件
    with open(dst_file, "w", encoding="utf-8") as f:
        # 将所有任务类型的数据合并为一个列表
        all_data = []
        for task_type in multimodal:
            all_data.extend(processed_data[task_type])

        # 按帧和行人ID排序以保持顺序
        all_data.sort(key=lambda x: (x["scene"], x["frame"], x["ped_id"]))

        for item in all_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Preprocessing completed. Saved to {dst_file}. "
          f"Generated {sum(len(lst) for lst in processed_data.values())} samples.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default="eth", type=str, help="Dataset name")
    parser.add_argument('--phase', default="train", type=str, help="train/val/test")
    parser.add_argument('--multimodal', nargs='+', default=["neighbor_forecast", "ego_forecast"],
                        help="List of tasks to generate: neighbor_forecast, ego_forecast")
    args = parser.parse_args()

    datasets = [args.dataset] if args.dataset != "all" else ["eth", "hotel", "univ", "zara1", "zara2"]
    phases = [args.phase] if args.phase != "all" else ["train", "val", "test"]

    for dataset in datasets:
        for phase in phases:
            print(f"Processing {dataset} {phase}")
            preprocess_dataset(
                dataset=dataset,
                phase=phase,
                obs_len=8,
                pred_len=12,
                coord_system="pixel",
                multimodal=args.multimodal,
                postfix="-multimodal"
            )