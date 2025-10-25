import re
import numpy as np
from typing import List, Optional

# 默认格式配置 - 更简洁的格式
traj_prefix = "["
traj_suffix = "]"
traj_separator = " "
coord_prefix = ""
coord_suffix = ""
coord_template = "{:.2f}"
coord_separator = ","


def change_template(template: dict):
    """更新轨迹文本转换模板"""
    global traj_prefix, traj_suffix, traj_separator, coord_prefix, coord_suffix, coord_template, coord_separator
    for key, value in template.items():
        if key in globals():
            globals()[key] = value


def traj2text(trajectory: np.ndarray, prefix: str = "", suffix: str = "") -> str:
    """
    将轨迹数组转换为简洁文本格式
    输入: (frame, dim) 形状的numpy数组
    输出: "[x1,y1 x2,y2 ...]"
    """
    frame, dim = trajectory.shape
    coord_texts = []
    for i in range(frame):
        coord = []
        for j in range(dim):
            # 根据当前模板格式化坐标值
            coord.append(coord_template.format(trajectory[i, j]))
        coord_texts.append(coord_separator.join(coord))

    # 组合所有坐标点
    coords_str = traj_separator.join(coord_texts)

    return prefix + traj_prefix + coords_str + traj_suffix + suffix


def text2traj(description: str, frame: int = 12, dim: int = 2) -> Optional[np.ndarray]:
    """
    从文本解析轨迹坐标，支持多种格式：
    1. 标准格式: "[x1,y1 x2,y2]"
    2. 带前缀格式: "My trajectory: [x1,y1 x2,y2]"
    3. 简化格式: "x1,y1 x2,y2"
    """
    try:
        # 清除多余文本（如"Pedestrian 0's trajectory:"）
        if ":" in description:
            description = description.split(":")[-1].strip()

        # 提取核心轨迹部分（在方括号内）
        if "[" in description and "]" in description:
            start_idx = description.find("[") + 1
            end_idx = description.find("]")
            description = description[start_idx:end_idx].strip()

        # 提取所有数字
        numbers = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", description)

        # 转换为浮点数
        numbers = [float(n) for n in numbers]

        # 计算需要的数据点数量
        required_numbers = frame * dim

        # 处理数字数量不足的情况
        if len(numbers) < required_numbers:
            # 用最后一个坐标填充
            last_coord = numbers[-dim:] if numbers else [0.0] * dim
            padding = last_coord * (required_numbers - len(numbers)) // dim
            numbers.extend(padding)

        # 处理多余数字的情况
        if len(numbers) > required_numbers:
            numbers = numbers[:required_numbers]

        # 转换为轨迹数组
        traj = np.array(numbers).reshape(-1, dim)

        # 确保正确长度
        if len(traj) > frame:
            return traj[:frame]
        return traj
    except:
        return None


def batch_traj2txt(traj_list, prefix: str = "", suffix: str = "") -> List[str]:
    """批量转换轨迹到文本"""
    return [traj2text(traj, prefix, suffix) for traj in traj_list]


def batch_text2traj(desc_list, frame: int = 12, dim: int = 2) -> List[Optional[np.ndarray]]:
    """批量解析文本到轨迹"""
    return [text2traj(desc, frame, dim) for desc in desc_list]


if __name__ == "__main__":
    # 测试用例
    test_traj = np.array([[1.23, 4.56], [7.89, 0.12]])

    # 测试转换
    print("原始轨迹:", test_traj)

    # 默认格式
    text_default = traj2text(test_traj)
    print("默认格式:", text_default)
    parsed_default = text2traj(text_default, frame=2)
    print("解析结果:", parsed_default)

    # 像素坐标格式
    change_template({"coord_template": "{:.1f}"})
    text_pixel = traj2text(test_traj)
    print("像素格式:", text_pixel)
    parsed_pixel = text2traj(text_pixel, frame=2)
    print("解析结果:", parsed_pixel)

    # 带前缀的文本
    prefixed_text = "My trajectory: [1.2,3.4 5.6,7.8]"
    print("带前缀文本:", prefixed_text)
    parsed_prefixed = text2traj(prefixed_text, frame=2)
    print("解析结果:", parsed_prefixed)

    # 不完整轨迹
    partial_text = "1.2,3.4"  # 只有一点
    print("不完整文本:", partial_text)
    parsed_partial = text2traj(partial_text, frame=2)
    print("解析结果:", parsed_partial)