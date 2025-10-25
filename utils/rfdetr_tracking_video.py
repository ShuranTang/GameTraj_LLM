import supervision as sv  
import numpy as np  
from rfdetr import RFDETRLarge  
import pandas as pd  
import cv2 
from collections import defaultdict
import time
import os
import json
from datetime import datetime

class PersonDetectorTracker:
    def __init__(self, config):
        self.config = config
        self.model = RFDETRLarge(resolution=config.get('resolution', 560))
        
        # 追踪器设置
        self.tracker = sv.ByteTrack(
            frame_rate=config.get('fps', 30), 
            minimum_consecutive_frames=config.get('min_consecutive_frames', 3)
        )
        
        # 行人轨迹历史存储
        self.trajectories = defaultdict(list)
        self.ready_pedestrians = set()  # 存储已经准备好预测的行人ID
        self.obs_len = config.get('obs_len', 8)  # 观测长度
        self.max_history = config.get('max_history', 30)  # 最大历史轨迹长度
        
        # 行人ID映射（保持ID一致性）
        self.pedestrian_id_map = {}
        self.next_ped_id = 1
        
        # 可视化设置
        self.thickness = sv.calculate_optimal_line_thickness(
            resolution_wh=config.get('resolution_wh', (1280, 720))
        )
        self.text_scale = sv.calculate_optimal_text_scale(
            resolution_wh=config.get('resolution_wh', (1280, 720))
        )
        self.color = sv.ColorPalette.from_hex([
            "#ffff00", "#ff9b00", "#ff6666", "#ff47a3", "#ff47ff", "#47ff47",
            "#99ff00", "#0a85ff", "#47ffff", "#0aff85", "#a347ff", "#8585ff"
        ])
        
        # 标注器初始化
        self.box_annotator = sv.BoxAnnotator(
            color=self.color, 
            color_lookup=sv.ColorLookup.TRACK, 
            thickness=self.thickness
        )
        self.label_annotator = sv.LabelAnnotator(
            color=self.color, 
            color_lookup=sv.ColorLookup.TRACK,
            text_scale=self.text_scale, 
            text_position=sv.Position.BOTTOM_CENTER,
            text_color=sv.Color.BLACK
        )
        self.trace_annotator = sv.TraceAnnotator(
            color=self.color, 
            color_lookup=sv.ColorLookup.TRACK,
            thickness=self.thickness, 
            trace_length=config.get('trace_length', 60),
            position=sv.Position.BOTTOM_CENTER
        )
        
        # 数据存储设置
        self.data_dir = config.get('data_dir', './detection_data')
        os.makedirs(self.data_dir, exist_ok=True)
        self.trajectory_file = os.path.join(self.data_dir, f"detections_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
        
        # 创建CSV文件头
        with open(self.trajectory_file, 'w') as f:
            f.write("frame_id,timestamp,pedestrian_id,x,y,confidence\n")
        
        # 性能监控
        self.frame_count = 0
        self.start_time = time.time()
        
        print(f"PersonDetectorTracker initialized with config: {config}")
    
    def process_frame(self, frame, frame_id=None):
        """
        处理单帧并返回检测结果
        
        参数:
            frame: 输入图像帧
            frame_id: 帧ID（可选）
            
        返回:
            dict: 包含行人ID和位置的字典 {ped_id: (x, y)}
        """
        if frame_id is None:
            frame_id = self.frame_count
            self.frame_count += 1
        
        # 行人检测
        detections = self.model.predict(frame, confidence=self.config.get('confidence_threshold', 0.2))
        detections = self.tracker.update_with_detections(detections=detections)
        
        # 筛选出行人检测结果（类别ID为1.0）
        if detections.class_id is not None:
            person_indices = detections.class_id == 1.0
            person_detections = detections[person_indices]
        else:
            person_detections = sv.Detections.empty()
        
        # 获取检测框底部中心点（像素坐标）
        pixel_points = person_detections.get_anchors_coordinates(anchor=sv.Position.BOTTOM_CENTER)
        
        # 更新轨迹历史并映射追踪器ID到持久ID
        current_detections = {}
        timestamp = datetime.now()
        
        for tracker_id, (x_pixel, y_pixel), confidence in zip(
            person_detections.tracker_id, pixel_points, person_detections.confidence):
            
            # 映射追踪器ID到持久行人ID
            if tracker_id not in self.pedestrian_id_map:
                self.pedestrian_id_map[tracker_id] = self.next_ped_id
                self.next_ped_id += 1
            
            ped_id = self.pedestrian_id_map[tracker_id]
            
            # 更新轨迹历史
            if ped_id in self.trajectories:
                self.trajectories[ped_id].append((x_pixel, y_pixel))
                # 保持历史长度不超过max_history
                if len(self.trajectories[ped_id]) > self.max_history:
                    self.trajectories[ped_id] = self.trajectories[ped_id][-self.max_history:]
            else:
                self.trajectories[ped_id] = [(x_pixel, y_pixel)]
            
            # 检查是否达到观测长度
            if len(self.trajectories[ped_id]) >= self.obs_len:
                self.ready_pedestrians.add(ped_id)
            
            current_detections[ped_id] = (x_pixel, y_pixel)
            
            # 保存检测数据到文件
            self.save_detection_data(frame_id, timestamp, ped_id, x_pixel, y_pixel, confidence)
        
        # 定期清理不再出现的行人
        if frame_id % 100 == 0:
            self.cleanup_old_pedestrians(current_detections.keys())
        
        return current_detections
    
    def get_trajectory_history(self, ped_id):
        """获取指定行人的轨迹历史"""
        return self.trajectories.get(ped_id, [])
    
    def get_ready_trajectories(self):
        """获取已经准备好预测的行人轨迹（达到观测长度的行人）"""
        ready_trajectories = {}
        for ped_id in self.ready_pedestrians:
            if ped_id in self.trajectories and len(self.trajectories[ped_id]) >= self.obs_len:
                # 返回最后obs_len个点的轨迹
                ready_trajectories[ped_id] = np.array(self.trajectories[ped_id][-self.obs_len:])
        return ready_trajectories
    
    def get_all_trajectories(self):
        """获取所有行人的轨迹历史"""
        return dict(self.trajectories)
    
    def save_detection_data(self, frame_id, timestamp, ped_id, x, y, confidence):
        """保存检测数据到CSV文件"""
        with open(self.trajectory_file, 'a') as f:
            f.write(f"{frame_id},{timestamp},{ped_id},{x:.2f},{y:.2f},{confidence:.4f}\n")
    
    def cleanup_old_pedestrians(self, current_ped_ids):
        """清理不再出现的行人轨迹"""
        ped_ids_to_remove = []
        for ped_id in list(self.trajectories.keys()):
            if ped_id not in current_ped_ids:
                ped_ids_to_remove.append(ped_id)
        
        for ped_id in ped_ids_to_remove:
            if ped_id in self.trajectories:
                del self.trajectories[ped_id]
            if ped_id in self.ready_pedestrians:
                self.ready_pedestrians.remove(ped_id)
    
    def draw_detections(self, frame, detections):
        """
        在帧上绘制检测结果和轨迹
        
        参数:
            frame: 输入图像帧
            detections: 检测结果字典
            
        返回:
            绘制后的图像帧
        """
        # 创建用于绘制的Detections对象
        if not detections:
            return frame
            
        # 准备绘制数据
        boxes = []
        tracker_ids = []
        confidences = []
        
        for ped_id, (x, y) in detections.items():
            # 创建边界框（以点为中心，大小为20x20像素）
            box_size = 20
            x1, y1 = int(x - box_size/2), int(y - box_size/2)
            x2, y2 = int(x + box_size/2), int(y + box_size/2)
            boxes.append([x1, y1, x2, y2])
            tracker_ids.append(ped_id)
            confidences.append(0.9)  # 默认置信度
        
        if not boxes:
            return frame
            
        # 创建Detections对象
        detections_for_draw = sv.Detections(
            xyxy=np.array(boxes),
            confidence=np.array(confidences),
            tracker_id=np.array(tracker_ids)
        )
        
        # 绘制检测框和标签
        annotated_frame = self.box_annotator.annotate(
            scene=frame.copy(),
            detections=detections_for_draw
        )
        
        # 绘制标签
        labels = [f"Ped {tracker_id}" for tracker_id in tracker_ids]
        annotated_frame = self.label_annotator.annotate(
            scene=annotated_frame,
            detections=detections_for_draw,
            labels=labels
        )
        
        # 绘制轨迹
        annotated_frame = self.trace_annotator.annotate(
            scene=annotated_frame,
            detections=detections_for_draw
        )
        
        # 绘制FPS信息
        elapsed_time = time.time() - self.start_time
        fps = self.frame_count / elapsed_time if elapsed_time > 0 else 0
        cv2.putText(annotated_frame, f"FPS: {fps:.1f}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # 绘制行人计数
        cv2.putText(annotated_frame, f"Pedestrians: {len(detections)}", (10, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # 绘制准备好预测的行人数量
        ready_count = len(self.ready_pedestrians)
        cv2.putText(annotated_frame, f"Ready: {ready_count}", (10, 110), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        
        return annotated_frame
    
    def get_performance_stats(self):
        """获取性能统计信息"""
        elapsed_time = time.time() - self.start_time
        fps = self.frame_count / elapsed_time if elapsed_time > 0 else 0
        return {
            "fps": fps,
            "frame_count": self.frame_count,
            "elapsed_time": elapsed_time,
            "pedestrian_count": len(self.trajectories),
            "ready_pedestrians": len(self.ready_pedestrians)
        }
    
    def reset(self):
        """重置检测器状态"""
        self.trajectories.clear()
        self.ready_pedestrians.clear()
        self.pedestrian_id_map.clear()
        self.next_ped_id = 1
        self.frame_count = 0
        self.start_time = time.time()
        
        # 创建新的数据文件
        self.trajectory_file = os.path.join(self.data_dir, f"detections_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
        with open(self.trajectory_file, 'w') as f:
            f.write("frame_id,timestamp,pedestrian_id,x,y,confidence\n")