import supervision as sv
import numpy as np
from rfdetr import RFDETRLarge
import cv2
import time
from mss import mss  # 用于屏幕捕获

# 选择输入源类型：'camera' 或 'screen'
INPUT_SOURCE = 'screen'  # 更改为 'screen' 使用屏幕捕获

# 轨迹数据输出文件
OUTPUT_TXT = "trajectory_data_1.txt"

# 初始化模型（可根据性能需求调整分辨率）
model = RFDETRLarge(resolution=280)  # 降低分辨率以提高速度

# 根据输入源类型设置视频源
if INPUT_SOURCE == 'camera':
    # 使用摄像头
    cap = cv2.VideoCapture(0)  # 0表示默认摄像头
    if not cap.isOpened():
        raise RuntimeError("无法打开摄像头")
    
    # 获取摄像头属性
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30  # 默认帧率
    
    video_info = sv.VideoInfo(
        width=width,
        height=height,
        fps=fps,
        total_frames=None  # 实时流没有总帧数
    )
    
elif INPUT_SOURCE == 'screen':
    # 使用屏幕捕获
    sct = mss()
    
    # 设置捕获区域（全屏或部分屏幕）
    monitor = {"top": 0, "left": 0, "width": 1920, "height": 1080}  # 根据实际屏幕调整
    
    video_info = sv.VideoInfo(
        width=monitor["width"],
        height=monitor["height"],
        fps=30,  # 自定义帧率
        total_frames=None
    )
else:
    raise ValueError("无效的输入源类型。请选择 'camera' 或 'screen'")

# 计算可视化参数
thickness = sv.calculate_optimal_line_thickness(resolution_wh=video_info.resolution_wh)
text_scale = sv.calculate_optimal_text_scale(resolution_wh=video_info.resolution_wh)
color = sv.ColorPalette.from_hex(["#ffff00", "#ff9b00", "#ff6666", "#ff47a3", "#ff47ff", "#47ff47",
                                  "#99ff00", "#0a85ff", "#47ffff", "#0aff85", "#a347ff", "#8585ff"])

# 创建注释器
box_annotator = sv.BoxAnnotator(color=color, color_lookup=sv.ColorLookup.TRACK, thickness=thickness)
label_annotator = sv.LabelAnnotator(color=color, color_lookup=sv.ColorLookup.TRACK,
                                    text_scale=text_scale, text_position=sv.Position.BOTTOM_CENTER,
                                    text_color=sv.Color.BLACK)
trace_annotator = sv.TraceAnnotator(color=color, color_lookup=sv.ColorLookup.TRACK,
                                    thickness=thickness, trace_length=video_info.fps * 2,
                                    position=sv.Position.BOTTOM_CENTER)

# 初始化跟踪器
tracker = sv.ByteTrack(frame_rate=video_info.fps, minimum_consecutive_frames=3)

# 创建空列表存储轨迹数据
trajectory_data = []
frame_index = 0
start_time = time.time()

print(f"开始实时监测，输入源: {INPUT_SOURCE}")
print("按 'q' 键退出程序...")

try:
    while True:
        # 获取帧
        if INPUT_SOURCE == 'camera':
            ret, frame = cap.read()
            if not ret:
                print("无法从摄像头读取帧")
                break
        else:  # screen
            screenshot = sct.grab(monitor)
            frame = np.array(screenshot)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        
        # 执行检测
        detections = model.predict(frame, confidence=0.2)
        detections = tracker.update_with_detections(detections=detections)
        
        # 筛选出行人检测结果（类别ID为1.0）
        person_indices = detections.class_id == 1.0 if detections.class_id is not None else np.array([], dtype=bool)
        person_detections = detections[person_indices]
        
        # 获取检测框底部中心点（像素坐标）
        pixel_points = person_detections.get_anchors_coordinates(anchor=sv.Position.BOTTOM_CENTER)
        
        # 每10帧保存一次数据
        if frame_index % 10 == 0 and len(person_detections) > 0:
            # 遍历每个行人检测结果（跟踪器ID、像素坐标）
            for idx, (tracker_id, (x_pixel, y_pixel)) in enumerate(zip(
                    person_detections.tracker_id, pixel_points)):
                # 将数据添加到列表（格式：帧号, 行人ID, x坐标, y坐标）
                trajectory_data.append([frame_index, tracker_id, x_pixel, y_pixel])

        # 生成标签文本
        labels = [
            f"{tracker_id}"
            for tracker_id in person_detections.tracker_id
        ]

        # 可视化处理
        annotated_frame = frame.copy()
        annotated_frame = trace_annotator.annotate(scene=annotated_frame, detections=person_detections)
        annotated_frame = box_annotator.annotate(scene=annotated_frame, detections=person_detections)
        annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=person_detections, labels=labels)

        # 计算并显示FPS
        elapsed_time = time.time() - start_time
        fps = frame_index / elapsed_time if elapsed_time > 0 else 0
        cv2.putText(annotated_frame, f"FPS: {fps:.1f}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # 显示处理结果
        display_frame = cv2.resize(annotated_frame, (1280, 720))
        cv2.imshow('Real-time Tracking', display_frame)
        
        # 按'q'键退出
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        
        frame_index += 1

except KeyboardInterrupt:
    print("程序被用户中断")

finally:
    # 清理资源
    if INPUT_SOURCE == 'camera':
        cap.release()
    cv2.destroyAllWindows()
    
    # 保存轨迹数据
    if trajectory_data:
        with open(OUTPUT_TXT, 'w') as f:
            for data in trajectory_data:
                f.write(f"{data[0]}\t{data[1]}\t{data[2]:.2f}\t{data[3]:.2f}\n")
        print(f"\n处理完成！行人轨迹数据已保存到 {OUTPUT_TXT}")
        
        # 打印前10个点的坐标（用于验证）
        print("\n行人像素坐标验证（前10个点）：")
        for i in range(min(10, len(trajectory_data))):
            data = trajectory_data[i]
            print(f"{data[0]}\t{data[1]}\t{data[2]:.2f}\t{data[3]:.2f}")
    else:
        print("\n未检测到行人轨迹数据")
    
    # 计算并显示平均FPS
    elapsed_time = time.time() - start_time
    if elapsed_time > 0:
        avg_fps = frame_index / elapsed_time
        print(f"\n平均帧率: {avg_fps:.1f} FPS")