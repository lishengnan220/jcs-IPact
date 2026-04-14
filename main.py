#!/usr/bin/env python3
"""
IP互动项目 - 动作识别演示
支持识别：挥手、欢呼、比心
支持多个人同时识别（最多3人）
支持：本地GUI显示 或 HTTP视频流
"""
import cv2
import mediapipe as mp
import numpy as np
import threading
import time
import os
import warnings
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn
from gesture_recognizer import GestureRecognizer, GestureType

# 抑制TensorFlow警告
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=DeprecationWarning)


class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    """支持多线程的HTTP服务器"""
    allow_reuse_address = True
    daemon_threads = True


class MJPEGStreamHandler(BaseHTTPRequestHandler):
    """MJPEG视频流处理器"""

    def __init__(self, request, client_address, server, demo_instance):
        self.demo = demo_instance
        super().__init__(request, client_address, server)

    def do_GET(self):
        if self.path == '/':
            self.send_response(200)
            self.send_header('Content-type', 'text/html')
            self.end_headers()
            html = '''<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>动作识别演示</title>
    <style>
        body { margin: 0; padding: 20px; background: #1a1a1a; color: #fff; font-family: Arial, sans-serif; }
        h1 { text-align: center; color: #00ff88; }
        .container { text-align: center; }
        img { max-width: 100%; height: auto; border: 3px solid #00ff88; border-radius: 10px; }
        .info { margin-top: 20px; padding: 15px; background: #333; border-radius: 8px; }
        .action { display: inline-block; margin: 10px 20px; padding: 10px 20px; border-radius: 5px; }
        .wave { background: #00aa00; }
        .cheer { background: #aa0000; }
        .heart { background: #aa00aa; }
    </style>
</head>
<body>
    <h1>🎭 IP互动 - 动作识别演示</h1>
    <div class="container">
        <img src="/video" />
        <div class="info">
            <h3>可识别动作：</h3>
            <span class="action wave">✋ 挥手 (Wave)</span>
            <span class="action cheer">🙌 欢呼 (Cheer)</span>
            <span class="action heart">❤️ 比心 (Heart)</span>
        </div>
        <p>刷新页面可重新连接视频流</p>
    </div>
</body>
</html>'''
            self.wfile.write(html.encode())

        elif self.path == '/video':
            self.send_response(200)
            self.send_header('Content-type', 'multipart/x-mixed-replace; boundary=frame')
            self.end_headers()

            while True:
                try:
                    frame = self.demo.get_latest_frame()
                    if frame is not None:
                        _, jpeg = cv2.imencode('.jpg', frame)
                        self.wfile.write(b'--frame\r\n')
                        self.wfile.write(b'Content-Type: image/jpeg\r\n')
                        self.wfile.write(f'Content-Length: {len(jpeg)}\r\n\r\n'.encode())
                        self.wfile.write(jpeg.tobytes())
                        self.wfile.write(b'\r\n')
                    time.sleep(0.033)  # ~30 FPS
                except (BrokenPipeError, ConnectionResetError):
                    break
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        """禁用日志输出"""
        pass


class ActionRecognitionDemo:
    def __init__(self):
        # MediaPipe 姿态检测
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        # 配置姿态检测器
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # 多人检测
        self.pose_detector = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # 手势识别器
        self.gesture_recognizer = GestureRecognizer()

        # 颜色配置
        self.colors = {
            'person_0': (0, 255, 0),      # 绿色
            'person_1': (255, 0, 255),    # 紫色
            'person_2': (0, 255, 255),    # 黄色
        }

        self.gesture_colors = {
            GestureType.NONE: (128, 128, 128),
            GestureType.WAVE: (0, 255, 0),      # 绿色
            GestureType.CHEER: (0, 0, 255),     # 红色
            GestureType.HEART: (255, 0, 255),   # 粉色
        }

        # 动作计数
        self.gesture_counts = {
            'person_0': {GestureType.NONE: 0, GestureType.WAVE: 0, GestureType.CHEER: 0, GestureType.HEART: 0},
            'person_1': {GestureType.NONE: 0, GestureType.WAVE: 0, GestureType.CHEER: 0, GestureType.HEART: 0},
            'person_2': {GestureType.NONE: 0, GestureType.WAVE: 0, GestureType.CHEER: 0, GestureType.HEART: 0},
        }

        # 上一帧的动作（用于计数）
        self.last_gestures = {}

        # 最新帧（用于HTTP流）
        self.latest_frame = None
        self.frame_lock = threading.Lock()

    def get_latest_frame(self):
        """获取最新帧（线程安全）"""
        with self.frame_lock:
            return self.latest_frame.copy() if self.latest_frame is not None else None

    def set_latest_frame(self, frame):
        """设置最新帧（线程安全）"""
        with self.frame_lock:
            self.latest_frame = frame.copy()

    def process_frame(self, frame):
        """处理单帧图像"""
        # 水平翻转以实现镜像效果
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, _ = frame.shape

        # 使用简单的分割方法来检测多个人
        # MediaPipe Pose本身不支持多人，我们需要简单的后处理
        results = self.pose_detector.process(rgb_frame)

        # 在图像上绘制UI
        self._draw_ui(frame, h, w)

        if results.pose_landmarks:
            # 绘制骨架
            self.mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                self.mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=self.mp_drawing_styles.get_default_pose_landmarks_style()
            )

            # 识别动作 (简化为单人检测，多人需要更复杂的逻辑)
            person_id = 'person_0'
            gesture = self.gesture_recognizer.recognize(
                person_id,
                results.pose_landmarks.landmark
            )

            # 更新计数
            if gesture != GestureType.NONE:
                if person_id not in self.last_gestures or self.last_gestures[person_id] != gesture:
                    self.gesture_counts[person_id][gesture] += 1
                    self.last_gestures[person_id] = gesture

            # 绘制动作标签
            self._draw_gesture_label(frame, gesture, 50, 50, person_id)

        # 绘制多人占位提示
        self._draw_multi_person_tips(frame, h, w)

        return frame

    def _draw_ui(self, frame, h, w):
        """绘制用户界面"""
        # 半透明背景
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (380, 200), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # 标题 - 使用英文避免字体问题
        cv2.putText(frame, "Action Recognition", (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        # 动作说明
        y_offset = 80
        cv2.putText(frame, "Gestures:", (20, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        actions = [
            ("Wave", (0, 255, 0)),
            ("Cheer", (0, 0, 255)),
            ("Heart", (255, 0, 255)),
        ]

        for action, color in actions:
            y_offset += 30
            cv2.circle(frame, (35, y_offset - 5), 8, color, -1)
            cv2.putText(frame, action, (50, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)

    def _draw_gesture_label(self, frame, gesture, x, y, person_id):
        """绘制动作标签"""
        color = self.gesture_colors[gesture]

        # 大标签背景
        label = gesture.value
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 2, 3)

        # 绘制圆角背景
        cv2.rectangle(frame, (x - 10, y - text_h - 10),
                      (x + text_w + 10, y + 20), color, -1)

        # 绘制文字
        cv2.putText(frame, label, (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)

        # 绘制计数
        count = self.gesture_counts[person_id][gesture]
        if gesture != GestureType.NONE:
            count_text = f"计数: {count}"
            cv2.putText(frame, count_text, (x, y + 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    def _draw_multi_person_tips(self, frame, h, w):
        """绘制多人提示"""
        # 在右侧绘制多人检测区域提示
        x = w - 280
        overlay = frame.copy()
        cv2.rectangle(overlay, (x, 10), (w - 10, 120), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        cv2.putText(frame, "Multi-Person", (x + 10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, "Current: Single", (x + 10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(frame, "Max: 3 people", (x + 10, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    def run(self, source=0, use_http=False, http_port=8080, use_gui=True):
        """
        运行演示
        source: 0为摄像头，或视频文件路径
        use_http: 是否启用HTTP视频流
        http_port: HTTP服务器端口
        use_gui: 是否使用本地GUI显示
        """
        cap = cv2.VideoCapture(source)

        if not cap.isOpened():
            print(f"错误: 无法打开视频源 {source}")
            return

        # 设置分辨率
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        # 启动HTTP服务器
        http_server = None
        if use_http:
            def start_http_server():
                handler = lambda *args: MJPEGStreamHandler(*args, demo_instance=self)
                server = ThreadedHTTPServer(('0.0.0.0', http_port), handler)
                server.serve_forever()

            http_thread = threading.Thread(target=start_http_server, daemon=True)
            http_thread.start()
            print(f"✓ HTTP视频流已启动: http://localhost:{http_port}")
            print(f"  请用浏览器访问以上地址查看实时画面")

        print("=" * 50)
        print("动作识别演示已启动")
        if use_gui:
            print("本地GUI窗口: 按 'Q' 退出")
        elif use_http:
            print("按 Ctrl+C 退出")
        print("=" * 50)

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("无法读取视频帧")
                    break

                # 处理帧
                processed_frame = self.process_frame(frame)

                # 保存最新帧（用于HTTP流）
                self.set_latest_frame(processed_frame)

                # 本地显示
                if use_gui:
                    cv2.imshow("IP互动 - 动作识别", processed_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                else:
                    time.sleep(0.001)

        except KeyboardInterrupt:
            print("\n用户中断")

        cap.release()
        if use_gui:
            cv2.destroyAllWindows()
        print("演示已结束")


class MultiPersonActionRecognition(ActionRecognitionDemo):
    """
    多人动作识别版本
    使用YOLO或背景减除法来检测多个人
    """

    def __init__(self):
        super().__init__()
        # 尝试加载YOLOv8进行人物检测
        self.person_detector = None
        try:
            from ultralytics import YOLO
            self.person_detector = YOLO('yolov8n.pt')
            print("YOLOv8 加载成功，启用多人检测")
        except ImportError:
            print("未安装YOLOv8，使用单人人检测模式")
        except Exception as e:
            print(f"YOLOv8加载失败: {e}，使用单人检测模式")

    def detect_persons(self, frame):
        """检测多个人"""
        if self.person_detector is None:
            return None

        results = self.person_detector(frame, classes=[0])  # class 0 is person
        boxes = []
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                if conf > 0.5:
                    boxes.append((x1, y1, x2, y2, conf))
        return boxes

    def process_frame(self, frame):
        """处理单帧 - 多人版本"""
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # 绘制UI
        self._draw_ui(frame, h, w)

        if self.person_detector:
            # 检测多个人
            persons = self.detect_persons(frame)

            if persons:
                for idx, (x1, y1, x2, y2, conf) in enumerate(persons[:3]):  # 最多3人
                    person_id = f'person_{idx}'
                    color = self.colors.get(person_id, (0, 255, 0))

                    # 提取人物区域
                    person_roi = frame[y1:y2, x1:x2]
                    if person_roi.size == 0:
                        continue

                    # 在该区域内进行姿态检测
                    rgb_roi = cv2.cvtColor(person_roi, cv2.COLOR_BGR2RGB)
                    results = self.pose_detector.process(rgb_roi)

                    if results.pose_landmarks:
                        # 转换坐标回原图像
                        self._draw_pose_on_frame(
                            frame, results.pose_landmarks,
                            x1, y1, x2 - x1, y2 - y1, color
                        )

                        # 识别动作
                        gesture = self.gesture_recognizer.recognize(
                            person_id,
                            results.pose_landmarks.landmark
                        )

                        # 更新计数
                        if gesture != GestureType.NONE:
                            if person_id not in self.last_gestures or \
                               self.last_gestures[person_id] != gesture:
                                self.gesture_counts[person_id][gesture] += 1
                                self.last_gestures[person_id] = gesture

                        # 绘制标签
                        self._draw_gesture_label(frame, gesture, x1, y1 - 10, person_id)

                    # 绘制人物框
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        else:
            # 回退到单人检测
            return super().process_frame(frame)

        return frame

    def _draw_pose_on_frame(self, frame, landmarks, offset_x, offset_y, width, height, color):
        """将姿态绘制到原图像上"""
        # 绘制关键点
        for landmark in landmarks.landmark:
            x = int(landmark.x * width) + offset_x
            y = int(landmark.y * height) + offset_y
            cv2.circle(frame, (x, y), 3, color, -1)

        # 绘制连接线
        connections = self.mp_pose.POSE_CONNECTIONS
        for connection in connections:
            start_idx = connection[0]
            end_idx = connection[1]

            start_point = landmarks.landmark[start_idx]
            end_point = landmarks.landmark[end_idx]

            x1 = int(start_point.x * width) + offset_x
            y1 = int(start_point.y * height) + offset_y
            x2 = int(end_point.x * width) + offset_x
            y2 = int(end_point.y * height) + offset_y

            cv2.line(frame, (x1, y1), (x2, y2), color, 2)


def main():
    """主函数"""
    import sys
    import argparse

    parser = argparse.ArgumentParser(description='动作识别演示')
    parser.add_argument('--source', default=0, help='视频源: 0=摄像头, 或视频文件路径')
    parser.add_argument('--multi', action='store_true', help='启用多人检测模式 (需要 ultralytics)')
    parser.add_argument('--http', action='store_true', help='启用HTTP视频流')
    parser.add_argument('--port', type=int, default=8080, help='HTTP服务器端口 (默认: 8080)')
    parser.add_argument('--no-gui', action='store_true', help='禁用本地GUI显示')
    parser.add_argument('--gui-only', action='store_true', help='仅使用本地GUI显示 (不启用HTTP)')

    args = parser.parse_args()

    # 确定视频源
    try:
        source = int(args.source)
    except ValueError:
        source = args.source

    # 确定显示模式
    use_http = args.http
    use_gui = not args.no_gui

    if args.gui_only:
        use_gui = True
        use_http = False

    if not use_http and not use_gui:
        print("错误: --no-gui 和 --gui-only 不能同时使用")
        return

    # 创建演示实例
    if args.multi:
        print("启动多人动作识别模式...")
        demo = MultiPersonActionRecognition()
    else:
        print("启动单人动作识别模式...")
        if not args.multi:
            print("提示: 使用 --multi 参数启用多人检测 (需要安装 ultralytics)")
        demo = ActionRecognitionDemo()

    # 运行演示
    demo.run(source=source, use_http=use_http, http_port=args.port, use_gui=use_gui)


if __name__ == "__main__":
    main()
