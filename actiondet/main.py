
"""
使用USB摄像头实时识别动作：挥手、欢呼、比心
显示摄像头画面并在画面上叠加识别结果
"""
import time
import os
import traceback

import cv2
import mediapipe as mp

from gesture_recognizer import GestureRecognizer, GestureType


def main(camera_id=0):
	cap = cv2.VideoCapture(camera_id)
	if not cap.isOpened():
		print(f"无法打开摄像头 id={camera_id}")
		return

	mp_pose = mp.solutions.pose
	mp_drawing = mp.solutions.drawing_utils

	pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
	recognizer = GestureRecognizer(history_size=30)

	prev_time = 0

	# 检测是否有可用显示（DISPLAY 环境变量）
	headless = os.environ.get('DISPLAY', '') == ''

	window_name = 'ActionDet - Press q to quit'
	if not headless:
		cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
	else:
		# headless 模式下保存输出到文件
		fourcc = cv2.VideoWriter_fourcc(*'mp4v')
		width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
		height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
		out_path = 'output.mp4'
		writer = cv2.VideoWriter(out_path, fourcc, 20.0, (width, height))
		print('无显示环境，启用 headless 模式，结果将保存到', out_path)

	try:
		while True:
			ret, frame = cap.read()
			if not ret:
				print('无法读取摄像头帧')
				break

			# 翻转以获得镜像效果（可按需取消）
			frame = cv2.flip(frame, 1)

			img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
			results = pose.process(img_rgb)

			# 使用枚举 name 避免中文在 OpenCV 上显示为问号
			gesture_text = GestureType.NONE.name
			# 持续显示最近一次非 NONE 的手势若干秒
			if 'last_gesture' not in locals():
				last_gesture = GestureType.NONE.name
				last_gesture_time = 0


			if results.pose_landmarks:
				landmarks = results.pose_landmarks.landmark
				gesture = recognizer.recognize(0, landmarks)
				# 使用 name (英文) 以便 OpenCV putText 显示正确
				gesture_text = gesture.name
				if gesture != GestureType.NONE:
					last_gesture = gesture.name
					last_gesture_time = time.time()

				# 调试输出关键关键点坐标，方便定位阈值问题
				debug = os.environ.get('ACTIONDET_DEBUG', '') != ''
				if debug:
					lw = landmarks[15]
					rw = landmarks[16]
					ls = landmarks[11]
					rs = landmarks[12]
					print(f'left_wrist=({lw.x:.3f},{lw.y:.3f}) right_wrist=({rw.x:.3f},{rw.y:.3f}) left_shoulder=({ls.x:.3f},{ls.y:.3f}) right_shoulder=({rs.x:.3f},{rs.y:.3f})')

				# 绘制姿态关键点
				mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

			# FPS 计算
			curr_time = time.time()
			fps = 1.0 / (curr_time - prev_time) if prev_time else 0.0
			prev_time = curr_time

			# 在画面上叠加识别结果和说明文字
			# 显示最近一次识别到的手势（保留若干秒以便观察）
			display_text = last_gesture if (time.time() - last_gesture_time) < 2.5 else GestureType.NONE.name
			cv2.putText(frame, f'Result: {display_text}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
			cv2.putText(frame, f'FPS: {fps:.1f}', (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
			cv2.putText(frame, '按 q 退出', (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

			if not headless:
				cv2.imshow(window_name, frame)
				key = cv2.waitKey(1) & 0xFF
				if key == ord('q') or key == 27:
					break
			else:
				# headless 模式下写入视频并在控制台打印结果
				writer.write(frame)
				print(f'识别结果: {gesture_text} | FPS: {fps:.1f}')

	except Exception:
		traceback.print_exc()
	finally:
		cap.release()
		if not headless:
			cv2.destroyAllWindows()
		else:
			writer.release()


if __name__ == '__main__':
	main()

