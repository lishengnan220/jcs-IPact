#!/usr/bin/env python3
"""测试摄像头和显示功能"""
import cv2
import os

print(f"OpenCV版本: {cv2.__version__}")
print(f"DISPLAY环境变量: {os.environ.get('DISPLAY', '未设置')}")

# 检查GUI后端
check_gui = True
try:
    # 尝试创建一个小窗口来测试GUI功能
    cv2.namedWindow("test", cv2.WINDOW_NORMAL)
    cv2.destroyWindow("test")
    print("✓ GUI后端可用")
except Exception as e:
    print(f"✗ GUI后端不可用: {e}")
    check_gui = False

# 测试摄像头
def test_camera(device_id=0):
    print(f"\n测试摄像头 /dev/video{device_id}...")
    cap = cv2.VideoCapture(device_id)

    if not cap.isOpened():
        print(f"✗ 无法打开摄像头 {device_id}")
        return False

    # 设置分辨率
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    print(f"✓ 摄像头 {device_id} 已打开")
    print(f"  分辨率: {width}x{height}, FPS: {fps}")

    # 读取一帧
    ret, frame = cap.read()
    if ret:
        print(f"✓ 成功读取帧: {frame.shape}")
    else:
        print("✗ 无法读取帧")

    cap.release()
    return ret

# 测试两个摄像头
test_camera(0)
test_camera(1)

if check_gui:
    print("\n✓ 可以尝试运行带GUI的程序")
else:
    print("\n✗ 无法使用cv2.imshow，建议保存视频或添加HTTP流输出")
