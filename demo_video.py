#!/usr/bin/env python3
"""
生成演示视频 - 用于测试动作识别
模拟挥手、欢呼、比心三种动作
"""
import cv2
import numpy as np


def create_demo_video(output_path="demo.mp4", duration=10, fps=30):
    """创建演示视频"""
    width, height = 640, 480
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    total_frames = duration * fps

    for frame_num in range(total_frames):
        # 创建黑色背景
        frame = np.zeros((height, width, 3), dtype=np.uint8)

        # 添加说明文字
        cv2.putText(frame, "演示视频", (width//2 - 80, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(frame, "请使用摄像头获得真实体验", (width//2 - 180, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)

        # 根据时间显示不同的动作提示
        phase = (frame_num // (fps * 3)) % 3  # 每3秒切换一个动作

        if phase == 0:
            action = "挥手 (WAVE)"
            color = (0, 255, 0)
            # 绘制挥手动画
            hand_x = width // 2 + int(100 * np.sin(frame_num * 0.2))
            hand_y = height // 2
            cv2.circle(frame, (hand_x, hand_y), 30, color, -1)
            cv2.putText(frame, "👋", (hand_x - 15, hand_y + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)

        elif phase == 1:
            action = "欢呼 (CHEER)"
            color = (0, 0, 255)
            # 绘制举起双手
            left_hand_y = height // 2 - 50 - int(30 * abs(np.sin(frame_num * 0.1)))
            right_hand_y = height // 2 - 50 - int(30 * abs(np.cos(frame_num * 0.1)))
            cv2.circle(frame, (width // 2 - 80, left_hand_y), 30, color, -1)
            cv2.circle(frame, (width // 2 + 80, right_hand_y), 30, color, -1)

        else:
            action = "比心 (HEART)"
            color = (255, 0, 255)
            # 绘制心形
            center = (width // 2, height // 2)
            cv2.putText(frame, "❤️", (center[0] - 40, center[1] + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, color, 3)

        cv2.putText(frame, f"当前动作: {action}", (width//2 - 120, height - 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        out.write(frame)

    out.release()
    print(f"演示视频已保存: {output_path}")


if __name__ == "__main__":
    create_demo_video()
