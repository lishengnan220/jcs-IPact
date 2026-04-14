"""
手势/动作识别模块（copy 到 actiondet 目录以便独立运行）
支持识别：挥手、欢呼、比心
"""
import numpy as np
from collections import deque
from enum import Enum


class GestureType(Enum):
    NONE = "无"
    WAVE = "挥手"
    CHEER = "欢呼"
    HEART = "比心"


class GestureRecognizer:
    """手势识别器 - 基于MediaPipe关键点"""

    def __init__(self, history_size=30):
        self.history_size = history_size
        # 为每个人保存姿态历史
        self.pose_histories = {}

    def _get_history(self, person_id):
        """获取指定人员的历史记录"""
        if person_id not in self.pose_histories:
            self.pose_histories[person_id] = {
                'wrist_left': deque(maxlen=self.history_size),
                'wrist_right': deque(maxlen=self.history_size),
                'elbow_left': deque(maxlen=self.history_size),
                'elbow_right': deque(maxlen=self.history_size),
                'shoulder_left': deque(maxlen=self.history_size),
                'shoulder_right': deque(maxlen=self.history_size),
                'index_left': deque(maxlen=self.history_size),
                'index_right': deque(maxlen=self.history_size),
            }
        return self.pose_histories[person_id]

    def update(self, person_id, landmarks):
        """更新姿态关键点历史"""
        history = self._get_history(person_id)

        # 提取关键点 (MediaPipe Pose 33个关键点)
        # 15: 左手腕, 16: 右手腕
        # 13: 左肘, 14: 右肘
        # 11: 左肩, 12: 右肩
        # 19: 左手食指, 20: 右手食指

        history['wrist_left'].append(np.array([landmarks[15].x, landmarks[15].y]))
        history['wrist_right'].append(np.array([landmarks[16].x, landmarks[16].y]))
        history['elbow_left'].append(np.array([landmarks[13].x, landmarks[13].y]))
        history['elbow_right'].append(np.array([landmarks[14].x, landmarks[14].y]))
        history['shoulder_left'].append(np.array([landmarks[11].x, landmarks[11].y]))
        history['shoulder_right'].append(np.array([landmarks[12].x, landmarks[12].y]))
        history['index_left'].append(np.array([landmarks[19].x, landmarks[19].y]))
        history['index_right'].append(np.array([landmarks[20].x, landmarks[20].y]))

    def recognize(self, person_id, landmarks):
        """识别动作"""
        self.update(person_id, landmarks)
        history = self._get_history(person_id)

        # 检查比心 (优先级最高，因为是静态姿势)
        if self._check_heart(landmarks):
            return GestureType.HEART

        # 检查欢呼
        if self._check_cheer(landmarks):
            return GestureType.CHEER

        # 检查挥手
        if self._check_wave(history):
            return GestureType.WAVE

        return GestureType.NONE

    def _check_heart(self, landmarks):
        """
        检测比心动作
        特征：双手在胸前形成心形，食指和拇指接触，手腕靠近
        """
        # 获取关键点 (直接使用坐标值，不转换为numpy数组)
        left_wrist_x, left_wrist_y = landmarks[15].x, landmarks[15].y
        right_wrist_x, right_wrist_y = landmarks[16].x, landmarks[16].y
        left_index_x, left_index_y = landmarks[19].x, landmarks[19].y
        right_index_x, right_index_y = landmarks[20].x, landmarks[20].y
        left_shoulder_x, left_shoulder_y = landmarks[11].x, landmarks[11].y
        right_shoulder_x, right_shoulder_y = landmarks[12].x, landmarks[12].y

        # 计算手腕距离
        wrist_distance = np.sqrt((left_wrist_x - right_wrist_x)**2 + (left_wrist_y - right_wrist_y)**2)

        # 计算手指尖距离 (食指指尖应该靠近)
        finger_distance = np.sqrt((left_index_x - right_index_x)**2 + (left_index_y - right_index_y)**2)

        # 检查手是否在胸前 (y坐标应该低于肩膀，x坐标在肩膀之间)
        chest_center_x = (left_shoulder_x + right_shoulder_x) / 2

        # 手腕在胸前区域
        wrists_at_chest = (
            left_wrist_y > left_shoulder_y and
            right_wrist_y > right_shoulder_y and
            abs(left_wrist_x - chest_center_x) < 0.3 and
            abs(right_wrist_x - chest_center_x) < 0.3
        )

        # 手腕靠近且手指靠近形成心形
        return wrist_distance < 0.15 and finger_distance < 0.1 and wrists_at_chest

    def _check_cheer(self, landmarks):
        """
        检测欢呼动作
        特征：双手举起，手腕高于肩膀
        """
        # 直接使用坐标值
        left_wrist_y = landmarks[15].y
        right_wrist_y = landmarks[16].y
        left_shoulder_y = landmarks[11].y
        right_shoulder_y = landmarks[12].y
        left_elbow_y = landmarks[13].y
        right_elbow_y = landmarks[14].y

        # 双手举起：手腕y坐标小于肩膀y坐标 (y轴向下为正)
        hands_up = (
            left_wrist_y < left_shoulder_y - 0.1 and
            right_wrist_y < right_shoulder_y - 0.1
        )

        # 手臂向上伸展：肘部也高于肩膀
        arms_extended = (
            left_elbow_y < left_shoulder_y + 0.05 and
            right_elbow_y < right_shoulder_y + 0.05
        )

        return hands_up and arms_extended

    def _check_wave(self, history):
        """
        检测挥手动作
        特征：一只手左右摆动
        """
        if len(history['wrist_right']) < 10:
            return False

        # 获取最近的手腕位置历史
        right_wrists = list(history['wrist_right'])[-15:]
        left_wrists = list(history['wrist_left'])[-15:]

        # 检查右手挥手
        if self._is_waving(right_wrists):
            return True

        # 检查左手挥手
        if self._is_waving(left_wrists):
            return True

        return False

    def _is_waving(self, wrist_positions):
        """判断是否在给定位置序列中存在挥手动作"""
        if len(wrist_positions) < 10:
            return False

        # 计算x方向的移动 (左右摆动)
        x_positions = [pos[0] for pos in wrist_positions]
        y_positions = [pos[1] for pos in wrist_positions]

        # 检查左右摆动
        x_range = max(x_positions) - min(x_positions)
        y_range = max(y_positions) - min(y_positions)

        # 挥手特征：x方向有较大移动，y方向移动较小
        # 至少需要左右摆动2次以上
        if x_range > 0.08 and y_range < 0.15:
            # 计算方向变化次数
            direction_changes = 0
            last_direction = 0

            for i in range(1, len(x_positions)):
                diff = x_positions[i] - x_positions[i-1]
                if abs(diff) > 0.005:  # 忽略微小移动
                    current_direction = 1 if diff > 0 else -1
                    if last_direction != 0 and current_direction != last_direction:
                        direction_changes += 1
                    last_direction = current_direction

            return direction_changes >= 2

        return False

    def reset(self):
        """重置所有历史记录"""
        self.pose_histories.clear()

