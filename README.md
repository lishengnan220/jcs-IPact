# IP互动项目 - 动作识别

基于 MediaPipe 和 OpenCV 的动作识别系统，支持识别挥手、欢呼、比心三种动作。

## 功能特性

-  **实时动作识别**  : 支持摄像头实时识别
-  **三种动作**  :
  - 挥手 (Wave): 单手左右摆动
  - 欢呼 (Cheer): 双手举起
  - 比心 (Heart): 双手在胸前形成心形
-  **多人支持**  : 架构支持最多3人同时识别
-  **可视化演示**  : 直观的UI展示识别结果

## 项目结构

```
.
├── main.py                 # 主程序
├── gesture_recognizer.py   # 手势识别模块
├── demo_video.py          # 演示视频生成器
├── run.sh                 # 启动脚本
├── requirements.txt       # 依赖列表
└── README.md             # 说明文档
```

## 安装

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

或运行启动脚本（会自动创建虚拟环境）：

```bash
bash run.sh
```

### 2. 可选：安装YOLOv8以支持多人检测

```bash
pip install ultralytics
```

## 使用

### 基础用法（单人模式）

```bash
python main.py
```

### 多人模式

```bash
python main.py --multi
```

### 测试视频文件

```bash
python main.py --video demo.mp4
```

## 动作识别说明

| 动作 | 动作描述 | 识别条件 |
|------|----------|----------|
| 挥手 | 单手左右摆动 | 手腕水平移动 |
| 欢呼 | 双手举起 | 双手腕高于肩膀 |
| 比心 | 双手在胸前形成心形 | 手腕靠近，手指形成心形 |

## 按键控制

- `Q`: 退出程序

## 系统要求

- Python 3.8+
- 摄像头（或使用视频文件）
- NVIDIA Jetson 或其他支持OpenCV的设备

## 技术栈

- **MediaPipe**: 人体姿态检测
- **OpenCV**: 图像处理和可视化
- **NumPy**: 数值计算

## 后续扩展

- [ ] 完整的多人同时识别
- [ ] 更多动作类型
- [ ] 动作触发事件/音效
- [ ] IP角色互动动画
