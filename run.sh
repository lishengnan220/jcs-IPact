#!/bin/bash

# IP互动项目 - 动作识别启动脚本

echo "=========================================="
echo "  IP互动 - 动作识别演示"
echo "=========================================="
echo ""

# 检查虚拟环境
if [ ! -d "venv" ]; then
    echo "正在创建虚拟环境..."
    python3 -m venv venv
fi

# 激活虚拟环境
echo "激活虚拟环境..."
source venv/bin/activate

# 安装依赖
echo "检查依赖..."
pip install -q -r requirements.txt

echo ""
echo "启动动作识别演示..."
echo "按 'Q' 键退出"
echo ""

# 运行演示
python3 main.py

# 可选：多人模式
# python3 main.py --multi
