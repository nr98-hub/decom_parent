#!/bin/bash
cd "$(dirname "$0")"

# ライブラリのインストール（opencvは含めていない。python3.8で動かす。）
# WHL_FILE=$(ls *.whl 2>/dev/null | head -n 1)
# python3.8 -m pip install --force-reinstall "$WHL_FILE"

# cd rescue_robot_23_2026/rescue_robot_sample
python3.8 -m client_jetson