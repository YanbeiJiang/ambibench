#!/bin/bash
module load Anaconda3/2024.02-1
eval "$(conda shell.bash hook)"
conda activate vllm

input_path_object="/data/projects/punim1996/Data/ICLR2025_ambiguous/motion/motion_categories_open.json"
input_path_bbox="/data/projects/punim1996/Data/ICLR2025_ambiguous/motion/motion_categories_static.json"
input_path_video="/data/projects/punim1996/Data/ICLR2025_ambiguous/motion/motion_categories_video.json"


result_path_object="/data/projects/punim1996/Data/ICLR2025_ambiguous/motion/test/outputs/gemini_open.jsonl"
if [ -f "$result_path_object" ]; then
    echo "文件存在，正在删除..."
    rm "$result_path_object"
    echo "文件已删除: $result_path_object"
else
    echo "文件不存在: $result_path_object"
fi

result_path_bbox="/data/projects/punim1996/Data/ICLR2025_ambiguous/motion/test/outputs/gemini_static.jsonl"
if [ -f "$result_path_bbox" ]; then
    echo "文件存在，正在删除..."
    rm "$result_path_bbox"
    echo "文件已删除: $result_path_bbox"
else
    echo "文件不存在: $result_path_bbox"
fi

result_path_video="/data/projects/punim1996/Data/ICLR2025_ambiguous/motion/test/outputs/gemini_video.jsonl"
if [ -f "$result_path_video" ]; then
    echo "文件存在，正在删除..."
    rm "$result_path_video"
    echo "文件已删除: $result_path_video"
else
    echo "文件不存在: $result_path_video"
fi

PIDS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
for pid in $PIDS; do
    echo "Killing process $pid"
    kill -9 $pid
done

PORTS=(30000 30001 30002 30003 40000 40001 40002 40003)

for port in "${PORTS[@]}"; do
    # 查找端口对应的 PID
    pid=$(lsof -ti:$port)
    if [ -n "$pid" ]; then
        echo "Killing process $pid on port $port"
        kill -9 $pid
    else
        echo "No process found on port $port"
    fi
done


python generate_gemini.py --input_object $input_path_object --output_object $result_path_object --input_bbox $input_path_bbox --output_bbox $result_path_bbox --input_video $input_path_video --output_video $result_path_video

./start_vllm.sh

sleep 180

python get_accuracy_noncamo.py --file_path_object $result_path_object --file_path_bbox $result_path_bbox --file_path_video $result_path_video