#!/bin/bash
module load Anaconda3/2024.02-1
eval "$(conda shell.bash hook)"
conda activate vllm
input_path_object="/data/projects/punim1996/Data/ICLR2025_ambiguous/multi-scene/multi-scene_categories_open.json"
input_path_bbox="/data/projects/punim1996/Data/ICLR2025_ambiguous/multi-scene/multi-scene_categories_bbox.json"
input_path_highlighted="/data/projects/punim1996/Data/ICLR2025_ambiguous/multi-scene/multi-scene_categories_highlighted.json"

result_path_object="/data/projects/punim1996/Data/ICLR2025_ambiguous/multi-scene/test/outputs/gpt_open.jsonl"
if [ -f "$result_path_object" ]; then
    echo "文件存在，正在删除..."
    rm "$result_path_object"
    echo "文件已删除: $result_path_object"
else
    echo "文件不存在: $result_path_object"
fi

result_path_bbox="/data/projects/punim1996/Data/ICLR2025_ambiguous/multi-scene/test/outputs/gpt_bbox.jsonl"
if [ -f "$result_path_bbox" ]; then
    echo "文件存在，正在删除..."
    rm "$result_path_bbox"
    echo "文件已删除: $result_path_bbox"
else
    echo "文件不存在: $result_path_bbox"
fi

result_path_highlighted="/data/projects/punim1996/Data/ICLR2025_ambiguous/multi-scene/test/outputs/gpt_highlighted.jsonl"
if [ -f "$result_path_highlighted" ]; then
    echo "文件存在，正在删除..."
    rm "$result_path_highlighted"
    echo "文件已删除: $result_path_highlighted"
else
    echo "文件不存在: $result_path_highlighted"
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

#python generate_gpt.py --input_object $input_path_object --input_bbox $input_path_bbox --output_object $result_path_object --output_bbox $result_path_bbox
python generate_gpt.py --input_object $input_path_object --output_object $result_path_object --input_bbox $input_path_bbox --output_bbox $result_path_bbox --input_highlighted $input_path_highlighted --output_highlighted $result_path_highlighted

./start_vllm.sh

sleep 180

python get_accuracy_noncamo.py --file_path_object $result_path_object --file_path_bbox $result_path_bbox --file_path_highlighted $result_path_highlighted