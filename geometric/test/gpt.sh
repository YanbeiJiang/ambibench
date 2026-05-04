#!/bin/bash
module load Anaconda3/2024.02-1
eval "$(conda shell.bash hook)"
conda activate vllm
input_path_object="/data/projects/punim1996/Data/ICLR2025_ambiguous/geometric/geometric_categories_open_filtered.json"
#input_path_bbox="/data/projects/punim1996/Data/ICLR2025_ambiguous/geometric/geometric_categories_choice.json"

result_path_object="/data/projects/punim1996/Data/ICLR2025_ambiguous/geometric/test/outputs/gpt_open_filtered.jsonl"
if [ -f "$result_path_object" ]; then
    echo "文件存在，正在删除..."
    rm "$result_path_object"
    echo "文件已删除: $result_path_object"
else
    echo "文件不存在: $result_path_object"
fi

# result_path_bbox="/data/projects/punim1996/Data/ICLR2025_ambiguous/geometric/test/outputs/gpt_choice.jsonl"
# if [ -f "$result_path_bbox" ]; then
#     echo "文件存在，正在删除..."
#     rm "$result_path_bbox"
#     echo "文件已删除: $result_path_bbox"
# else
#     echo "文件不存在: $result_path_bbox"
# fi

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
python generate_gpt.py --input_object $input_path_object --output_object $result_path_object

./start_vllm.sh

sleep 180

python get_accuracy_noncamo.py --file_path_object $result_path_object