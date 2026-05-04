import json
import argparse
from pathlib import Path
import re
from openai import OpenAI
from tqdm import tqdm
from PIL import Image

qwen_client = OpenAI(
    api_key='EMPTY',
    base_url=f'http://0.0.0.0:30000/v1',
)
model = qwen_client.models.list().data[0].id
print(model)

def check_correct(predicted, ground_truth):
    prompt = f"""
        You are a linguistic expert. Determine whether the following two words meet **any** of the following relationships:

        1. They are **synonyms** (have the same or very similar meaning), e.g., "car" and "automobile".
        2. They have a **hypernym/hyponym** relationship (one is a broader or narrower category of the other), e.g., "fruit" and "apple".
        3. They are **exactly the same word**.

        If any of these relationships apply, return: True  
        If none of them apply, return: False

        Word 1: {predicted}
        Word 2: {ground_truth}  

        Answer with only one word: True or False.
    """
    messages = [{'role': 'user', 'content': [
            {'type': 'text', 'text': prompt},
        ]}]
    resp = qwen_client.chat.completions.create(model=model, messages=messages, max_tokens=512, temperature=0)

    response = resp.choices[0].message.content

    if response == "True" or response == "true":
        return True
    else:
        return False
    
def calculate_accuracy(jsonl_file_path):

    """
    Calculate accuracy by comparing 'response' (predictions) with 'labels' (ground truth)
    from a JSONL file.
    
    Args:
        jsonl_file_path (str): Path to the JSONL file
        
    Returns:
        float: Accuracy score (percentage)
    """
    correct = 0
    total = 0
    
    # target_list = []
    # with open("/data/projects/punim1996/Data/AVR-RL/Clevr-Math/Clevr_Math_test.json", "r") as f:
    #     data = json.load(f)
    # for each in data:
    #     if each["template_filename"] == "subtraction.json":
    #         target_list.append(each["images"][0])
    try:
        with open(jsonl_file_path, 'r') as file:
            for line in tqdm(file):
                try:
                    # Parse JSON line
                    data = json.loads(line.strip())
                    
                    # Get prediction and ground truth
                    prediction = data.get('response')
                    ground_truth = data.get('labels')
                                     
                    if check_correct(prediction.lower(), ground_truth.lower()):
                        
                        correct += 1
                    
                    total += 1
                    
                except json.JSONDecodeError:
                    print(f"Warning: Skipping invalid JSON line: {line}")
        
        # Calculate accuracy
        if total == 0:
            return 0.0
        
        accuracy = (correct / total) * 100
        return accuracy
    
    except FileNotFoundError:
        print(f"Error: File not found at {jsonl_file_path}")
        return 0.0

def get_iou(boxA, boxB):
    # boxA and boxB: dicts with keys: x_min, y_min, x_max, y_max
    xA = max(boxA['x_min'], boxB['x_min'])
    yA = max(boxA['y_min'], boxB['y_min'])
    xB = min(boxA['x_max'], boxB['x_max'])
    yB = min(boxA['y_max'], boxB['y_max'])

    inter_width = max(0, xB - xA)
    inter_height = max(0, yB - yA)
    inter_area = inter_width * inter_height

    areaA = (boxA['x_max'] - boxA['x_min']) * (boxA['y_max'] - boxA['y_min'])
    areaB = (boxB['x_max'] - boxB['x_min']) * (boxB['y_max'] - boxB['y_min'])

    iou = inter_area / float(areaA + areaB - inter_area + 1e-6)
    return iou

def parse_llm_output(llm_text, image_path, jsonl_file_path):
    """
    Extract bounding box coordinates from LLM text output.
    Expected format: 'Bounding Box: (x_min, y_min), (x_max, y_max)'
    """
    with Image.open(image_path) as img:
        width, height = img.size
    if "◁/think▷" in llm_text:
        llm_text = llm_text.split("◁/think▷")[1].strip()
    pattern = r"[^0-9\-]*([0-9\.\-]+)[^\d\-]+([0-9\.\-]+)[^\d\-]+([0-9\.\-]+)[^\d\-]+([0-9\.\-]+)"
    match = re.search(pattern, llm_text)
    if match:
        try:
            x_min, y_min, x_max, y_max = map(float, match.groups())
        except:
            return {
                "x_min": 0,
                "y_min": 0,
                "x_max": 0,
                "y_max": 0
            }
        #print(jsonl_file_path)
        if x_min < 1 and y_min < 1 and x_max < 1 and y_max < 1:
            return {
                "x_min": x_min*width,
                "y_min": y_min*height,
                "x_max": x_max*width,
                "y_max": y_max*height
            }
        else:
            return {
                "x_min": x_min,
                "y_min": y_min,
                "x_max": x_max,
                "y_max": y_max
            }
    else:
        return {
            "x_min": 0,
            "y_min": 0,
            "x_max": 0,
            "y_max": 0
        }

def calculate_iou(jsonl_file_path):

    """
    Calculate accuracy by comparing 'response' (predictions) with 'labels' (ground truth)
    from a JSONL file.
    
    Args:
        jsonl_file_path (str): Path to the JSONL file
        
    Returns:
        float: Accuracy score (percentage)
    """
    iou_scores = []
    
    # target_list = []
    # with open("/data/projects/punim1996/Data/AVR-RL/Clevr-Math/Clevr_Math_test.json", "r") as f:
    #     data = json.load(f)
    # for each in data:
    #     if each["template_filename"] == "subtraction.json":
    #         target_list.append(each["images"][0])
    try:
        with open(jsonl_file_path, 'r') as file:
            for line in tqdm(file):
                try:
                    # Parse JSON line
                    data = json.loads(line.strip())
                    
                    # Get prediction and ground truth
                    prediction = data.get('response')
                    ground_truth = data.get('labels')
                    image_path = data['images'][0]['path']             
                    predicted_box = parse_llm_output(prediction, image_path, jsonl_file_path)
                    
                    ground_truth.split(",")
                    gt_box = {'x_min': int(ground_truth.split(",")[0]), 'y_min': int(ground_truth.split(",")[1]), 'x_max': int(ground_truth.split(",")[2]), 'y_max': int(ground_truth.split(",")[3])}
                    # print("gt_box: ", gt_box)
                    # print("predicted_box: ", predicted_box)
                    iou_score = get_iou(gt_box, predicted_box)
                    iou_scores.append(iou_score)
                    
                except json.JSONDecodeError:
                    print(f"Warning: Skipping invalid JSON line: {line}")
        
        good_count = sum(i >= 0.5 for i in iou_scores)
        excellent_count = sum(i >= 0.75 for i in iou_scores)
        return good_count/len(iou_scores) * 100, excellent_count/len(iou_scores) * 100
    
    except FileNotFoundError:
        print(f"Error: File not found at {jsonl_file_path}")
        return 0.0

if __name__ == "__main__":
    # Example usage
    parser = argparse.ArgumentParser(description="Run MCTS to generate reasoning trajectories")
    parser.add_argument("--file_path_object", type=str, default="/data/projects/punim1996/Data/ICLR2025_ambiguous/camo/test/outputs/gpt_object.jsonl", help="epoch")
    parser.add_argument("--file_path_bbox", type=str, default="/data/projects/punim1996/Data/ICLR2025_ambiguous/camo/test/outputs/gpt_object.jsonl", help="epoch")

    args = parser.parse_args()

    accuracy = calculate_accuracy(args.file_path_object)

    print(f"Accuracy: {accuracy:.2f}%")

    good_count, excellent_count = calculate_iou(args.file_path_bbox)

    print(f"ap0.5: {good_count:.2f}%", f"ap0.75: {excellent_count:.2f}%")
