import json
import argparse
from pathlib import Path
import re
from openai import OpenAI
from tqdm import tqdm
import ast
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
    all_ious = []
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
                    try:
                        image_path = data['images'][0]['path']
                    except:
                        image_path = data['img_path']                      
                    pred_object, pred_bbox = parse_llm_output(prediction, image_path, jsonl_file_path)
 
                    gt_objects, gt_bboxes = parse_ground_truth(ground_truth)
                    
                    for gt_object in gt_objects:
                        if pred_object:
                            if check_correct(pred_object.lower(), gt_object.lower()):
                                correct += 1
                                break
                    iou_scores_list = []
                    for gt_bbox in gt_bboxes:

                        iou_score = get_iou(gt_bbox, pred_bbox)
                        #print(iou_score)
                        iou_scores_list.append(iou_score)
                    best_iou = max(iou_scores_list)
                    all_ious.append(best_iou)
                    total += 1
                    
                except json.JSONDecodeError:
                    print(f"Warning: Skipping invalid JSON line: {line}")

        accuracy = (correct / total) * 100

        good_count = sum(i >= 0.5 for i in all_ious) / total * 100
        excellent_count = sum(i >= 0.75 for i in all_ious) / total * 100
        
        return accuracy, good_count, excellent_count
    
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

def parse_llm_output(llm_output, image_path, jsonl_file_path):
    """
    解析LLM输出格式: Object: 'object name'; Bounding Box: (x_min, y_min), (x_max, y_max)
    """
    try:
        if "◁/think▷" in llm_output:
            llm_output = llm_output.split("◁/think▷")[1].strip()
        # 提取object name
        object_match = None
        object_name = ""
        print(llm_output)
        if "Object:" in llm_output:
            try:
                object_match = re.search(r"Object:\s*['\"]?([^'\";\n]+)['\"]?", llm_output)
                object_name = object_match.group(1).strip()
            except:
                object_name = ""
        elif ";" in llm_output:
            object_name = llm_output.split(";")[0].strip()
        # 提取bounding box coordinates
        #bbox_match = re.search(r"Bounding Box:\s*\(([^)]+)\),\s*\(([^)]+)\)", llm_output)
        bbox_match = None
        if "Bounding Box:" in llm_output:
            bbox_match = re.search(r"Bounding Box:[^0-9\-]*([0-9\.\-]+)[^\d\-]+([0-9\.\-]+)[^\d\-]+([0-9\.\-]+)[^\d\-]+([0-9\.\-]+)", llm_output)
        elif ";" in llm_output:
            bbox_match = re.search(r"[^0-9\-]*([0-9\.\-]+)[^\d\-]+([0-9\.\-]+)[^\d\-]+([0-9\.\-]+)[^\d\-]+([0-9\.\-]+)", llm_output.split(";")[1].strip())
        #print(bbox_match.groups())
        try:
            x1, y1, x2, y2 = map(float, bbox_match.groups())
            #print(x1, y1, x2, y2)
            if x1 < 1 and y1 < 1 and x2 < 1 and y2 < 1:
                with Image.open(image_path) as img:
                    width, height = img.size
                bbox_dict = {
                    "x_min": x1*width,
                    "y_min": y1*height,
                    "x_max": x2*width,
                    "y_max": y2*height
                }
            else:
                bbox_dict = {
                    'x_min': x1,
                    'y_min': y1,
                    'x_max': x2,
                    'y_max': y2
                }
        except:
            bbox_dict = {
                    'x_min': 0,
                    'y_min': 0,
                    'x_max': 0,
                    'y_max': 0
                }
            # 解析坐标
        # min_coords = [float(x.strip()) for x in bbox_match.group(1).split(',')]
        # max_coords = [float(x.strip()) for x in bbox_match.group(2).split(',')]
        
        # if len(min_coords) != 2 or len(max_coords) != 2:
        #     return None, None
        
        # bbox_dict = {
        #     'x_min': min_coords[0],
        #     'y_min': min_coords[1],
        #     'x_max': max_coords[0],
        #     'y_max': max_coords[1]
        # }
        
        return object_name, bbox_dict
    
    except Exception as e:
        print(f"解析LLM输出时出错: {e}")
        return None, None

def parse_ground_truth(llm_text):
    """
    Extract bounding box coordinates from LLM text output.
    Expected format: 'Bounding Box: (x_min, y_min), (x_max, y_max)'
    """

    parts = llm_text.split(';')
    if len(parts) != 2:
        return None, None
    
    # 解析object names
    objects_str = parts[0].strip()
    objects = [obj.strip() for obj in objects_str.split(',')]
    
    # 解析bounding boxes
    bboxes_str = parts[1].strip()
    bboxes_list = ast.literal_eval(bboxes_str)
    
    # 转换为字典格式
    bboxes = []
    #print(bboxes_list)
    for bbox in bboxes_list:
        if type(bbox) == list:
            bbox = bbox[0]
            if len(bbox) == 4:
                bbox_dict = {
                    'x_min': bbox[0],
                    'y_min': bbox[1],
                    'x_max': bbox[2],
                    'y_max': bbox[3]
                }
                bboxes.append(bbox_dict)
        else:
            if len(bboxes_list) == 4:
                bbox_dict = {
                    'x_min': bboxes_list[0],
                    'y_min': bboxes_list[1],
                    'x_max': bboxes_list[2],
                    'y_max': bboxes_list[3]
                }
                bboxes.append(bbox_dict)
                break
    return objects, bboxes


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
                    try:
                        image_path = data['images'][0]['path']
                    except:
                        image_path = data['img_path']            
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
    #parser.add_argument("--file_path_bbox", type=str, default="/data/projects/punim1996/Data/ICLR2025_ambiguous/camo/test/outputs/gpt_object.jsonl", help="epoch")

    args = parser.parse_args()
    
    accuracy, good_count, excellent_count = calculate_accuracy(args.file_path_object)

    print(f"Accuracy: {accuracy:.2f}%")

    # good_count, excellent_count = calculate_iou(args.file_path_bbox)

    print(f"ap0.5: {good_count:.2f}%", f"ap0.75: {excellent_count:.2f}%")
