import json
import argparse
from pathlib import Path
import re
from openai import OpenAI
from tqdm import tqdm
import ast
from PIL import Image
from collections import defaultdict
import numpy as np
qwen_client = OpenAI(
    api_key='EMPTY',
    base_url=f'http://0.0.0.0:30000/v1',
)
model = qwen_client.models.list().data[0].id
print(model)

with open("/data/projects/punim1996/Data/ICLR2025_ambiguous/multi-scene/multi-scene_categories_bbox.json", "r") as f:
   original_data = json.load(f)

def check_correct_highlighted(predicted, ground_truth1, ground_truth2):
    prompt = f"""
        You are a linguistic expert. You are giving a predict phrase and two ground truth phrase,  determine whether the predict phrase is **semantically similar** or **describe a similar concept or theme** to any of one ground truth phrase, if any one of them matches, then return True, otherwise return False. 
        They do not need to be exactly the same or strict synonyms. 
        If they are describing related things (even if phrased differently), treat them as a match.

        Examples of matches:
        - "a photo of flowers" and "flower arrangement" (both about flowers)
        - "a man riding a bicycle" and "a person on a bike"
        - "cat" and "kitten" (closely related concepts)

        Examples of non-matches:
        - "car" and "tree" (completely unrelated)
        - "flower" and "car" (different topics)

        If one of ground truth are semantically similar to the predict, return: True  
        If all of them are unrelated, return: False  

        Predict Phrase: {predicted}  
        Ground Truth Phrase 1: {ground_truth1}
        Ground Truth Phrase 2: {ground_truth2}

        Answer with only one word: True or False.
        """
    messages = [{'role': 'user', 'content': [
            {'type': 'text', 'text': prompt},
        ]}]
    resp = qwen_client.chat.completions.create(model=model, messages=messages, max_tokens=512, temperature=0)

    response = resp.choices[0].message.content
    #print(response)
    if response == "True" or response == "true":
        return True
    else:
        return False

def check_correct_open(predicted, ground_truth):
    prompt = f"""
        "You are a linguistic expert. You are given a predicted list of objects and a ground-truth list of objects. Determine whether the predicted list fully contains or covers all objects in the ground-truth list. An object in the predicted list may count as a match if its name is semantically similar to, or describes a concept or theme similar to, a ground-truth object. Return True if all ground-truth objects are covered; return False if any object is missing."

        Predict Objects: {predicted}  
        Ground Truth Objects: {ground_truth}

        Answer with only one word: True or False.
        """
    messages = [{'role': 'user', 'content': [
            {'type': 'text', 'text': prompt},
        ]}]
    resp = qwen_client.chat.completions.create(model=model, messages=messages, max_tokens=512, temperature=0)

    response = resp.choices[0].message.content
    #print(response)
    if response == "True" or response == "true":
        return True
    else:
        return False
    

def calculate_accuracy_highlighted(jsonl_file_path):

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
                    ground_truth = ground_truth.split(";")
                    ground_truth = [name.strip() for name in ground_truth]
                    # try:
                    #     image_path = data['images'][0]['path']
                    # except:
                    #     image_path = data['img_path']                      
                    pred_objects = parse_llm_output(prediction)
                    if len(pred_objects) == 2 and check_correct_highlighted(pred_objects[0], ground_truth[0], ground_truth[1]) and check_correct_highlighted(pred_objects[1], ground_truth[0], ground_truth[1]):
                        correct += 1
                    
                    # gt_objects = parse_ground_truth(ground_truth)
                    
                    # for gt_object in gt_objects:
                    #     if pred_object:
                    # print(prediction)
                    # print(ground_truth)

                    total += 1
                    
                except json.JSONDecodeError:
                    print(f"Warning: Skipping invalid JSON line: {line}")

        accuracy = (correct / total) * 100

        
        return accuracy
    
    except FileNotFoundError:
        print(f"Error: File not found at {jsonl_file_path}")
        return 0.0

    
def calculate_accuracy_open(jsonl_file_path):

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
                    ground_truth = ground_truth.replace(";", ",")
        
                    # try:
                    #     image_path = data['images'][0]['path']
                    # except:
                    #     image_path = data['img_path']                      
                    pred_objects = parse_llm_output(prediction)
                    pred_objects = ", ".join(pred_objects)
                    if check_correct_open(pred_objects, ground_truth):
                        correct += 1
                    
                    # gt_objects = parse_ground_truth(ground_truth)
                    
                    # for gt_object in gt_objects:
                    #     if pred_object:
                    # print(prediction)
                    # print(ground_truth)

                    total += 1
                    
                except json.JSONDecodeError:
                    print(f"Warning: Skipping invalid JSON line: {line}")

        accuracy = (correct / total) * 100

        
        return accuracy
    
    except FileNotFoundError:
        print(f"Error: File not found at {jsonl_file_path}")
        return 0.0

def parse_bbox_string(bbox_str):
    """解析bbox字符串，返回bbox列表"""
    try:
        # 使用ast.literal_eval安全解析字符串
        
        bbox_list = ast.literal_eval(bbox_str)
        if not isinstance(bbox_list, list):
            return []
        
        #print(bbox_list)
        # 检查是否是两层list结构
        new_bbox_list = []
        for item in bbox_list:
            if isinstance(item, float) or isinstance(item, int):
                return [bbox_list]
            if not isinstance(item, tuple) and not isinstance(item, list):
                return []
            if isinstance(item, tuple):
                item = list(item)
            #print(type(item))
            for each in item[0:4]:
                if not isinstance(each, float) and not isinstance(each, int):
                    return []
            new_bbox_list.append(item)
        return new_bbox_list
    except:
        #print(f"Error parsing bbox string: {bbox_str}")
        return []

def calculate_iou(box1, box2):
    """计算两个bbox的IoU"""
    # box format: [x_min, y_min, x_max, y_max]
    x1_min, y1_min, x1_max, y1_max = box1[:4]
    x2_min, y2_min, x2_max, y2_max = box2[:4]
    
    # 计算交集区域
    intersect_x_min = max(x1_min, x2_min)
    intersect_y_min = max(y1_min, y2_min)
    intersect_x_max = min(x1_max, x2_max)
    intersect_y_max = min(y1_max, y2_max)
    
    # 如果没有交集，返回0
    if intersect_x_min >= intersect_x_max or intersect_y_min >= intersect_y_max:
        return 0.0
    
    # 计算交集面积
    intersect_area = (intersect_x_max - intersect_x_min) * (intersect_y_max - intersect_y_min)
    
    # 计算并集面积
    box1_area = (x1_max - x1_min) * (y1_max - y1_min)
    box2_area = (x2_max - x2_min) * (y2_max - y2_min)
    union_area = box1_area + box2_area - intersect_area
    
    # 计算IoU
    if union_area == 0:
        return 0.0
    
    return intersect_area / union_area

def calculate_accuracy_bbox(jsonl_file_path, iou_threshold=0.5):
    """
    计算accuracy
    data_list: [(image_path, ground_truth_str, predicted_str), ...]
    """
    idx = 0
    # 按image_path分组
    image_groups = defaultdict(list)
    with open(jsonl_file_path, 'r') as file:
        for line in tqdm(file):
            # Parse JSON line
            data = json.loads(line.strip())
            if "gemini" in jsonl_file_path or "gpt" in jsonl_file_path:
                image_path = data["img_path"]
                object_name = original_data[idx]["messages"][0]["content"].split(" position of all the possible ")[1].split(" in the image")[0]
            else:
                image_path = data["images"][0]["path"]
                object_name = data["messages"][0]["content"].split(" position of all the possible ")[1].split(" in the image")[0]

            # Get prediction and ground truth
            prediction = data.get('response')
            #print(prediction)
            ground_truth = data.get('labels')
            #object_name = data["messages"][0]["content"].split(" position of all the possible ")[1].split(" in the image")[0]
            image_groups[image_path].append((ground_truth, prediction, object_name))
            idx += 1

    # 存储每个图像类别的结果
    image_results = {}
    
    for image_path, bbox_pairs in image_groups.items():
        #print(f"\nProcessing image: {image_path}")
        
        # 统计这个图像中所有的ground truth
        total_obvious = 0
        total_hidden = 0
        matched_obvious = 0
        matched_hidden = 0
        
        for gt_str, pred_str, object_name in bbox_pairs:
            # 解析ground truth和predicted bbox
            gt_bboxes = parse_bbox_string(gt_str)
            match = re.search(r"\[\(.*?\)\]", pred_str)
            if match:
                pred_bboxes = parse_bbox_string(match.group(0))
            else:
                match = re.search(r"\[.*?\]", pred_str)
                if match:
                    pred_bboxes = parse_bbox_string(match.group(0))
                else:
                    pred_bboxes = []
            
            #print("gt_bboxes: ", gt_bboxes)
            #print("pred_bboxes: ", pred_bboxes)
            # 统计ground truth中的obvious和hidden总数
            for gt_bbox in gt_bboxes:
                if len(gt_bbox) >= 5:  # 确保有标签
                    label = gt_bbox[4]
                    if label == 'hidden' or "human" in object_name or "face" in object_name or "woman" in object_name:
                        total_hidden += 1
                    elif label == 'obvious':
                        total_obvious += 1
            if pred_bboxes == [] or type(pred_bboxes) != list:
                continue
            # 对每个predicted bbox找到最佳匹配的ground truth
            for pred_bbox in pred_bboxes:
                if len(pred_bbox) < 4:  # 确保有坐标信息
                    continue
                    
                best_iou = 0
                best_match_label = None
                
                # 与所有ground truth比较
                for gt_bbox in gt_bboxes:
                    if len(gt_bbox) < 5:
                        continue
                        
                    iou = calculate_iou(pred_bbox, gt_bbox)
                    #print(iou)
                    # 找到IoU最大的匹配
                    if iou > best_iou:
                        best_iou = iou
                        best_match_label = gt_bbox[4]
                
                # 如果IoU超过阈值，则计为正确匹配
                if best_iou >= iou_threshold and best_match_label:
                    if best_match_label == 'hidden':
                        matched_hidden += 1
                    elif best_match_label == 'obvious':
                        matched_obvious += 1
        # print(bbox_pairs)
        # # 计算这个图像的accuracy
        # print("matched_obvious: ", matched_obvious)
        # print("matched_hidden: ", matched_hidden)
        if matched_obvious >= 1:
            obvious_accuracy = 1.0
        else:
            obvious_accuracy = 0.0

        # if matched_hidden >= 1:
        #     hidden_accuracy = 1.0
        # else:
        #     hidden_accuracy = 0.0
        # obvious_accuracy = matched_obvious / total_obvious if total_obvious > 0 else 0
        hidden_accuracy = matched_hidden / total_hidden if total_hidden > 0 else 0
        
        image_results[image_path] = {
            'obvious_accuracy': obvious_accuracy,
            'hidden_accuracy': hidden_accuracy,
            'total_obvious': total_obvious,
            'total_hidden': total_hidden,
            'matched_obvious': matched_obvious,
            'matched_hidden': matched_hidden
        }
        
        #print(f"  Obvious: {matched_obvious}/{total_obvious} = {obvious_accuracy:.4f}")
        #print(f"  Hidden: {matched_hidden}/{total_hidden} = {hidden_accuracy:.4f}")
    
    # 计算平均accuracy
    obvious_accuracies = [result['obvious_accuracy'] for result in image_results.values() if result['obvious_accuracy'] is not None]
    hidden_accuracies = [result['hidden_accuracy'] for result in image_results.values() if result['hidden_accuracy'] is not None]
    
    mean_obvious_accuracy = np.mean(obvious_accuracies) if obvious_accuracies else 0
    mean_hidden_accuracy = np.mean(hidden_accuracies) if hidden_accuracies else 0
    
    print(f"\n=== Final Results ===")
    print(f"Mean Obvious Accuracy: {mean_obvious_accuracy:.4f}")
    print(f"Mean Hidden Accuracy: {mean_hidden_accuracy:.4f}")
    print(f"Number of images processed: {len(image_results)}")
    
    return mean_obvious_accuracy, mean_hidden_accuracy



def parse_llm_output(llm_output):
    """
    解析LLM输出格式: Object: 'object name'; Bounding Box: (x_min, y_min), (x_max, y_max)
    """
    try:
        if "◁/think▷" in llm_output:
            llm_output = llm_output.split("◁/think▷")[1].strip()
        if "." in llm_output:
            llm_output = llm_output.replace(".", "")
        if ";" in llm_output:
            llm_output = llm_output.split(";")
            llm_output = [name.strip() for name in llm_output]
        elif "\nlayer2" in llm_output.lower():
            
            llm_output = llm_output.split("\n")
            llm_output = [name.strip() for name in llm_output]
            #print(llm_output)
            assert(len(llm_output)>=2)
        else:
            llm_output = [llm_output]
        # 提取object name
        # object_match = None
        # object_name = ""
        # if "," in llm_output:
        #     object_name = llm_output.split(",")
        #     object_name = [name.strip() for name in object_name]
        # 提取bounding box coordinates
        #bbox_match = re.search(r"Bounding Box:\s*\(([^)]+)\),\s*\(([^)]+)\)", llm_output)

        
        return llm_output
    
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


if __name__ == "__main__":
    # Example usage
    parser = argparse.ArgumentParser(description="Run MCTS to generate reasoning trajectories")
    parser.add_argument("--file_path_object", type=str, default="/data/projects/punim1996/Data/ICLR2025_ambiguous/multi-scene/test/outputs/ovis_open.jsonl", help="epoch")
    parser.add_argument("--file_path_bbox", type=str, default="/data/projects/punim1996/Data/ICLR2025_ambiguous/multi-scene/test/outputs/ovis_bbox.jsonl", help="epoch")
    parser.add_argument("--file_path_highlighted", type=str, default="/data/projects/punim1996/Data/ICLR2025_ambiguous/multi-scene/test/outputs/ovis_highlighted.jsonl", help="epoch")

    args = parser.parse_args()
    
    accuracy = calculate_accuracy_open(args.file_path_object)

    print(f"Open Accuracy: {accuracy:.2f}%")

    mean_obvious_accuracy, mean_hidden_accuracy = calculate_accuracy_bbox(args.file_path_bbox)

    accuracy = calculate_accuracy_highlighted(args.file_path_highlighted)

    print(f"highlighted Accuracy: {accuracy:.2f}%")
