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
        You are a linguistic expert. Determine whether the following two phrases are **semantically similar** or **describe a similar concept or theme**. 
        They do not need to be exactly the same or strict synonyms. 
        If they are describing related things (even if phrased differently), treat them as a match.

        Examples of matches:
        - "a photo of flowers" and "flower arrangement" (both about flowers)
        - "a man riding a bicycle" and "a person on a bike"
        - "cat" and "kitten" (closely related concepts)

        Examples of non-matches:
        - "car" and "tree" (completely unrelated)
        - "flower" and "car" (different topics)

        If they are semantically similar, return: True  
        If they are unrelated, return: False  

        Phrase 1: {predicted}  
        Phrase 2: {ground_truth}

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
    
def calculate_accuracy_open(jsonl_file_path):

    """
    Calculate accuracy by comparing 'response' (predictions) with 'labels' (ground truth)
    from a JSONL file.
    
    Args:
        jsonl_file_path (str): Path to the JSONL file
        
    Returns:
        float: Accuracy score (percentage)
    """
    near_correct = 0
    far_correct = 0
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
                    # try:
                    #     image_path = data['images'][0]['path']
                    # except:
                    #     image_path = data['img_path']                      
                    pred_objects = parse_llm_output(prediction)
                    ground_truth = ast.literal_eval(ground_truth)
                    if len(ground_truth.values()) == 2:
                        ground_truth_objects = [ground_truth["hybridnear"], ground_truth["hybridfar"]]
                        #print(ground_truth_objects)
                        if len(pred_objects) < 2:
                            continue
                        if check_correct(pred_objects[0].lower(), ground_truth_objects[0].lower()):
                            near_correct += 1
                        if check_correct(pred_objects[1].lower(), ground_truth_objects[1].lower()):
                            far_correct += 1
                    elif len(ground_truth.values()) == 3:
                        ground_truth_objects = [ground_truth["near"], ground_truth["far"], ground_truth["very far"]]

                        if len(pred_objects) < 3:
                            continue

                        if check_correct(pred_objects[0].lower(), ground_truth_objects[0].lower()):
                            near_correct += 1
                        if check_correct(pred_objects[1].lower(), ground_truth_objects[1].lower()) and check_correct(pred_objects[2].lower(), ground_truth_objects[2].lower()):
                            far_correct += 1
                    # gt_objects = parse_ground_truth(ground_truth)
                    
                    # for gt_object in gt_objects:
                    #     if pred_object:
                    # print(prediction)
                    # print(ground_truth)

                    total += 1
                    
                except json.JSONDecodeError:
                    print(f"Warning: Skipping invalid JSON line: {line}")

        near_accuracy = (near_correct / total) * 100
        far_accuracy = (far_correct / total) * 100
        
        return near_accuracy, far_accuracy
    
    except FileNotFoundError:
        print(f"Error: File not found at {jsonl_file_path}")
        return 0.0


def calculate_accuracy_choice(jsonl_file_path):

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
                    prediction = prediction.split(",")
                    prediction = [pred.strip() for pred in prediction]
                    ground_truth = ground_truth.split(",")
                    ground_truth = [pred.strip() for pred in ground_truth]
                    # try:
                    #     image_path = data['images'][0]['path']
                    # except:
                    #     image_path = data['img_path']                      
                    # pred_object = parse_llm_output(prediction)
 
                    # gt_objects = parse_ground_truth(ground_truth)
                    
                    # for gt_object in gt_objects:
                    #     if pred_object:
                    if list(set(ground_truth)) == list(set(prediction)):
                        correct += 1

                    total += 1
                    
                except json.JSONDecodeError:
                    print(f"Warning: Skipping invalid JSON line: {line}")

        accuracy = (correct / total) * 100

        
        return accuracy
    
    except FileNotFoundError:
        print(f"Error: File not found at {jsonl_file_path}")
        return 0.0
 
def parse_llm_output(llm_output):
    """
    解析LLM输出格式: Object: 'object name'; Bounding Box: (x_min, y_min), (x_max, y_max)
    """
    try:
        if "◁/think▷" in llm_output:
            llm_output = llm_output.split("◁/think▷")[1].strip()
        # 提取object name
        object_match = None
        object_name = ""
        if "," in llm_output:
            object_name = llm_output.split(",")
            object_name = [name.strip() for name in object_name]
        # 提取bounding box coordinates
        #bbox_match = re.search(r"Bounding Box:\s*\(([^)]+)\),\s*\(([^)]+)\)", llm_output)

        
        return object_name
    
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
    parser.add_argument("--file_path_object", type=str, default="/data/projects/punim1996/Data/ICLR2025_ambiguous/hybrid/test/outputs/ovis_open.jsonl", help="epoch")
    parser.add_argument("--file_path_bbox", type=str, default="/data/projects/punim1996/Data/ICLR2025_ambiguous/hybrid/test/outputs/gpt_object.jsonl", help="epoch")

    args = parser.parse_args()
    
    near_accuracy, far_accuracy = calculate_accuracy_open(args.file_path_object)

    print(near_accuracy, far_accuracy)

    # accuracy = calculate_accuracy_choice(args.file_path_bbox)

    # print(f"Accuracy: {accuracy:.2f}%")
