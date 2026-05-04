"""
Script: label_images_with_gemini.py

Given a directory of images, this script uses the Google Gemini Vision model to identify the primary object in each image and stores the results in a JSON file (mapping filename → label).

Usage:
    python label_images_with_gemini.py /path/to/images output.json

Requirements:
    pip install google-generativeai pillow tqdm

Before running, export your API key:
    export GEMINI_API_KEY="<YOUR_KEY>"
"""

import argparse
import json
import os
import pathlib
from typing import Dict

import google.generativeai as genai
from PIL import Image
from tqdm import tqdm
from google.genai import types
from google import genai
import re
from openai import OpenAI
import base64

client = OpenAI(api_key="")
def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")

def describe_image(prompt, image_path) -> str:
    """Return Gemini's guess for the main object in *image_path*."""
    base64_image = encode_image(image_path)
    response = client.chat.completions.create(
        model="gpt-5",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": prompt
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image}"
                        }
                    }
                ]
            }
        ]
    )
    if response.choices[0].message.content:
        print(response.choices[0].message.content)
        return response.choices[0].message.content.strip()
    else:
        return "None"

def main() -> None:
    parser = argparse.ArgumentParser(description="Run MCTS to generate reasoning trajectories")
    parser.add_argument("--input_object", type=str, default="/data/projects/punim1996/Data/ICLR2025_ambiguous/camo/camo_object_test.json", help="epoch")
    parser.add_argument("--input_bbox", type=str, default="/data/projects/punim1996/Data/ICLR2025_ambiguous/camo/camo_bbox_test.json", help="epoch")
    parser.add_argument("--output_object", type=str, default="/data/projects/punim1996/Data/ICLR2025_ambiguous/camo/test/outputs/gemini_object.jsonl", help="epoch")
    parser.add_argument("--output_bbox", type=str, default="/data/projects/punim1996/Data/ICLR2025_ambiguous/camo/test/outputs/gemini_bbox.jsonl", help="epoch")
    parser.add_argument("--input_video", type=str, default="/data/projects/punim1996/Data/ICLR2025_ambiguous/camo/camo_bbox_test.json", help="epoch")
    parser.add_argument("--output_video", type=str, default="/data/projects/punim1996/Data/ICLR2025_ambiguous/camo/test/outputs/gemini_bbox.jsonl", help="epoch")
    args = parser.parse_args()

    with open(args.input_object, "r") as f:
        data = json.load(f)
        
    correct = 0
    results = []
    for each in tqdm(data):
        image_path = each["images"][0]
        prompt = each["messages"][0]["content"].split("<image>")[1].strip()
        predicted = describe_image(prompt, image_path)
        ground_truth = each["messages"][1]["content"]
        results.append({"img_path": image_path, "response": predicted, "labels": ground_truth})

    with open(args.output_object, "w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    with open(args.input_bbox, "r") as f:
        data = json.load(f)
    correct = 0
    results = []
    for each in tqdm(data):
        image_path = each["images"][0]
        prompt = each["messages"][0]["content"].split("<image>")[1].strip()
        predicted = describe_image(prompt, image_path)
        ground_truth = each["messages"][1]["content"]

        results.append({"img_path": image_path, "response": predicted, "labels": ground_truth})

    with open(args.output_bbox, "w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    
    # with open(args.input_video, "r") as f:
    #     data = json.load(f)
    # correct = 0
    # results = []
    # for each in tqdm(data):
    #     image_path = each["images"][0]
    #     prompt = each["messages"][0]["content"].split("<video>")[1].strip()
    #     predicted = describe_image(prompt, image_path)
    #     ground_truth = each["messages"][1]["content"]

    #     results.append({"img_path": image_path, "response": predicted, "labels": ground_truth})

    # with open(args.output_video, "w", encoding="utf-8") as f:
    #     for item in results:
    #         f.write(json.dumps(item, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
