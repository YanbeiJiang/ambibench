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
import time

client = genai.Client(api_key="")

def describe_image(prompt, image_path) -> str:
    """Return Gemini's guess for the main object in *image_path*."""
    # with Image.open(image_path) as img:
    #     img_rgb = img.convert("RGB")

    with open(image_path, 'rb') as f:
        image_bytes = f.read()
    attempts = 0
    while attempts < 5:  # Retry up to 5 times
        try:
            if "mp4" in image_path:
                response = client.models.generate_content(
                    model='models/gemini-2.5-pro',
                    contents=[
                        types.Part.from_bytes(
                            data=image_bytes,
                            mime_type=f'highlighted/mp4',
                        ),
                        prompt
                    ]
                )
            else:
                response = client.models.generate_content(
                    model='models/gemini-2.5-pro',
                    contents=[
                        types.Part.from_bytes(
                            data=image_bytes,
                            mime_type=f'image/jpeg',
                        ),
                        prompt
                    ]
                )
            break
        except Exception as e:
            # Increment the attempts counter if an error occurs
            attempts += 1
            time.sleep(30)
            print(f"Error occurred during generation (Attempt {attempts}/3): {e}")
    if response.text:
        print(response.text)
        return response.text.strip()
    else:
        return "None"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MCTS to generate reasoning trajectories")
    parser.add_argument("--input_object", type=str, default="/data/projects/punim1996/Data/ICLR2025_ambiguous/camo/camo_object_test.json", help="epoch")
    parser.add_argument("--input_bbox", type=str, default="/data/projects/punim1996/Data/ICLR2025_ambiguous/camo/camo_bbox_test.json", help="epoch")
    parser.add_argument("--output_object", type=str, default="/data/projects/punim1996/Data/ICLR2025_ambiguous/camo/test/outputs/gemini_object.jsonl", help="epoch")
    parser.add_argument("--output_bbox", type=str, default="/data/projects/punim1996/Data/ICLR2025_ambiguous/camo/test/outputs/gemini_bbox.jsonl", help="epoch")
    parser.add_argument("--input_highlighted", type=str, default="/data/projects/punim1996/Data/ICLR2025_ambiguous/camo/camo_bbox_test.json", help="epoch")
    parser.add_argument("--output_highlighted", type=str, default="/data/projects/punim1996/Data/ICLR2025_ambiguous/camo/test/outputs/gemini_bbox.jsonl", help="epoch")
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
    
    with open(args.input_highlighted, "r") as f:
        data = json.load(f)
    correct = 0
    results = []
    for each in tqdm(data):
        image_path = each["images"][0]
        prompt = each["messages"][0]["content"].split("<image>")[1].strip()
        predicted = describe_image(prompt, image_path)
        ground_truth = each["messages"][1]["content"]

        results.append({"img_path": image_path, "response": predicted, "labels": ground_truth})


    with open(args.output_highlighted, "w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    main()
