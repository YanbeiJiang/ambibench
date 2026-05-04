import decord
import numpy as np
import json
from transformers import AutoProcessor
from vllm import LLM, SamplingParams
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor

model_path = "moonshotai/Kimi-VL-A3B-Thinking-2506"
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype="auto",
    device_map="auto",
    trust_remote_code=True,
)

processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

# ----------- Settings -----------
def resize_image_and_convert_to_pil(image, max_size=448):
    with Image.fromarray(image) as img:
        width, height = img.size
        max_side = max(width, height)
        scale_ratio = max_size / max_side
        new_width, new_height = int(width * scale_ratio), int(height * scale_ratio)

        img_resized = img.resize((new_width, new_height))

        return img_resized

def fmt_timestamp(timestamp_sec):
    hours = int(timestamp_sec // 3600)
    minutes = int((timestamp_sec % 3600) // 60)
    seconds = int(timestamp_sec % 60)
    return "{:02d}:{:02d}:{:02d}".format(hours, minutes, seconds)

def get_video_frames(video_path, sample_fps=1, sample_frames=-1):
    vr = decord.VideoReader(video_path)
    
    if sample_fps > 0:
        assert sample_frames < 0, "sample_frames and sample_fps cannot be set at the same time"
        fps = vr.get_avg_fps()
        video_duration = int(len(vr) / fps)
        sample_frames = int(video_duration * sample_fps) + 1
    elif sample_frames < 0:
        raise ValueError("sample_fps and sample_frames cannot be set at the same time")

    frame_inds = np.linspace(0, len(vr) - 1, sample_frames).round().astype(int)
    frames = vr.get_batch(frame_inds).asnumpy()
    timestamps = (frame_inds / fps).astype(np.int32)
    return frames, timestamps

def build_messages(frames, timestamps, prompt, with_timestamp=True, max_size=448):
    contents = []
    images = [resize_image_and_convert_to_pil(frame) for frame in frames]

    for timestamp in timestamps:
        if with_timestamp:
            timestamp_message = {
                'type': 'text',
                'text': fmt_timestamp(timestamp)
            }
            contents.append(timestamp_message)
        part_message = {
            'type': 'image',
            'image': ''
        }
        contents.append(part_message)


    prompt_content = {
        'type': 'text',
        'text': prompt
    }
    contents.append(prompt_content)

    messages = [{'role': 'user', 'content': contents}]
    return images, messages

with open("/data/projects/punim1996/Data/ICLR2025_ambiguous/motion/motion_categories_video.json", "r") as f:
    data = json.load(f)
results = []
for each in data:
    prompt = each["messages"][0]["content"].split("<video>")[1]
    max_size = 448
    with_timestamp = True
    video_path = each["videos"][0]

    frames, timestamps = get_video_frames(video_path, sample_fps=1)

    images, messages = build_messages(frames, timestamps, prompt, with_timestamp=with_timestamp, max_size=max_size)

    text = processor.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")

    #images = [Image.open(path) for path in images]
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path} for image_path in images
            ] + [{"type": "text", "text": prompt}],
        },
    ]
    text = processor.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
    inputs = processor(images=images, text=text, return_tensors="pt", padding=True, truncation=True).to(model.device)
    generated_ids = model.generate(**inputs, max_new_tokens=32768, temperature=0.8)
    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    response = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]
    print(response)
    results.append({"response": response.split("◁/think▷")[1], "labels": each["messages"][1]["content"], "messages": each["messages"], "videos": each["videos"]})

with open("/data/projects/punim1996/Data/ICLR2025_ambiguous/motion/test/outputs/kimi_video.jsonl", "w", encoding="utf-8") as f:
    for item in results:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")