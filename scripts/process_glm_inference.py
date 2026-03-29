import re
import base64
import argparse
import string
import warnings
from omegaconf import OmegaConf
from PIL import Image
import io
import os
import json
import torch
from tqdm.auto import tqdm

from openai import OpenAI


def clean_response(text):
    """Remove special labels like <|begin_of_box|>...<|end_of_box|> and keep only the content."""
    # Extract content between the labels
    pattern = r'<\|begin_of_box\|>(.*?)<\|end_of_box\|>'
    matches = re.findall(pattern, text)
    if matches:
        return matches[0].strip()
    # If no labels found, return the original text stripped
    return text.strip()


def encode_image(image_path):
    with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')


def get_qwen_client():
    client = OpenAI(
        base_url="https://api.deepinfra.com/v1/openai",
        api_key=API_KEY
    )

    return client


def run_qwen(client, img_path, prompt):
    base64_image = encode_image(img_path)

    response = client.chat.completions.create(
        # model="Qwen/Qwen3-VL-235B-A22B-Instruct",
        # model="Qwen/Qwen3-VL-30B-A3B-Instruct",
        model="zai-org/GLM-4.6V",
        messages=[{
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
        }]
    )

    return response.choices[0].message.content


API_KEY = "bS2Lq4GGHJa45WzzvhACMGDbcNdrmPyY"
ORIENTATION_PROMPT = "For each image, is the object in an orientation that is usually seen? Please answer yes or no for each image."
PART_NAME_PROMPT = "What is the name of the part of the object that is masked out as {}? If you cannot find the part or are unsure, say unknown. Please only output the part name as one word or phrase"
PART_NAME_PROMPT_WITH_CATEGORY = "What is the name of the part of the {} that is masked out as {}? If you cannot find the part or are unsure, say unknown. Please only output the part name as one word or phrase"

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)

    args = parser.parse_args()
    base_config = OmegaConf.load(args.config)
    cli_config = OmegaConf.create(vars(args))
    config = OmegaConf.merge(base_config, cli_config)

    PART_RENDERING_DIR = config.rendering.output_dir
    OUTPUT_DIR = config.gpt.output_dir

    client = get_qwen_client()

    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR, exist_ok=True)

    for a_file in tqdm(os.listdir(PART_RENDERING_DIR)):
        if not a_file.endswith(".png"):
            continue
        
        with open(os.path.join(PART_RENDERING_DIR, a_file.split(".")[0].replace("_front", "").replace("_back", "") + ".json"), "r") as f:
            color_name_dict = json.load(f)

        pix_to_face_path = os.path.join(PART_RENDERING_DIR, a_file.replace('.png', '_pix_to_face.pt'))
        pix_to_face = torch.load(pix_to_face_path)
        assert pix_to_face.shape[-1] == 1
        pix_to_face = pix_to_face.squeeze()

        face_color_path = os.path.join(PART_RENDERING_DIR, a_file.replace("_front", "").replace("_back", "").replace('.png', '_face_colors.pt'))
        face_color_ids = torch.load(face_color_path)

        visible_mask = (pix_to_face != -1)
        visible_colors = face_color_ids[pix_to_face[visible_mask]]
        unique_color_ids, counts = torch.unique(visible_colors, return_counts=True)
        unique_colors = [color_name_dict[f'{color_id.item()}'] for color_id in unique_color_ids]

        if 'victoria' in a_file or 'michael' in a_file or 'david' in a_file:
            category = 'human'
        else:
            category = a_file.split('_')[0].rstrip(string.digits)

        selected_colors = []
        count_threshold = 0.01
        for i in range(len(unique_colors)):
            if counts[i] / torch.sum(counts) < count_threshold:
                warnings.warn(f"Color {unique_colors[i]} is too small ({counts[i] / torch.sum(counts)}), skipping")
                continue
            selected_colors.append(unique_colors[i])

        answers = {}

        # prompt_input = ALL_PART_NAME_PROMPT.format(', '.join(selected_colors))
        # response = run_gpt5(client, os.path.join(PART_RENDERING_DIR, a_file), prompt_input)
        # print("[Q] ", prompt_input)
        # print("[A] ", response)

        for color_name in selected_colors:
            try:
                response = run_qwen(client, os.path.join(PART_RENDERING_DIR, a_file), PART_NAME_PROMPT.format(color_name))
                # response = run_qwen(client, os.path.join(PART_RENDERING_DIR, a_file),
                #                     PART_NAME_PROMPT_WITH_CATEGORY.format(category, color_name))

                response = clean_response(response)

                print("[Q] ", PART_NAME_PROMPT.format(color_name))
                # print("[Q] ", PART_NAME_PROMPT_WITH_CATEGORY.format(category, color_name))
                print("[A] ", response)

                assert color_name not in answers.keys()

                answers[color_name] = response
            except:
                warnings.warn('[INFO] some problems encountered')
                answers[color_name] = 'unknown'

        output_filename = os.path.join(OUTPUT_DIR, a_file.split(".")[0] + "_answer.json")
        with open(output_filename, "w") as f:
            json.dump(answers, f)

