from pathlib import Path
import sys

# Resolve bundled code from this file, independently of the working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vtc.config import configure, defaults, prepare_run, validate_token_budget

CONFIG = configure("videomme") if __name__ == "__main__" else defaults("videomme")

import os
import json
import torch
import re
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from decord import VideoReader, cpu
from transformers import LlavaOnevisionForConditionalGeneration, AutoProcessor
from collections import defaultdict
import sys
import types
import math
from vtc.pruner import OTPrunerWithVQSQ, MLPVQAutoEncoder

import warnings
warnings.filterwarnings("ignore")

current_inference_stats = {"bpp": 0.0, "total_bits": 0.0, "num_pixels": 0}

def patch_llava_with_pruner(llava_model, pruner_model, num_frames):
    print(">> [Patch] Injecting VTC logic into get_video_features...")

    original_get_video_features = llava_model.model.get_video_features

    def get_video_features_patched(self, pixel_values, vision_feature_layer, vision_feature_select_strategy):

        if pixel_values.ndim == 5:
            b, t, c, h, w = pixel_values.shape
            total_pixels = b * t * h * w
        elif pixel_values.ndim == 4:
            total_pixels = pixel_values.shape[0] * pixel_values.shape[2] * pixel_values.shape[3]
        else:
            total_pixels = 1.0

        gt_features = original_get_video_features(
            pixel_values=pixel_values,
            vision_feature_layer=vision_feature_layer,
            vision_feature_select_strategy=vision_feature_select_strategy
        )
        dtype_orig = gt_features.dtype

        B, Total_L, C = gt_features.shape
        if Total_L % num_frames != 0:
            raise ValueError

        L = Total_L // num_frames

        input_tensor = gt_features.view(B, num_frames, L, C).float()

        with torch.no_grad():
            _, pruned_features, _ = pruner_model.forward_seg_real_comp(input_tensor,
                                    epsilon=CONFIG["epsilon"],
                                    spatial_weight=CONFIG["spatial_weight"],
                                    sinkhorn_iters=CONFIG["sinkhorn_iters"],
                                    outlier_alpha=CONFIG["outlier_alpha"],
                                    segment_size=CONFIG["segment_size"],
                                    delta_x=CONFIG["delta"],
                                    n_quantizers=CONFIG["real_num_quantizers"],
                                    gamma_vq=CONFIG["gamma_vq"],
                                    prefix_keep_tokens=CONFIG["prefix_num"],
                                    use_sq=CONFIG["use_sq"],
                                    use_compressor=CONFIG["use_compressor"],
                                    norm=CONFIG["norm"])

        if len(pruned_features.shape) == 4:
            L_prime = pruned_features.shape[2]
            reconstructed_features = pruned_features.view(B, num_frames * L_prime, C)
        else:
            reconstructed_features = pruned_features

        return reconstructed_features.to(dtype=dtype_orig)

    llava_model.model.get_video_features = types.MethodType(get_video_features_patched, llava_model.model)
    print(">>[Patch] Success.")

def adjust_input_ids(input_ids, attention_mask, video_token_id, target_count):
    ids = input_ids[0].tolist(); mask = attention_mask[0].tolist()

    from collections import Counter
    counts = Counter(ids)
    real_video_token_id = video_token_id
    if counts[video_token_id] < 100:
        for token, freq in counts.most_common(3):
            if freq > 500: real_video_token_id = token; break

    indices = [i for i, x in enumerate(ids) if x == real_video_token_id]
    if not indices: return input_ids, attention_mask
    start_idx, end_idx = indices[0], indices[-1]

    new_ids = ids[:start_idx] + [real_video_token_id] * target_count + ids[end_idx+1:]
    new_mask = mask[:start_idx] + [1] * target_count + mask[end_idx+1:]

    return torch.tensor([new_ids], dtype=torch.long), torch.tensor([new_mask], dtype=torch.long)

class VideoMMEDataset:
    def __init__(self, parquet_path, video_root, num_frames=32):
        self.video_root = video_root
        self.num_frames = num_frames

        print(f"Loading annotations from: {parquet_path}")
        try:
            self.df = pd.read_parquet(parquet_path)
        except Exception as e:
            raise ValueError(f"Failed to load parquet file: {e}")

        print(f"Building video index from {video_root} (searching subdirectories)...")
        self.video_index = self._build_video_index(video_root)
        print(f"Found {len(self.video_index)} videos in total.")

    def _build_video_index(self, root_path):
        """
        递归遍历文件夹，建立文件名(无后缀)到绝对路径的映射
        """
        video_map = {}

        valid_exts = {'.mp4', '.mkv', '.webm', '.avi'}

        for root, _, files in os.walk(root_path):
            for file in files:
                ext = os.path.splitext(file)[1].lower()
                if ext in valid_exts:

                    key = os.path.splitext(file)[0]
                    full_path = os.path.join(root, file)
                    video_map[key] = full_path

        return video_map

    def __len__(self):
        return len(self.df)

    def _load_frames(self, video_path):
        """
        使用 decord 读取视频帧，均匀采样
        """
        try:
            vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
            total_frames = len(vr)

            indices = np.linspace(0, total_frames - 1, self.num_frames).astype(int)
            frames = vr.get_batch(indices).asnumpy()
            return [Image.fromarray(f) for f in frames]
        except Exception as e:
            print(f"[Warning] Error reading video {video_path}: {e}")
            return None

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        video_id = row['videoID']
        question = row['question']
        options = row['options']
        gt_answer = row['answer']

        duration = row.get('duration', 'unknown')
        domain = row.get('domain', 'unknown')
        sub_category = row.get('sub_category', 'unknown')

        video_path = self.video_index.get(video_id, None)

        options_str = ""
        for i, opt_text in enumerate(options):
            options_str += f"{opt_text}\n"

        system_prompt = (
            "Select the best answer to the following multiple choice question based on the video. "
            "Respond with only the letter (A, B, C, or D) of the correct option."
        )

        final_prompt = (
            f"{system_prompt}\n"
            f"Question: {question}\n"
            f"Options:\n{options_str}\n"
            "The best answer is:"
        )

        return {
            "prompt": final_prompt,
            "video_path": video_path,
            "video_id": video_id,
            "gt_answer": gt_answer,

            "duration": duration,
            "domain": domain,
            "sub_category": sub_category
        }

def extract_option(text):
    text = text.strip()
    if not text:
        return "C"

    match = re.search(r'(?:Answer|答案)(?:[:\s]*)([A-D])', text, re.IGNORECASE)
    if match:
        return match.group(1).upper()

    match = re.search(r'^[\(]?\s*([A-D])[ \)\.\:]', text)
    if match:
        return match.group(1).upper()

    if len(text) == 1 and text.upper() in ['A', 'B', 'C', 'D']:
        return text.upper()

    match = re.search(r'\b([A-D])\b', text)
    if match:
        return match.group(1).upper()

    return "C"

def main():
    prepare_run(CONFIG, "videomme")
    print(f"Loading Model: {CONFIG['model_path']}...")
    model = LlavaOnevisionForConditionalGeneration.from_pretrained(
        CONFIG['model_path'],
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        device_map="auto",
        attn_implementation=CONFIG["attn_implementation"]
    )
    processor = AutoProcessor.from_pretrained(CONFIG['model_path'])

    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    model.generation_config.pad_token_id = processor.tokenizer.pad_token_id

    print(">> [Init] Inferring token length L with dummy input...")
    target_dim = model.config.text_config.hidden_size

    dummy_video = torch.zeros(1, CONFIG['num_frames'], 3, 384, 384).to(CONFIG['device'], dtype=torch.float16)

    with torch.no_grad():
        dummy_feat = model.model.get_video_features(
            pixel_values=dummy_video,
            vision_feature_layer=model.config.vision_feature_layer,
            vision_feature_select_strategy=model.config.vision_feature_select_strategy
        )

    total_tokens = dummy_feat.shape[1]
    tokens_per_frame = total_tokens // CONFIG['num_frames']
    validate_token_budget(CONFIG, tokens_per_frame)

    actual_visual_dim = dummy_feat.shape[2]
    print(f">> [Init] Total Tokens: {total_tokens}, L: {tokens_per_frame}, Dim: {actual_visual_dim}")

    print(">> [Init] Initializing Compressor Module...")

    compressor = MLPVQAutoEncoder(input_dim=actual_visual_dim,
                                  hidden_dim=CONFIG["hidden_dim"],
                                  latent_dim=CONFIG["latent_dim"],
                                  sub_dim=CONFIG["sub_dim"],
                                  n_embeddings=CONFIG["n_embeddings"],
                                  num_quantizers=CONFIG["num_quantizers"],
                                  sq_hidden_dim=CONFIG["sq_hidden_dim"]
                                  ).to(CONFIG['device'], dtype=torch.float32)

    state = torch.load(CONFIG['compressor_ckpt'], map_location='cpu', weights_only=True)
    compressor.load_state_dict(state, strict=True)
    compressor.eval()

    print(">> [Init] Initializing RecurrentMemoryPruner...")
    pruner = OTPrunerWithVQSQ(
        feature_dim=actual_visual_dim,
        num_tokens=tokens_per_frame,
        keep_ratio=CONFIG['keep_ratio'],
        compressor=compressor
    ).to(CONFIG['device'])
    pruner.eval()

    pruned_l = max(1, int(round(tokens_per_frame * CONFIG['keep_ratio'])))
    target_visual_tokens = CONFIG['num_frames'] * pruned_l + 1
    print(f">> [Pruner] Pruned L': {pruned_l}, Total Visual Tokens: {target_visual_tokens}")

    patch_llava_with_pruner(model, pruner, CONFIG['num_frames'])

    dataset = VideoMMEDataset(
        CONFIG['parquet_path'],
        CONFIG['video_root'],
        CONFIG['num_frames']
    )

    results = []

    stats = {
        'overall': {'correct': 0, 'total': 0},
        'duration': {},
        'domain': {},
        'sub_category': {}
    }

    def update_stat(dimension, key, is_correct):
        if key not in stats[dimension]:
            stats[dimension][key] = {'correct': 0, 'total': 0}
        stats[dimension][key]['total'] += 1
        if is_correct:
            stats[dimension][key]['correct'] += 1

    print(f"\n>>> Starting Evaluation on {len(dataset)} samples...")
    pbar = tqdm(range(min(len(dataset), CONFIG["limit"] or len(dataset))), desc="Evaluating")

    for i in pbar:
        sample = dataset[i]

        if sample['video_path'] is None:

            stats['overall']['total'] += 1
            for dim in ['duration', 'domain', 'sub_category']:
                update_stat(dim, sample[dim], False)

            results.append({
                "id": sample['video_id'],
                "pred": "MISSING",
                "gt": sample['gt_answer'],
                "correct": False,
                "bpp": 0.0
            })
            continue

        frames = dataset._load_frames(sample['video_path'])
        if frames is None:
            continue

        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "video"},
                    {"type": "text", "text": sample['prompt']},
                ],
            },
        ]

        text_prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)

        inputs = processor(
            text=text_prompt,
            videos=[frames],
            padding=True,
            return_tensors="pt"
        ).to(model.device)

        new_ids, new_mask = adjust_input_ids(
            inputs.input_ids,
            inputs.attention_mask,
            model.config.video_token_id,
            target_visual_tokens
        )
        inputs['input_ids'] = new_ids.to(model.device)
        inputs['attention_mask'] = new_mask.to(model.device)

        current_inference_stats['bpp'] = 0.0

        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=False,
                temperature=0.0
            )

        video_bpp = pruner.current_bpp

        output_text = processor.batch_decode(
            generated_ids[:, inputs.input_ids.shape[1]:],
            skip_special_tokens=True
        )[0]

        pred_letter = extract_option(output_text)
        gt_letter = sample['gt_answer']
        is_correct = (pred_letter == gt_letter)

        stats['overall']['total'] += 1
        if is_correct:
            stats['overall']['correct'] += 1

        update_stat('duration', sample['duration'], is_correct)
        update_stat('domain', sample['domain'], is_correct)
        update_stat('sub_category', sample['sub_category'], is_correct)

        current_acc = stats['overall']['correct'] / stats['overall']['total']
        pbar.set_postfix({"Acc": f"{current_acc:.2%}", "BPP": f"{video_bpp:.4f}"})

        results.append({
            "id": sample['video_id'],

            "duration": sample['duration'],
            "domain": sample['domain'],
            "sub_category": sample['sub_category'],
            "question": sample['prompt'].split("Question: ")[1].split("\nOptions")[0][:50] + "...",
            "pred": pred_letter,
            "gt": sample['gt_answer'],
            "correct": is_correct,
            "bpp": video_bpp
        })

    final_acc = stats['overall']['correct'] / stats['overall']['total'] if stats['overall']['total'] > 0 else 0.0
    avg_bpp = np.mean([r['bpp'] for r in results if 'bpp' in r]) if results else 0.0

    print(f"\n{'='*60}")
    print(f"Video-MME Final Report | Total: {stats['overall']['total']} | BPP: {avg_bpp:.4f}")
    print(f"Overall Accuracy: {final_acc:.2%} ({stats['overall']['correct']}/{stats['overall']['total']})")
    print(f"{'='*60}")

    def print_metric_table(name, data_dict):
        print(f"\n>>> {name} Breakdown:")
        print(f"| {'Category':<35} | {'Acc':<8} | {'Correct':<8} | {'Total':<8} |")
        print("|" + "-"*37 + "|" + "-"*10 + "|" + "-"*10 + "|" + "-"*10 + "|")
        for key in sorted(data_dict.keys()):
            info = data_dict[key]
            acc = info['correct'] / info['total'] if info['total'] > 0 else 0
            print(f"| {key:<35} | {acc:<8.2%} | {info['correct']:<8} | {info['total']:<8} |")
        print("-" * 69)

    print_metric_table("Duration", stats['duration'])
    print_metric_table("Domain", stats['domain'])
    print_metric_table("Sub-Category", stats['sub_category'])

    output_file = os.path.join(CONFIG['save_dir'], "videomme_results.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump({
            "config": CONFIG,
            "overall_accuracy": final_acc,
            "average_bpp": avg_bpp,
            "stats": stats,
            "details": results
        }, f, indent=2, ensure_ascii=False)

    print(f"Results saved to {output_file}")

if __name__ == "__main__":
    main()
