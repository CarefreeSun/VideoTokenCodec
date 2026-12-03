from pathlib import Path
import sys

# Resolve bundled code from this file, independently of the working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vtc.config import configure, defaults, prepare_run, validate_token_budget

CONFIG = configure("tumtrafqa") if __name__ == "__main__" else defaults("tumtrafqa")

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
import types
import math

from vtc.pruner import OTPrunerWithVQSQ, MLPVQAutoEncoder

import warnings
warnings.filterwarnings("ignore")

current_inference_stats = {"bpp": 0.0, "total_bits": 0.0, "num_pixels": 0}

def load_qa_metadata(qa_type_path):
    with open(qa_type_path, 'r') as f:
        data = json.load(f)

    valid_subtypes = set(data.get("acc_match_metrics", []))

    subtype_to_category = {}
    if "class_merge" in data:
        for main_cat, sub_list in data["class_merge"].items():
            for sub in sub_list:
                subtype_to_category[sub] = main_cat

    return valid_subtypes, subtype_to_category

def patch_llava_with_pruner(llava_model, pruner_model, num_frames):
    print(">> [Patch] Injecting (Pruner -> Compressor) logic into get_video_features...")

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

            raise ValueError(f"Total tokens {Total_L} not divisible by num_frames {num_frames}")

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
                                    norm=CONFIG["norm"],
                                    prefix_keep_tokens=CONFIG["prefix_num"],
                                    use_compressor=CONFIG["use_compressor"],
                                    gamma_vq=CONFIG["gamma_vq"],
                                    use_sq=CONFIG["use_sq"],
                                    )

        current_inference_stats['bpp'] = pruner_model.current_bpp

        return pruned_features.to(dtype=dtype_orig)

    llava_model.model.get_video_features = types.MethodType(get_video_features_patched, llava_model.model)
    print(">> [Patch] Success.")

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

class NewBenchmarkDataset:
    def __init__(self, json_path, qa_type_path, video_root, num_frames=32):
        self.video_root = video_root
        self.num_frames = num_frames

        self.valid_subtypes, self.subtype_to_category = load_qa_metadata(qa_type_path)

        print(f"Loading annotations from: {json_path}")
        with open(json_path, 'r') as f:
            raw_data = json.load(f)

        self.data_list = [item for item in raw_data if item['type'] in self.valid_subtypes]
        print(f"Filtered {len(self.data_list)} samples (acc_match_metrics only).")

        print(f"Building video index from {video_root}...")
        self.video_index = self._build_video_index(video_root)

    def _build_video_index(self, root_path):

        video_map = {}
        valid_exts = {'.mp4', '.mkv', '.webm', '.avi'}
        for root, _, files in os.walk(root_path):
            for file in files:
                ext = os.path.splitext(file)[1].lower()
                if ext in valid_exts:

                    key = file
                    video_map[key] = os.path.join(root, file)
        return video_map

    def _load_frames(self, video_path):

        try:
            vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
            total_frames = len(vr)
            safe_end = max(0, total_frames - 10) if total_frames > 20 else total_frames - 1
            indices = np.linspace(0, safe_end, self.num_frames).astype(int)
            frames = vr.get_batch(indices).asnumpy()
            return [Image.fromarray(f) for f in frames]
        except Exception as e:
            print(f"[Warning] Error reading video {video_path}: {e}")
            return None

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        item = self.data_list[idx]

        video_filename = item['video']

        video_path = self.video_index.get(video_filename, self.video_index.get(os.path.splitext(video_filename)[0]))

        conversations = item['conversations']

        question_text = conversations[0]['value'].replace('<image>', '').strip()
        gt_answer = conversations[1]['value'].strip()

        is_binary = gt_answer.lower().startswith(('yes', 'no'))

        system_prompt = "As an AI assistant, you should watch and learn from the video."

        if is_binary:

            final_prompt = (
                f"{system_prompt}\n"
                f"Question: {question_text}\n"
                "Answer Yes or No.\n"
                "Answer:"
            )
            q_type_label = "Binary"
        else:

            final_prompt = (
                f"{system_prompt}\n"
                f"Question: {question_text}\n"
                "Select the best option.\n"
                "Answer:"
            )
            q_type_label = "MCQ"

        category = self.subtype_to_category.get(item['type'], item['type'])

        return {
            "prompt": final_prompt,
            "video_path": video_path,
            "video_id": item['id'],
            "gt_answer": gt_answer,
            "category": category,
            "q_type": q_type_label
        }

def check_correctness(model_output, gt_answer, q_type):
    model_output = model_output.strip().lower()
    gt_answer = gt_answer.strip().lower()

    if q_type == "Binary":

        pred_yes = model_output.startswith("yes")
        pred_no = model_output.startswith("no")
        gt_yes = gt_answer.startswith("yes")
        gt_no = gt_answer.startswith("no")

        if gt_yes:
            return pred_yes
        if gt_no:
            return pred_no
        return False

    else:

        gt_match = re.search(r'^([a-z])', gt_answer)
        gt_letter = gt_match.group(1) if gt_match else gt_answer[0]

        pred_match = re.search(r'answer:\s*([a-z])', model_output)
        if not pred_match:
            pred_match = re.search(r'^([a-z])[\s\.]', model_output)
        if not pred_match:
            pred_match = re.search(r'^([a-z])$', model_output)

        if pred_match:
            pred_letter = pred_match.group(1)
            return pred_letter == gt_letter

        return False

def main():
    prepare_run(CONFIG, "tumtrafqa")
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
    print(f">> [Init] Total Tokens: {total_tokens}, L: {tokens_per_frame}")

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
    print(f">>[Pruner] Pruned L': {pruned_l}, Total Pruned Tokens: {target_visual_tokens}")

    patch_llava_with_pruner(model, pruner, CONFIG['num_frames'])

    dataset = NewBenchmarkDataset(
        CONFIG['json_path'],
        CONFIG['qa_type_path'],
        CONFIG['video_root'],
        CONFIG['num_frames']
    )

    results = []
    category_stats = defaultdict(lambda: {'correct': 0, 'total': 0})
    correct_count = 0
    total_count = 0

    print(f"\n>>> Starting Evaluation on {len(dataset)} samples...")
    pbar = tqdm(range(min(len(dataset), CONFIG["limit"] or len(dataset))), desc="Evaluating")

    for i in pbar:
        sample = dataset[i]

        if sample['video_path'] is None:

            results.append({
                "id": sample['video_id'],
                "category": sample['category'],
                "pred": "MISSING_VIDEO",
                "gt": sample['gt_answer'],
                "correct": False
            })
            continue

        category = sample['category']

        frames = dataset._load_frames(sample['video_path'])
        if frames is None: continue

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

        video_bpp = current_inference_stats['bpp']

        output_text = processor.batch_decode(
            generated_ids[:, inputs.input_ids.shape[1]:],
            skip_special_tokens=True
        )[0]

        is_correct = check_correctness(output_text, sample['gt_answer'], sample['q_type'])

        if is_correct:
            correct_count += 1
        total_count += 1

        category_stats[category]['total'] += 1
        if is_correct:
            category_stats[category]['correct'] += 1

        pbar.set_postfix({"Acc": f"{correct_count/total_count:.2%}",
                          "BPP": f"{video_bpp:.4f}"})

        results.append({
            "id": sample['video_id'],
            "category": category,
            "q_type": sample['q_type'],
            "prompt": sample['prompt'],
            "pred": output_text,
            "gt": sample['gt_answer'],
            "correct": is_correct,
            "bpp": video_bpp
        })

    final_acc = correct_count / total_count if total_count > 0 else 0.0

    cat_results_list = []
    for cat, stats in category_stats.items():
        acc = stats['correct'] / stats['total'] if stats['total'] > 0 else 0.0
        cat_results_list.append({
            "Category": cat,
            "Accuracy": acc,
            "Correct": stats['correct'],
            "Total": stats['total']
        })

    df_cat = pd.DataFrame(cat_results_list)

    if not df_cat.empty:
        df_cat = df_cat.sort_values(by="Category")

    print(f"\n{'='*60}")
    print("TUMTraf-QA Category-wise Leaderboard")
    print(f"{'='*60}")
    print(df_cat.to_string(index=False, formatters={'Accuracy': '{:.2%}'.format}))

    avg_bpp = np.mean([r['bpp'] for r in results if 'bpp' in r]) if results else 0.0
    print("-" * 60)
    print(f"Overall Accuracy: {final_acc:.2%} | Avg BPP: {avg_bpp:.4f}")
    print(f"{'='*60}")

    output_file = os.path.join(CONFIG['save_dir'], "tumtrafqa_results.json")

    category_summary = {row['Category']: row['Accuracy'] for _, row in df_cat.iterrows()} if not df_cat.empty else {}

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump({
            "config": CONFIG,
            "overall_accuracy": final_acc,
            "category_accuracy": category_summary,
            "details": results
        }, f, indent=2, ensure_ascii=False)

    print(f"Results saved to {output_file}")

    csv_file = os.path.join(CONFIG['save_dir'], "category_summary.csv")
    df_cat.to_csv(csv_file, index=False)
    print(f"Category summary saved to {csv_file}")

if __name__ == "__main__":
    main()
