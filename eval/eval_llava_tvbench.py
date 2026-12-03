from pathlib import Path
import sys

# Resolve bundled code from this file, independently of the working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vtc.config import configure, defaults, prepare_run, validate_token_budget

CONFIG = configure("tvbench") if __name__ == "__main__" else defaults("tvbench")

import os
import json
import torch
import re
import math
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from decord import VideoReader, cpu
from transformers import LlavaOnevisionForConditionalGeneration, AutoProcessor
import types

from vtc.pruner import OTPrunerWithVQSQ, MLPVQAutoEncoder

import warnings
warnings.filterwarnings("ignore", message="Plan failed with a cudnnException")

TASK_LIST = [
    "action_antonym", "action_sequence",
    "unexpected_action", "object_shuffle",
    "moving_direction", "action_localization", "scene_transition", "action_count",
    "egocentric_sequence", "object_count",
]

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
                                    norm=CONFIG["norm"],
                                    prefix_keep_tokens=CONFIG["prefix_num"],
                                    use_sq=CONFIG["use_sq"],
                                    use_compressor=CONFIG["use_compressor"],
                                    gamma_vq=CONFIG["gamma_vq"],
                                    )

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

    indices =[i for i, x in enumerate(ids) if x == real_video_token_id]
    if not indices: return input_ids, attention_mask
    start_idx, end_idx = indices[0], indices[-1]

    new_ids = ids[:start_idx] + [real_video_token_id] * target_count + ids[end_idx+1:]
    new_mask = mask[:start_idx] + [1] * target_count + mask[end_idx+1:]

    return torch.tensor([new_ids], dtype=torch.long), torch.tensor([new_mask], dtype=torch.long)

class MVBenchTaskDataset:

    def __init__(self, task_name, json_root, video_root, num_frames=16):
        self.task_name = task_name
        json_path = os.path.join(json_root, f"{task_name}.json")
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"Task JSON not found: {json_path}")
        with open(json_path, 'r') as f:
            self.data = json.load(f)
        self.video_root = os.path.join(video_root, task_name)
        self.num_frames = num_frames

    def __len__(self):
        return len(self.data)

    def load_video(self, video_rel_path, bound):
        video_path = os.path.join(self.video_root, video_rel_path)
        if not os.path.exists(video_path):
             for ext in['.mp4', '.avi', '.webm', '.mkv']:
                if os.path.exists(video_path + ext):
                    video_path += ext; break
        if not os.path.exists(video_path):
            filename = os.path.basename(video_rel_path)
            name_no_ext = os.path.splitext(filename)[0]
            candidates =[os.path.join(self.video_root, filename), os.path.join(self.video_root, name_no_ext)]
            found = False
            for cand in candidates:
                if os.path.exists(cand): video_path = cand; found = True; break
                if os.path.isdir(cand): video_path = cand; found = True; break
                for ext in ['.mp4', '.avi', '.webm', '.mkv']:
                    if os.path.exists(cand + ext): video_path = cand + ext; found = True; break
                if found: break

        if not os.path.exists(video_path): return None

        if os.path.isdir(video_path): return self._load_frames_from_dir(video_path, bound)
        else: return self._load_frames_from_video(video_path, bound)

    def _load_frames_from_dir(self, frame_folder, bound):
        image_files =[]
        try:
            for f in os.listdir(frame_folder):
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    image_files.append(os.path.join(frame_folder, f))
        except: return None
        if not image_files: return None
        def extract_number(filename):
            numbers = re.findall(r'\d+', os.path.basename(filename))
            return int(numbers[0]) if numbers else 0
        image_files.sort(key=extract_number)

        if bound:
            fps = 3.0
            start_frame = max(0, int(bound[0] * fps))
            end_frame = min(len(image_files) - 1, int(bound[1] * fps))
            if end_frame <= start_frame: end_frame = len(image_files) - 1
        else:
            start_frame, end_frame = 0, len(image_files) - 1

        indices = np.linspace(start_frame, end_frame, self.num_frames).astype(int)
        frames =[]
        for idx in indices:
            if idx < len(image_files):
                try: frames.append(Image.open(image_files[idx]).convert('RGB'))
                except: frames.append(Image.new('RGB', (336, 336), (128, 128, 128)))
            else: frames.append(frames[-1].copy() if frames else Image.new('RGB', (336, 336), (128, 128, 128)))
        return frames

    def _load_frames_from_video(self, video_path, bound):
        try:
            vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
            total_frames = len(vr)
            fps = vr.get_avg_fps()
            if bound:
                start_frame = max(0, int(bound[0] * fps))
                end_frame = min(total_frames - 1, int(bound[1] * fps))
            else:
                start_frame, end_frame = 0, total_frames - 1
            if end_frame <= start_frame: end_frame = total_frames - 1
            indices = np.linspace(start_frame, end_frame, self.num_frames).astype(int)
            frames = vr.get_batch(indices).asnumpy()
            return [Image.fromarray(f) for f in frames]
        except: return None

    def __getitem__(self, idx):
        item = self.data[idx]
        candidates = item['candidates']
        gt_letter = "C"
        for i, cand in enumerate(candidates):
            if cand == item['answer']: gt_letter = chr(65 + i); break
        options_str = ""
        for i, cand in enumerate(candidates): options_str += f"({chr(65+i)}) {cand}\n"
        system_prompt = (
            "Carefully watch the video and pay attention to the cause and sequence of events, "
            "the detail and movement of objects, and the action and pose of persons. "
            "Based on your observations, select the best option that accurately addresses the question.\n"
        )
        final_prompt = (
            f"{system_prompt}\n"
            f"Question: {item['question']}\n"
            f"Options:\n{options_str}\n"
            "Only give the best option.\n"
            "Best option: ("
        )
        return {"prompt": final_prompt, "video_rel_path": item['video'], "bound": (item['start'], item['end']) if 'start' in item else None, "gt_letter": gt_letter}

def extract_option(text):
    match = re.search(r'([A-E])', text.strip().replace(')', ''), re.IGNORECASE)
    return match.group(1).upper() if match else "C"

def main():
    prepare_run(CONFIG, "tvbench")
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
    print(f">>[Pruner] Pruned L': {pruned_l}, Total Pruned Tokens: {target_visual_tokens}")

    patch_llava_with_pruner(model, pruner, CONFIG['num_frames'])

    final_scores = {}

    global_correct = 0
    global_total = 0
    global_bpp_sum = 0.0

    print(f"Starting Evaluation on {len(TASK_LIST)} tasks...")

    for task_name in TASK_LIST:
        print(f"\n>>> Running Task: {task_name}")
        try:
            dataset = MVBenchTaskDataset(task_name, CONFIG['json_root'], CONFIG['video_root'], CONFIG['num_frames'])
        except Exception as e:
            print(f"Skipping {task_name}: {e}")
            continue

        correct, total = 0, 0
        task_bpp_sum = 0.0
        task_results =[]

        pbar = tqdm(range(min(len(dataset), CONFIG["limit"] or len(dataset))), desc=f"Evaluating {task_name}")

        for i in pbar:
            sample = dataset[i]
            frames = dataset.load_video(sample['video_rel_path'], sample['bound'])
            if frames is None: continue

            conversation =[{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": sample['prompt']}]}]
            text_prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)

            inputs = processor(text=text_prompt, videos=[frames], padding=True, return_tensors="pt").to(model.device)

            new_ids, new_mask = adjust_input_ids(
                inputs.input_ids,
                inputs.attention_mask,
                model.config.video_token_id,
                target_visual_tokens
            )
            inputs['input_ids'] = new_ids.to(model.device)
            inputs['attention_mask'] = new_mask.to(model.device)

            with torch.no_grad():
                generated_ids = model.generate(**inputs, max_new_tokens=16)

            current_bpp = pruner.current_bpp
            task_bpp_sum += current_bpp

            output_text = processor.batch_decode(generated_ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
            pred = extract_option(output_text)

            if pred == sample['gt_letter']: correct += 1
            total += 1

            task_results.append({
                "id": i,
                "pred": pred,
                "gt": sample['gt_letter'],
                "bpp": current_bpp,
                "raw": output_text
            })

            pbar.set_postfix({"Acc": f"{correct/total*100:.2f}%",
                              "BPP": f"{task_bpp_sum/total:.4f}"})

        acc = (correct / total * 100) if total > 0 else 0.0
        avg_bpp = (task_bpp_sum / total) if total > 0 else 0.0

        global_correct += correct
        global_total += total
        global_bpp_sum += task_bpp_sum

        final_scores[task_name] = {"acc": acc, "bpp": avg_bpp, "total": total}

        print(f"Task: {task_name} | Accuracy: {acc:.2f}% | Avg BPP: {avg_bpp:.4f} | Samples: {total}")

        with open(os.path.join(CONFIG['save_dir'], f"{task_name}.json"), 'w') as f:
            json.dump(task_results, f, indent=2)

    print("\n" + "="*60)
    print("TVBench Prune + Compression Leaderboard")
    print("="*60)

    summary_data = []
    for t in final_scores.keys():
        summary_data.append({
            "Task": t,
            "Samples": final_scores[t]["total"],
            "Accuracy": final_scores[t]["acc"],
            "Avg_BPP": final_scores[t]["bpp"]
        })
    df = pd.DataFrame(summary_data)

    if len(df) > 0:

        overall_acc = (global_correct / global_total * 100) if global_total > 0 else 0.0
        overall_bpp = (global_bpp_sum / global_total) if global_total > 0 else 0.0

        print(df.to_string(index=False))
        print("-" * 60)
        print(f"Overall Accuracy: {overall_acc:.2f}% | Overall BPP: {overall_bpp:.4f} | Total Samples: {global_total}")
        print("="*60)

        avg_row = pd.DataFrame([{
            "Task": "OVERALL_AVERAGE",
            "Samples": global_total,
            "Accuracy": overall_acc,
            "Avg_BPP": overall_bpp
        }])
        df = pd.concat([df, avg_row], ignore_index=True)

    df.to_csv(os.path.join(CONFIG['save_dir'], "final_summary.csv"), index=False)

if __name__ == "__main__":
    import random
    from transformers import set_seed
    SEED = 42
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED); set_seed(SEED)
    main()
