# VTC

Code for **Importance-Distortion Optimized Video Token Codec for Efficient Video MLLMs** (AAAI 2027).

[Project Page](https://carefreesun.github.io/VTC_AAAI_2027/)

## Installation

```bash
export ROOT=/absolute/path/to/release_llava_ov

conda create -n vtc python=3.10 -y
conda activate vtc
pip install -r "$ROOT/requirements.txt"
pip install packaging ninja wheel
pip install flash-attn==2.7.4.post1 --no-build-isolation
```

## Model Weights

Download [LLaVA-OneVision-7B](https://huggingface.co/llava-hf/llava-onevision-qwen2-7b-ov-hf):

```bash
huggingface-cli download llava-hf/llava-onevision-qwen2-7b-ov-hf \
  --local-dir "$ROOT/weights/llava-onevision-qwen2-7b-ov-hf"
```

The VQ checkpoint is provided at `weights/vq_compressor.pth`.

## Data Preparation

Download the benchmarks from their official sources:

- [MVBench](https://huggingface.co/datasets/OpenGVLab/MVBench)
- [Video-MME](https://huggingface.co/datasets/lmms-eval/Video-MME)
- [TUMTraf-QA](https://innovation-mobility.com/en/project-providentia/a9-dataset/): TUMTraf VideoQA, Release 6.
- [TVBench](https://huggingface.co/datasets/FunAILab/TVBench)

For **MVBench**, place the task annotations in `data/mvbench_raw/json/` and extract the video archives into `data/mvbench_raw/`, preserving their source dataset subdirectories. Download the required NTU RGB+D videos using `MVBench_videos_ntu.txt` and place them in `data/mvbench_raw/nturgbd/`. Then run:

```bash
python "$ROOT/scripts/prepare_mvbench.py" --root "$ROOT"
```

For **Video-MME**, extract the video archives into `data/videomme/videos/data/`. For **TUMTraf-QA**, use the validation/test annotations and `QA_type.json` supplied with the dataset. For **TVBench**, keep videos under their task directories and place its NTU RGB+D action-antonym subset in `video/action_antonym/`. NTU RGB+D subsets are available from the [official website](https://rose1.ntu.edu.sg/dataset/actionRecognition/).

Organize the prepared data as follows:

```text
data/
├── mvbench/
│   ├── json/
│   └── merged_videos/
├── videomme/
│   ├── videomme/test-00000-of-00001.parquet
│   └── videos/data/
├── tumtrafqa/
│   ├── TUMTraf_ViedeoQAs_valtest.json
│   ├── QA_type.json
│   └── raw_videos/
└── tvbench/
    ├── json/
    └── video/<task_name>/
```

## Evaluation

```bash
CUDA_VISIBLE_DEVICES=0 python "$ROOT/eval/eval_llava_mvbench.py" --root "$ROOT"
CUDA_VISIBLE_DEVICES=0 python "$ROOT/eval/eval_llava_videomme.py" --root "$ROOT"
CUDA_VISIBLE_DEVICES=0 python "$ROOT/eval/eval_llava_tumtrafqa.py" --root "$ROOT"
CUDA_VISIBLE_DEVICES=0 python "$ROOT/eval/eval_llava_tvbench.py" --root "$ROOT"
```

Settings are provided in `configs/<benchmark>.json` and can be overridden from the command line:

```bash
python "$ROOT/eval/eval_llava_mvbench.py" --root "$ROOT" \
  --keep-ratio 0.15 --delta 3 --gamma-vq 0.2 \
  --save-dir results/mvbench_keep015
```

Paths are relative to `--root`; absolute paths to existing data and weights are also supported. Results are saved to `results/<benchmark>/` by default. See `--help` for available options.
