"""Resolve every runtime path against one user-selected absolute root."""
import argparse
import json
import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
PATH_KEYS = ("model_path", "compressor_ckpt", "json_root", "video_root",
             "parquet_path", "json_path", "qa_type_path", "save_dir")


def defaults(dataset):
    with (PACKAGE_ROOT / "configs" / f"{dataset}.json").open() as handle:
        return json.load(handle)


def absolute_root(value):
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise argparse.ArgumentTypeError("--root must be an absolute path")
    return path.resolve()


def configure(dataset):
    config = defaults(dataset)
    parser = argparse.ArgumentParser(description=f"LLaVA-OneVision VTC evaluation: {dataset}")
    parser.add_argument("--root", type=absolute_root,
                        default=os.environ.get("VTC_ROOT", str(PACKAGE_ROOT)),
                        help="absolute runtime root; defaults to this release directory")
    for key in PATH_KEYS:
        if key in config:
            parser.add_argument("--" + key.replace("_", "-"), default=config[key],
                                help="path relative to --root, or an absolute external path")
    for key in ("num_frames", "segment_size", "delta", "prefix_num", "real_num_quantizers"):
        parser.add_argument("--" + key.replace("_", "-"), type=int, default=config[key])
    for key in ("keep_ratio", "gamma_vq", "epsilon", "outlier_alpha", "norm"):
        parser.add_argument("--" + key.replace("_", "-"), type=float, default=config[key])
    parser.add_argument("--attn-implementation", choices=("flash_attention_2", "sdpa", "eager"),
                        default=config["attn_implementation"])
    parser.add_argument("--limit", type=int, help="smoke run: at most N questions per task")
    parser.add_argument("--check-only", action="store_true", help="check input paths without loading models")
    args = vars(parser.parse_args())
    check_only = args.pop("check_only")
    config.update(args)
    config["root"] = str(config["root"])
    for key in PATH_KEYS:
        if key in config:
            config[key] = str((Path(config["root"]) / Path(config[key]).expanduser()).resolve())
    if not 0 < config["keep_ratio"] <= 1:
        parser.error("--keep-ratio must be in (0, 1]")
    if config["num_frames"] < 1 or config["segment_size"] < 1:
        parser.error("frame and segment counts must be positive")
    if config["num_frames"] % config["segment_size"]:
        parser.error("--num-frames must be divisible by --segment-size to preserve token counts")
    if config["delta"] < 0 or config["prefix_num"] < 0:
        parser.error("--delta and --prefix-num must be nonnegative")
    if not 1 <= config["real_num_quantizers"] <= config["num_quantizers"]:
        parser.error("invalid number of active quantizers")
    if config["limit"] is not None and config["limit"] < 1:
        parser.error("--limit must be positive")
    if check_only:
        validate_inputs(config, dataset)
        print(json.dumps(config, indent=2))
        print("Input paths OK; model inference was not run.")
        raise SystemExit(0)
    return config


def validate_inputs(config, dataset):
    for key in PATH_KEYS:
        if key not in config or key == "save_dir":
            continue
        path = Path(config[key])
        is_directory = key in ("model_path", "json_root", "video_root")
        if not (path.is_dir() if is_directory else path.is_file()):
            raise FileNotFoundError(f"Missing {key}: {path}")
    for filename in ("config.json", "preprocessor_config.json"):
        if not (Path(config["model_path"]) / filename).is_file():
            raise FileNotFoundError(f"Incomplete VLM snapshot: missing {filename}")
    if dataset in ("mvbench", "tvbench"):
        import ast
        tree = ast.parse((PACKAGE_ROOT / "eval" / f"eval_llava_{dataset}.py").read_text())
        tasks = next(ast.literal_eval(node.value) for node in tree.body
                     if isinstance(node, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == "TASK_LIST" for t in node.targets))
        for task in tasks:
            path = Path(config["json_root"]) / f"{task}.json"
            if not path.is_file():
                raise FileNotFoundError(path)


def prepare_run(config, dataset):
    validate_inputs(config, dataset)
    Path(config["save_dir"]).mkdir(parents=True, exist_ok=True)
    with (Path(config["save_dir"]) / "config.json").open("w") as handle:
        json.dump(config, handle, indent=2)


def validate_token_budget(config, tokens_per_frame):
    base = max(1, int(round(tokens_per_frame * config["keep_ratio"])))
    if base - config["delta"] < 1:
        raise ValueError("--delta is too large for the non-head-frame token budget")
    if base + (config["segment_size"] - 1) * config["delta"] > tokens_per_frame:
        raise ValueError("Head-frame token budget exceeds the available tokens; reduce --delta")
