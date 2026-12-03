"""Copy official MVBench media into an unambiguous, evaluator-ready layout."""
import argparse
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vtc.config import PACKAGE_ROOT, absolute_root

SOURCES = {
    "action_sequence": "star", "action_prediction": "star",
    "action_antonym": "ssv2", "fine_grained_action": "moments",
    "unexpected_action": "funqa", "object_existence": "clevrer",
    "object_interaction": "star", "object_shuffle": "perception",
    "moving_direction": "clevrer", "action_localization": "sta",
    "scene_transition": "scene_qa", "action_count": "perception",
    "moving_count": "clevrer", "moving_attribute": "clevrer",
    "state_change": "perception", "fine_grained_pose": "ntu",
    "character_order": "perception", "egocentric_navigation": "vlnqa",
    "episodic_reasoning": "tvqa", "counterfactual_inference": "clevrer",
}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".webm", ".mkv", ".mov"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def media_index(source):
    import os
    index = {}
    for directory, dirs, files in os.walk(source):
        folder = Path(directory)
        if any(Path(name).suffix.lower() in IMAGE_EXTENSIONS for name in files):
            index.setdefault(folder.name, []).append(folder)
            dirs[:] = []
        for name in files:
            if Path(name).suffix.lower() in VIDEO_EXTENSIONS:
                index.setdefault(name, []).append(folder / name)
    return index


def resolve_media(index, source, video, namespace):
    rel = Path(video)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Annotation contains a non-relative path: {video}")
    candidates = list(index.get(rel.name, []))
    if not rel.suffix:
        for ext in sorted(VIDEO_EXTENSIONS):
            candidates.extend(index.get(rel.name + ext, []))
    # Several source datasets reuse names such as video_123.mp4.
    def matches(part):
        part = part.lower()
        return (part == namespace or part.startswith(namespace + "_")
                or (namespace == "ntu" and part.startswith("nturgbd")))

    candidates = [p for p in candidates if any(
        matches(part) for part in p.relative_to(source).parts[:-1])]
    exact = [p for p in candidates if p.as_posix().endswith("/" + video)]
    if exact:
        candidates = exact
    candidates = sorted(set(candidates))
    if len(candidates) != 1:
        raise ValueError(f"Expected one source for {video} ({namespace}), found {candidates}. "
                         "Check extracted archives and the required NTU RGB+D subset.")
    return candidates[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=absolute_root, default=PACKAGE_ROOT)
    parser.add_argument("--source", default="data/mvbench_raw",
                        help="official extracted media tree, relative to --root or absolute")
    parser.add_argument("--json-root", default="data/mvbench_raw/json")
    parser.add_argument("--output", default="data/mvbench")
    parser.add_argument("--check-only", action="store_true", help="resolve every sample without copying media")
    args = parser.parse_args()
    source = (args.root / args.source).resolve()
    json_root = (args.root / args.json_root).resolve()
    output = (args.root / args.output).resolve()
    if source == output or source in output.parents:
        parser.error("--output must be outside --source")
    if output.exists() and not args.check_only:
        parser.error("--output already exists; select a new output to avoid stale media")
    index = media_index(source)
    prepared = {}
    copies = {}
    # Resolve every sample before writing output. Fail on missing/ambiguous sources.
    for task, namespace in SOURCES.items():
        rows = json.loads((json_root / f"{task}.json").read_text())
        for row in rows:
            src = resolve_media(index, source, row["video"], namespace)
            relative = src.relative_to(source)
            row["video"] = relative.as_posix()
            copies[src] = output / "merged_videos" / relative
        prepared[task] = rows
    if args.check_only:
        print(f"Resolved {sum(map(len, prepared.values()))} questions to {len(copies)} media entries")
        return
    for src, dest in copies.items():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dest)
        else:
            shutil.copy2(src, dest)
    (output / "json").mkdir(parents=True)
    for task, rows in prepared.items():
        (output / "json" / f"{task}.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(f"Prepared {sum(map(len, prepared.values()))} questions and {len(copies)} media entries in {output}")


if __name__ == "__main__":
    main()
