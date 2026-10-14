r"""Run StepRefine (or the matched baseline) on an image-question dataset.

Example:
    python run.py --backbone llada-v --model-path /path/to/LLaDA-V \
        --upstream-path ../LLaDA-V/train --vision-tower /path/to/siglip2-so400m-patch14-384 \
        --data examples/demo.json --output outputs/demo_steprefine.jsonl
"""
import argparse
from dataclasses import asdict, fields, replace
import hashlib
import json
import os
import random
import time

import torch

from steprefine import StepRefineConfig, load_model
from steprefine.backbones import ADAPTERS


def load_samples(path, image_root=None):
    """JSONL or JSON array; image paths are relative to `image_root` (default: the data file's folder)."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if text.lstrip().startswith("["):
        samples = json.loads(text)
    else:
        samples = [json.loads(line) for line in text.splitlines() if line.strip()]
    root = image_root or os.path.dirname(os.path.abspath(path))
    for index, sample in enumerate(samples):
        sample.setdefault("id", index)
        sample["index"] = index
        sample["image"] = os.path.join(root, sample["image"])
    if len({str(s["id"]) for s in samples}) != len(samples):
        raise ValueError("sample ids must be unique")
    return samples


def fingerprint(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def sample_fingerprint(sample):
    """Changes whenever a field of the sample or the bytes of its image change."""
    with open(sample["image"], "rb") as f:
        image = hashlib.sha256(f.read()).hexdigest()
    return fingerprint({key: value for key, value in sample.items() if key != "image"}, image)


def build_prompt(sample):
    """The question followed by the options, e.g. "(A) Red". The gold answer is never used."""
    prompt = sample["question"].replace("<image 1>", "").replace("<image>", "").strip()
    options = sample.get("options")
    if isinstance(options, list):
        options = "\n".join(f"({chr(65 + i)}) {option}" for i, option in enumerate(options))
    elif isinstance(options, dict):
        options = "\n".join(f"({key}) {option}" for key, option in options.items())
    elif isinstance(options, str):
        options = options.strip()
    return prompt + "\n" + options if options else prompt


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backbone", required=True, choices=list(ADAPTERS))
    parser.add_argument("--model-path", required=True, help="checkpoint directory or Hugging Face model ID")
    parser.add_argument("--upstream-path", help="source code of the backbone (see README)")
    parser.add_argument("--vision-tower", help="vision encoder override (LLaDA-V, LaViDa)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--data", required=True, help="JSONL or JSON array of samples")
    parser.add_argument("--image-root", help="folder for relative image paths")
    parser.add_argument("--output", required=True,
                        help="predictions JSONL; a rerun with the same settings and inputs skips finished samples")
    parser.add_argument("--method", choices=["steprefine", "baseline"], default="steprefine",
                        help="baseline = same decoding with refinement disabled")
    parser.add_argument("--gen-length", type=int, default=256)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20260320, help="sample i uses seed + i")
    parser.add_argument("--limit", type=int, help="only run the first N samples")
    group = parser.add_argument_group("StepRefine hyperparameters")
    for field in fields(StepRefineConfig):
        group.add_argument("--" + field.name.replace("_", "-"), type=type(field.default), default=field.default)
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    try:
        config = StepRefineConfig(**{field.name: getattr(args, field.name) for field in fields(StepRefineConfig)})
    except ValueError as error:
        parser.error(str(error))
    if args.method == "baseline":
        config = replace(config, max_refines=0)

    # Resume only from results produced with the same settings and the same inputs.
    path = lambda p: os.path.abspath(p) if p and os.path.exists(p) else p  # noqa: E731
    run_key = fingerprint(args.backbone, path(args.model_path), path(args.upstream_path), path(args.vision_tower),
                          args.method, args.gen_length, args.steps, args.temperature, args.seed, asdict(config))
    samples = load_samples(args.data, args.image_root)[:args.limit]
    sample_keys = {str(s["id"]): sample_fingerprint(s) for s in samples}
    done = set()
    if os.path.exists(args.output):
        with open(args.output, encoding="utf-8") as f:
            for record in (json.loads(line) for line in f if line.strip()):
                sample_id = str(record["id"])
                changed_input = sample_id in sample_keys and record.get("sample_key") != sample_keys[sample_id]
                if record.get("run_key") != run_key or changed_input:
                    parser.error(f"{args.output} has results from other settings or inputs "
                                 f"(id={sample_id}); use a new --output")
                done.add(sample_id)
    todo = [s for s in samples if str(s["id"]) not in done]
    print(f"{args.method}: {len(samples)} samples, {len(todo)} to run -> {args.output}")
    if not todo:
        return

    model = load_model(args.backbone, args.model_path, args.upstream_path, args.vision_tower, args.device)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "a", encoding="utf-8") as out:
        for i, sample in enumerate(todo, 1):
            seed = args.seed + sample["index"]
            random.seed(seed)
            torch.manual_seed(seed)
            prompt = build_prompt(sample)
            start, calls = time.perf_counter(), model.forward_calls
            prediction, events = model.answer(sample["image"], prompt, gen_length=args.gen_length,
                                              steps=args.steps, temperature=args.temperature, config=config)
            record = {**sample, "prompt": prompt, "prediction": prediction, "backbone": args.backbone,
                      "method": args.method, "seed": seed, "refine_events": events,
                      "run_key": run_key, "sample_key": sample_keys[str(sample["id"])],
                      "forward_calls": model.forward_calls - calls,
                      "elapsed_seconds": time.perf_counter() - start}
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(f"[{i}/{len(todo)}] id={sample['id']} refinements={len(events)} "
                  f"forwards={record['forward_calls']}: {prediction!r}")


if __name__ == "__main__":
    main()
