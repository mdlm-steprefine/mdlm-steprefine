"""One-click LLaDA-V demo: run StepRefine on the questions in examples/demo.json.

    python examples/demo.py

Paths default to the layout in the README; override them with --model-path,
--upstream-path and --vision-tower.
"""
import argparse
import json
import os
import random
import re
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from run import build_prompt, load_samples  # noqa: E402
from steprefine import StepRefineConfig, load_model  # noqa: E402

PADDING = "\u200b\u200c\u200d\u200e\u200f\u2060\ufeff"  # invisible characters the model writes after its answer


def final_line(text):
    """Last non-empty line of the answer, ignoring the invisible padding after it."""
    text = re.split(f"[{PADDING}]", text.lstrip(PADDING))[0]
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else ""


def is_correct(prediction, answer):
    """Checks an option letter (e.g. "A.") or yes/no on the last line of the answer."""
    line, answer = final_line(prediction), answer.strip("() ").lower()
    if answer in ("yes", "no"):
        match = re.search(r"\b(yes|no)\b", line.lower())
    else:
        match = re.fullmatch(r"\(?([a-l])\)?[.!]?", line.lower())
    return match is not None and match.group(1) == answer


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-path", default=os.path.join(ROOT, "checkpoints/LLaDA-V"))
    parser.add_argument("--upstream-path", default=os.path.join(ROOT, "../LLaDA-V/train"))
    parser.add_argument("--vision-tower", default=os.path.join(ROOT, "checkpoints/siglip2-so400m-patch14-384"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--data", default=os.path.join(ROOT, "examples/demo.json"))
    parser.add_argument("--gen-length", type=int, default=256)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20260320, help="sample i uses seed + i")
    parser.add_argument("--output", default=os.path.join(ROOT, "outputs/demo.json"))
    args = parser.parse_args()

    model = load_model("llada-v", args.model_path, args.upstream_path, args.vision_tower, args.device)
    records = []
    for sample in load_samples(args.data):
        seed = args.seed + sample["index"]
        random.seed(seed)
        torch.manual_seed(seed)
        prediction, events = model.answer(sample["image"], build_prompt(sample), gen_length=args.gen_length,
                                          steps=args.steps, temperature=args.temperature, config=StepRefineConfig())
        record = {**sample, "prediction": prediction, "seed": seed, "refine_events": events}
        record["correct"] = is_correct(prediction, sample["answer"])
        records.append(record)
        print(f"[{sample['id']}] {'correct' if record['correct'] else 'wrong'}  gold={sample['answer']}  "
              f"refinements={len(events)}  final answer: {final_line(prediction)[:60]!r}", flush=True)

    print(f"\n{sum(r['correct'] for r in records)}/{len(records)} correct")
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    print(f"Full answers and refinement events: {args.output}")


if __name__ == "__main__":
    main()
