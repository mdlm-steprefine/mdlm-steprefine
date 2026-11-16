<div align="center">

# StepRefine: Step-Aware Diffusion Decoding

### Rethinking in Spikes: Mitigating Hallucinations in MDLMs with Step-Aware Decoding

[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-blue?style=flat)](#news)
[![arXiv](https://img.shields.io/badge/arXiv-2603.13366-b31b1b.svg)](https://arxiv.org/pdf/2611.12901)
[![License MIT](https://img.shields.io/badge/License-MIT-green?style=flat)](LICENSE)
[![Project Page](https://img.shields.io/badge/Project-Page-181717?style=flat)](https://mdlm-steprefine.github.io/)

</div>

<a id="news"></a>

## 🔥 Latest Updates

- **[2026/10]** The code and results have been released.
- **[2026/09]** 🎉 StepRefine was accepted to **NeurIPS 2026**!

## 🎯 Overview

StepRefine is a training-free, plug-and-play decoding strategy for mitigating hallucinations in
multimodal diffusion language models (MDLMs). During denoising, the mean entropy of masked tokens
generally decreases, but a few steps show sharp local increases, called *entropy spikes*, that are
closely associated with hallucinated tokens. At these steps only, StepRefine switches from discrete
denoising to latent refinement: uncertain masked positions receive probability-weighted embeddings
over several forward passes until the predictions stabilize, so candidate semantics can interact
with the visual and textual context before any token is committed.

## 💡 Key Highlights

- **Entropy spike detection:** StepRefine tracks the mean entropy of masked tokens at every denoising step and flags a step as an entropy spike when its entropy change exceeds `mean + std` of the previous `window` steps (the calibration window).
- **Step-aware latent refinement:** At spike steps, StepRefine switches from discrete denoising to latent refinement. Probability-weighted embeddings replace `[MASK]` at the most uncertain positions and are refined over multiple forward passes, preserving diverse candidate hypotheses before any token is committed.
- **Refinement controller:** Refinement stops once the mean KL divergence between consecutive predictions falls below `kl_epsilon`, and decoding switches back to standard discrete denoising. A rollback guard and the `max_rounds` cap keep refinement stable.
- **Plug-and-play:** No additional training is needed. The whole method is in [`steprefine/core.py`](steprefine/core.py) and works with LLaDA-V, LLaDA-o, Dream-VL, and LaViDa; `max_refines=0` gives the matched baseline with the same model, prompt, and decoding schedule.

<a id="installation"></a>

## 🛠️ Installation

All four backbones run in one environment, tested with Python 3.11, PyTorch 2.7.1 + CUDA 12.8,
and Transformers 4.55.0:

```bash
git clone https://github.com/Wzhjerry/StepRefine.git && cd StepRefine
python3.11 -m venv .venv && source .venv/bin/activate
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install flash-attn==2.8.3 --no-build-isolation   # LLaDA-o only
```

StepRefine supports four backbones. Each needs its checkpoint and, except Dream-VL, its upstream
source code (passed with `--upstream-path`):

| Backbone | Checkpoint | Upstream code |
| --- | --- | --- |
| `llada-v` | [GSAI-ML/LLaDA-V](https://huggingface.co/GSAI-ML/LLaDA-V) + [SigLIP2](https://huggingface.co/google/siglip2-so400m-patch14-384) | [LLaDA-V](https://github.com/ML-GSAI/LLaDA-V) |
| `llada-o` | [GSAI-ML/LLaDA-o](https://huggingface.co/GSAI-ML/LLaDA-o) | [LLaDA-o](https://github.com/ML-GSAI/LLaDA-o) |
| `dream-vl` | [Dream-org/Dream-VL-7B](https://huggingface.co/Dream-org/Dream-VL-7B) | not needed |
| `lavida` | [hbXNov/lavida-llada-reason](https://huggingface.co/hbXNov/lavida-llada-reason) + [SigLIP](https://huggingface.co/google/siglip-so400m-patch14-384) | [LaViDa](https://github.com/jacklishufan/LaViDa) |

For example, LLaDA-V at the tested versions, with the paths used in the examples below:

```bash
git clone https://github.com/ML-GSAI/LLaDA-V.git ../LLaDA-V
git -C ../LLaDA-V checkout f8b02ce04b09f4f271fe55a3652059a73bbc7a32
hf download GSAI-ML/LLaDA-V --revision a10ba1790083e10e07cfcab6e7be93e1823f5792 --local-dir checkpoints/LLaDA-V
hf download google/siglip2-so400m-patch14-384 --revision e8e487298228002f3d8a82e0cd5c8ea9c567f57f \
  --local-dir checkpoints/siglip2-so400m-patch14-384
```

## 🚀 Quick Start

### Python API

```python
from steprefine import StepRefineConfig, load_model

model = load_model("llada-v", "checkpoints/LLaDA-V",
                   upstream_path="../LLaDA-V/train",
                   vision_tower="checkpoints/siglip2-so400m-patch14-384")

question = "Is there a traffic light in the image?"
text, events = model.answer("examples/images/traffic_light.jpg", question,
                            config=StepRefineConfig())                   # StepRefine
baseline_text, _ = model.answer("examples/images/traffic_light.jpg", question,
                                config=StepRefineConfig(max_refines=0))  # baseline
```

`events` lists every refinement: its decoding step, entropy before/after, rounds, and stop reason.

### Run on a dataset

```bash
python run.py --backbone llada-v --model-path checkpoints/LLaDA-V \
  --upstream-path ../LLaDA-V/train --vision-tower checkpoints/siglip2-so400m-patch14-384 \
  --data examples/demo.json --output outputs/steprefine.jsonl
```

- Add `--method baseline` for the matched baseline. For other models, change `--backbone`,
  `--model-path`, `--upstream-path`, and `--vision-tower` (see the table above).
- Predictions and refinement events are appended to `--output`. Rerunning with the same settings and
  inputs skips finished samples; if the settings, questions, or images changed, it stops with an error.
- Score `--output` with each benchmark's official evaluator.

### Dataset format

A JSONL file or a JSON array; [`examples/demo.json`](examples/demo.json) is a complete example:

```json
{"id": "traffic_light", "image": "images/traffic_light.jpg", "question": "Is there a traffic light in the image?", "answer": "yes"}
```

- `image` is relative to the data file, or to `--image-root` if given.
- `id` must be unique; it defaults to the row number.
- Optional: `options` (a list, a letter→text dict, or text) is appended to the question as `(A) ...`.
- `answer` and any other fields are copied to the output for evaluation; they never enter the prompt.

## ⚙️ Hyperparameters

All are flags of `run.py`; those from `--window` down are also fields of `StepRefineConfig`.

| Flag | Default | Meaning |
| --- | --- | --- |
| `--gen-length` | 256 | Response length in tokens |
| `--steps` | 256 | Denoising steps |
| `--temperature` | 1.0 | Sampling temperature (0 = greedy) |
| `--window` | 16 | Calibration window: number of previous entropy changes used for spike detection |
| `--k` | 1.5 | Spike if the entropy change > mean + k·std of the previous `window` changes |
| `--warmup-ratio` | 0.0 | No refinement before step `max(window, steps × ratio)` |
| `--max-refines` | 8 | Refinement events per sample (0 = baseline) |
| `--max-rounds` | 8 | Soft-embedding rounds per event |
| `--top-p` | 0.3 | Nucleus used to build soft embeddings |
| `--entropy-ratio` | 0.3 | Fraction of masked positions (highest entropy) refined each round |
| `--kl-epsilon` | 0.01 | Stop when mean KL between rounds < epsilon (nats) |
| `--degrade-threshold` | 0.5 | Stop and roll back if entropy rises by more than this (bits) |

## 🧩 Adding Another Model

`generate` in `steprefine/core.py` only needs a forward function, the embedding matrix, and the prompt embeddings:

```python
from steprefine import StepRefineConfig, generate

ids, events = generate(
    forward_logits,      # embeds [1, L, H] -> logits [1, L, V]; full bidirectional pass, no cache
    embedding_weight,    # token embeddings [V, H]
    prompt_embeds,       # multimodal prompt embeddings [1, prompt_len, H]
    mask_id=mask_id,
    forbidden_ids=(...), # special tokens that must never be generated
    config=StepRefineConfig(),
)
```

Each file in [`steprefine/backbones/`](steprefine/backbones) is a short example of building
`prompt_embeds` and `forward_logits` for one model.

## 🗂️ Project Structure

```text
StepRefine/
├── steprefine/
│   ├── core.py              # StepRefine: spike detection, soft-embedding refinement, decoding
│   └── backbones/           # LLaDA-V, LLaDA-o, Dream-VL, LaViDa adapters + load_model()
├── run.py                   # dataset inference (StepRefine or baseline)
├── examples/                # demo questions and images, demo.py
└── tests/test_core.py       # CPU sanity checks: python -m unittest discover -s tests
```

## 📝 Citation

**Rethinking in Spikes: Mitigating Hallucinations in MDLMs with Step-Aware Decoding.**
NeurIPS 2026, Poster. The paper link and BibTeX entry will be added when available.

## 💬 Acknowledgments

We thank the authors of [LLaDA-V](https://github.com/ML-GSAI/LLaDA-V), [LLaDA-o](https://github.com/ML-GSAI/LLaDA-o),
[Dream-VL](https://github.com/DreamLM/Dream-VLX), [LaViDa](https://github.com/jacklishufan/LaViDa), and
[LLaVA](https://github.com/haotian-liu/LLaVA) for their models and inference code, and
[VTI](https://github.com/shengliu66/vti) and [LEAD](https://github.com/mlrm-LEAD/mlrm-LEAD)
for the repository organization reference.

## 📄 License

Released under the [MIT License](LICENSE). External models and datasets keep their own licenses.
