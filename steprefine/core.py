"""StepRefine decoding for masked diffusion language models.

At every denoising step we measure the mean entropy of the still-masked response
tokens. When the entropy change spikes above its recent history, the masked
positions are refined with probability-weighted ("soft") token embeddings before
any token is committed.
"""
from collections import deque
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class StepRefineConfig:
    window: int = 16                # number of previous entropy changes used by the spike detector
    k: float = 1.5                  # spike if change > mean + k * std of the window
    warmup_ratio: float = 0.0       # no refinement before step max(window, steps * warmup_ratio)
    max_refines: int = 8            # refinement events per sample (0 = baseline decoding)
    max_rounds: int = 8             # soft-embedding rounds per event
    top_p: float = 0.3              # nucleus used to build soft embeddings
    entropy_ratio: float = 0.3      # fraction of masked positions (highest entropy) refined per round
    kl_epsilon: float = 0.01        # converged when mean KL(new || old) < epsilon (nats)
    degrade_threshold: float = 0.5  # stop and roll back if entropy rises by more than this (bits)

    def __post_init__(self):
        for name, minimum in (("window", 1), ("max_refines", 0), ("max_rounds", 1)):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        for name in ("k", "kl_epsilon", "degrade_threshold"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if not 0 <= self.warmup_ratio <= 1:
            raise ValueError("warmup_ratio must be in [0, 1]")
        for name in ("top_p", "entropy_ratio"):
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in (0, 1]")


class SpikeDetector:
    """Triggers refinement when the entropy change exceeds mean + k * std of the previous window."""

    def __init__(self, config: StepRefineConfig, steps: int):
        self.config = config
        self.warmup = max(config.window, int(steps * config.warmup_ratio))
        self.history = deque(maxlen=config.window)
        self.previous_entropy = None
        self.last_refine = -config.window - 1
        self.count = 0

    def observe(self, step: int, entropy: float) -> bool:
        delta = 0.0 if self.previous_entropy is None else entropy - self.previous_entropy
        self.previous_entropy = entropy
        trigger = False
        if (step >= self.warmup
                and step - self.last_refine >= self.config.window
                and self.count < self.config.max_refines
                and len(self.history) == self.config.window):
            mean = sum(self.history) / len(self.history)
            std = math.sqrt(sum((v - mean) ** 2 for v in self.history) / len(self.history))
            trigger = delta > mean + self.config.k * std
        self.history.append(delta)
        if trigger:
            self.count += 1
            self.last_refine = step
            self.history.clear()
        return trigger


def masked_entropy(logits, mask):
    """Mean entropy (bits) of the predictive distributions at masked positions."""
    log_probs = F.log_softmax(logits[0, mask].float().clamp(min=-1e9), dim=-1)
    terms = torch.nan_to_num(log_probs.exp() * log_probs, nan=0.0)
    return float((-terms.sum(dim=-1)).mean().item() / math.log(2))


def _allowed_logits(logits, positions, forbidden_ids):
    selected = logits[0, positions].float().clone()
    selected[:, list(forbidden_ids)] = -torch.inf
    return selected


def _log_probs(logits, positions):
    selected = logits[0, positions].double()
    if not torch.isfinite(selected).all():
        raise ValueError("refinement requires finite logits at every masked position")
    return F.log_softmax(selected, dim=-1)


@torch.no_grad()
def refine_logits(forward_logits, inputs_embeds, logits, mask, embedding_weight, forbidden_ids, config):
    """Refine the prediction at masked positions with soft embeddings.

    Each round writes top-p probability-weighted embeddings into the highest-entropy
    masked positions and runs the model again. Stops on KL convergence, on an
    entropy increase larger than `degrade_threshold` (returning the previous round),
    or after `max_rounds`. `inputs_embeds` is restored before returning.
    """
    positions = mask.nonzero(as_tuple=True)[0]
    previous_log_probs = _log_probs(logits, positions)
    before = masked_entropy(logits, mask)
    returned_entropy, previous_entropy = before, before
    returned_logits = logits.clone()
    original_embeds = inputs_embeds[0, positions].clone()
    n_refine = max(1, int(config.entropy_ratio * positions.numel()))
    rounds, gains, kls = 0, [], []
    stop_reason = "max_rounds"
    candidate = logits

    try:
        for _ in range(config.max_rounds):
            # Soft embeddings from the top-p distribution at each masked position.
            probs = F.softmax(_allowed_logits(candidate, positions, forbidden_ids), dim=-1)
            sorted_probs, sorted_ids = probs.sort(dim=-1, descending=True)
            sorted_probs[sorted_probs.cumsum(dim=-1) - sorted_probs >= config.top_p] = 0
            sorted_probs /= sorted_probs.sum(dim=-1, keepdim=True)
            filtered = torch.zeros_like(probs).scatter(1, sorted_ids, sorted_probs)
            soft_embeds = filtered.to(embedding_weight.dtype) @ embedding_weight

            # Write them into the most uncertain positions and re-run the model.
            entropy = -(probs * probs.log().nan_to_num()).sum(dim=-1)
            selected = entropy.topk(n_refine).indices
            inputs_embeds[0, positions[selected]] = soft_embeds[selected]
            rounds += 1
            candidate = forward_logits(inputs_embeds)

            current_log_probs = _log_probs(candidate, positions)
            kl = float((current_log_probs.exp() * (current_log_probs - previous_log_probs))
                       .sum(dim=-1).mean().clamp_min(0).item())
            kls.append(kl)
            previous_log_probs = current_log_probs
            entropy = masked_entropy(candidate, mask)
            gains.append(previous_entropy - entropy)
            previous_entropy = entropy
            if gains[-1] < -config.degrade_threshold:
                stop_reason = "severe_degrade"
                break
            returned_entropy, returned_logits = entropy, candidate.clone()
            if kl < config.kl_epsilon:
                stop_reason = "converged"
                break
    finally:
        inputs_embeds[0, positions] = original_embeds

    return returned_logits, {
        "entropy_before_bits": before,
        "entropy_after_bits": returned_entropy,
        "snr_gain_bits": before - returned_entropy,
        "rounds_done": rounds,
        "per_round_gains_bits": gains,
        "per_round_kl_nats": kls,
        "kl_epsilon": config.kl_epsilon,
        "stop_reason": stop_reason,
        "n_refine_positions": n_refine,
    }


@torch.no_grad()
def generate(forward_logits, embedding_weight, prompt_embeds, *, mask_id, gen_length=256,
             steps=256, temperature=1.0, forbidden_ids=(), config=StepRefineConfig()):
    """Masked-diffusion decoding with StepRefine.

    Args:
        forward_logits: full bidirectional forward, embeds [1, L, H] -> logits [1, L, V].
        embedding_weight: token embedding matrix [V, H].
        prompt_embeds: multimodal prompt embeddings [1, prompt_length, H].
        mask_id: id of the MASK token.
        forbidden_ids: token ids that must never be committed (MASK is always added).
        config: StepRefineConfig; `max_refines=0` gives the matched baseline.

    Returns:
        (generated token ids [1, gen_length], list of refinement events)
    """
    if type(gen_length) is not int or type(steps) is not int or not 1 <= steps <= gen_length:
        raise ValueError("require integers 1 <= steps <= gen_length")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and non-negative")
    if prompt_embeds.ndim != 3 or prompt_embeds.shape[0] != 1:
        raise ValueError("prompt_embeds must have shape [1, prompt_length, hidden]")
    if embedding_weight.ndim != 2 or embedding_weight.shape[1] != prompt_embeds.shape[-1]:
        raise ValueError("embedding_weight must have shape [vocabulary, hidden]")
    if embedding_weight.device != prompt_embeds.device or embedding_weight.dtype != prompt_embeds.dtype:
        raise ValueError("prompt_embeds and embedding_weight must share device and dtype")
    vocab = embedding_weight.shape[0]
    if not 0 <= mask_id < vocab:
        raise ValueError("mask_id is outside the vocabulary")
    forbidden_ids = tuple(sorted(set(forbidden_ids) | {mask_id}))
    if any(type(i) is not int or not 0 <= i < vocab for i in forbidden_ids):
        raise ValueError("forbidden_ids must be integer vocabulary ids")
    if len(forbidden_ids) == vocab:
        raise ValueError("at least one token must remain allowed")

    prompt_len = prompt_embeds.shape[1]
    inputs = embedding_weight[mask_id].view(1, 1, -1).repeat(1, prompt_len + gen_length, 1)
    inputs[:, :prompt_len] = prompt_embeds
    tokens = torch.full((1, prompt_len + gen_length), mask_id, dtype=torch.long, device=inputs.device)
    mask = torch.zeros(prompt_len + gen_length, dtype=torch.bool, device=inputs.device)
    mask[prompt_len:] = True
    detector = SpikeDetector(config, steps)
    events = []
    base, remainder = divmod(gen_length, steps)

    for step in range(steps):
        logits = forward_logits(inputs).float()
        if logits.shape != (1, inputs.shape[1], vocab):
            raise ValueError(f"forward_logits returned shape {tuple(logits.shape)}; "
                             f"expected {(1, inputs.shape[1], vocab)}")

        # 1. Refine when the entropy of the masked tokens spikes.
        if detector.observe(step, masked_entropy(logits, mask)):
            logits, event = refine_logits(forward_logits, inputs, logits, mask,
                                          embedding_weight, forbidden_ids, config)
            detector.previous_entropy = event["entropy_after_bits"]
            events.append({"step": step, **event})

        # 2. Propose a token for every masked position (Gumbel-max; argmax at temperature 0).
        positions = mask.nonzero(as_tuple=True)[0]
        allowed = _allowed_logits(logits, positions, forbidden_ids)
        if torch.isnan(allowed).any() or torch.isposinf(allowed).any():
            raise ValueError("logits contain NaN or +inf at masked positions")
        if not torch.isfinite(allowed).any(dim=-1).all():
            raise ValueError("every masked position needs at least one finite allowed logit")
        if temperature == 0:
            proposed = allowed.argmax(dim=-1)
        else:
            work = allowed.double()
            limits = torch.finfo(work.dtype)
            noise = torch.rand_like(work).clamp(min=limits.tiny, max=1 - limits.eps)
            scores = (work - work.max(dim=-1, keepdim=True).values) / temperature
            proposed = (scores - (-noise.log()).log()).argmax(dim=-1)

        # 3. Commit the most confident proposals.
        confidence = F.softmax(allowed.double(), dim=-1).gather(1, proposed[:, None]).squeeze(1)
        selected = confidence.topk(base + int(step < remainder)).indices
        committed_positions, committed_ids = positions[selected], proposed[selected]
        tokens[0, committed_positions] = committed_ids
        inputs[0, committed_positions] = embedding_weight[committed_ids]
        mask[committed_positions] = False

    return tokens[:, prompt_len:], events
