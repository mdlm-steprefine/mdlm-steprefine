import copy
import json
from pathlib import Path

import torch
from PIL import Image

from ..core import StepRefineConfig, generate
from . import forbidden_tokens


class LLaDAO:
    """LLaDA-o (https://github.com/ML-GSAI/LLaDA-o); upstream path: LLaDA-o. Needs one CUDA GPU."""

    mask_id = 126336

    def __init__(self, model_path, device="cuda:0", vision_tower=None):
        from demo_pipeline import LLaDAMultimodalDemo
        from modeling.lladao.modeling_utils import PositionEmbedding

        if vision_tower is not None:
            raise ValueError("LLaDA-o loads its vision encoder from the checkpoint; omit --vision-tower")
        if torch.device(device).type != "cuda":
            raise ValueError("The upstream LLaDA-o packed inference interface requires CUDA")

        # The checkpoint stores the position embeddings, so skip the upstream
        # initialisation of the (still meta) tensors while loading.
        index = json.loads((Path(model_path) / "ema.safetensors.index.json").read_text())["weight_map"]
        stored = {"latent_pos_embed.pos_embed", "vit_pos_embed.pos_embed"} <= set(index)
        original = PositionEmbedding._init_weights

        def initialize(module):
            if stored and module.pos_embed.is_meta:
                return
            original(module)

        PositionEmbedding._init_weights = initialize
        try:
            self.demo = LLaDAMultimodalDemo.from_pretrained(model_path, max_mem_per_gpu="80GiB")
        finally:
            PositionEmbedding._init_weights = original
        self.model, self.tokenizer = self.demo.model.eval(), self.demo.tokenizer
        self.forward_calls = 0
        actual = self.model.language_model.model.embed_tokens.weight.device
        requested = torch.device(device)
        if actual.type != "cuda" or (requested.index is not None and actual.index != requested.index):
            raise ValueError("Use CUDA_VISIBLE_DEVICES to select one GPU and --device cuda:0 for LLaDA-o")

    @torch.no_grad()
    def answer(self, image_path, question, *, gen_length=256, steps=256, temperature=1.0,
               config=StepRefineConfig()):
        from modeling.lladao.llada_navit import NaiveCache

        weight = self.model.language_model.model.embed_tokens.weight
        specials = copy.deepcopy(self.demo.new_token_ids)
        specials = {k: v.to(weight.device) if torch.is_tensor(v) else v for k, v in specials.items()}

        # Encode image and question once into a fixed key/value context.
        cache = NaiveCache(self.model.config.llm_config.num_hidden_layers)
        with Image.open(image_path) as image, torch.autocast("cuda", dtype=torch.bfloat16):
            data, lengths, rope = self.model.prepare_vit_images(
                curr_kvlens=[0], curr_rope=[0], images=[image.convert("RGB")],
                transforms=self.demo.understanding_transform, new_token_ids=specials)
            data = {k: v.to(weight.device) if torch.is_tensor(v) else v for k, v in data.items()}
            self.forward_calls += 1
            cache = self.model.forward_cache_update_vit(cache, **data)
            data, lengths, rope = self.model.prepare_prompts(
                curr_kvlens=lengths, curr_rope=rope, prompts=[question],
                tokenizer=self.tokenizer, new_token_ids=specials)
            data = {k: v.to(weight.device) if torch.is_tensor(v) else v for k, v in data.items()}
            self.forward_calls += 1
            cache = self.model.forward_cache_update_text(cache, **data)

        # The decoded sequence is [BOS, response...]; it attends to the cached context.
        bos = int(specials["bos_token_id"])
        prompt = weight[bos].view(1, 1, -1)
        length = 1 + gen_length
        positions = torch.arange(rope[0], rope[0] + length, device=weight.device)
        queries = torch.arange(lengths[0], lengths[0] + length, device=weight.device)
        keys = torch.arange(lengths[0], device=weight.device)
        query_lens = torch.tensor([length], dtype=torch.int, device=weight.device)
        key_lens = torch.tensor(lengths, dtype=torch.int, device=weight.device)

        def forward(embeds):
            self.forward_calls += 1
            extra = {"mode": "und"} if getattr(self.model, "use_moe", False) else {}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = self.model.language_model.forward_inference(
                    packed_query_sequence=embeds[0], query_lens=query_lens,
                    packed_query_position_ids=positions, packed_query_indexes=queries,
                    past_key_values=cache, key_values_lens=key_lens,
                    packed_key_value_indexes=keys, update_past_key_values=False,
                    is_causal=False, **extra)
                return self.model.language_model.lm_head(output.packed_query_sequence).float().unsqueeze(0)

        forbidden = set(forbidden_tokens(self.tokenizer, weight.shape[0]))
        forbidden.update(int(specials[k]) for k in ("bos_token_id", "eos_token_id"))
        ids, events = generate(forward, weight, prompt, mask_id=self.mask_id,
                               gen_length=gen_length, steps=steps, temperature=temperature,
                               forbidden_ids=tuple(sorted(forbidden)), config=config)
        return self.tokenizer.decode(ids[0].tolist(), skip_special_tokens=True).strip(), events
