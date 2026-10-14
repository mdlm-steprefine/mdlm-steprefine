import copy

import torch
from PIL import Image

from ..core import StepRefineConfig, generate
from . import forbidden_tokens


class LaViDa:
    """LaViDa (https://github.com/jacklishufan/LaViDa); upstream path: LaViDa."""

    mask_id = 126336

    def __init__(self, model_path, device="cuda:0", vision_tower=None):
        from transformers import AutoTokenizer
        from llava.model import builder

        # The checkpoint only ships a fast tokenizer, but the upstream loader asks for the slow one.
        class FastAutoTokenizer:
            @staticmethod
            def from_pretrained(*args, **kwargs):
                return AutoTokenizer.from_pretrained(*args, **{**kwargs, "use_fast": True})

        kwargs = dict(mm_vision_tower=vision_tower or "google/siglip-so400m-patch14-384",
                      mm_resampler_type=None, mm_projector_type="mlp2x_gelu",
                      mm_hidden_size=1152, use_mm_proj=True)
        builder.AutoTokenizer = FastAutoTokenizer
        try:
            self.tokenizer, self.model, self.image_processor, _ = builder.load_pretrained_model(
                model_path, None, "llava_llada", device_map=device,
                vision_kwargs=kwargs, torch_dtype="bfloat16")
        finally:
            builder.AutoTokenizer = AutoTokenizer
        self.model.eval()
        self.model.tie_weights()
        self.model.to(torch.bfloat16)
        self.backbone = self.model.get_model()
        weight = self.backbone.transformer.wte.weight
        output_weight = weight if self.backbone.config.weight_tying else self.backbone.transformer.ff_out.weight
        # The output head is padded beyond the embedding table; only embeddable tokens are used.
        self.vocab_size = min(weight.shape[0], output_weight.shape[0])
        self.forward_calls = 0

    @torch.no_grad()
    def answer(self, image_path, question, *, gen_length=256, steps=256, temperature=1.0,
               config=StepRefineConfig()):
        from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
        from llava.conversation import conv_templates
        from llava.mm_utils import process_images, tokenizer_image_token

        weight = self.backbone.transformer.wte.weight[:self.vocab_size]
        conv = copy.deepcopy(conv_templates["llada"])
        conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + "\n" + question)
        conv.append_message(conv.roles[1], None)
        input_ids = tokenizer_image_token(conv.get_prompt(), self.tokenizer,
                                          IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to(weight.device)
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            pixels = process_images([image], self.image_processor, self.model.config)
            if isinstance(pixels, list):
                pixels = [p.to(device=weight.device, dtype=weight.dtype) for p in pixels]
            else:
                pixels = pixels.to(device=weight.device, dtype=weight.dtype)
            embeds = self.model.prepare_inputs_labels_for_multimodal(
                input_ids, None, None, None, None, pixels, ["image"], image_sizes=[image.size])[4]

        # Prefix attention as in LaViDa: prompt tokens do not attend to response tokens.
        total = embeds.shape[1] + gen_length
        attention_bias = torch.zeros(1, 1, total, total, device=weight.device, dtype=weight.dtype)
        attention_bias[:, :, :embeds.shape[1], embeds.shape[1]:] = torch.finfo(weight.dtype).min

        def forward(x):
            self.forward_calls += 1
            output = self.backbone(None, input_embeddings=x, use_cache=False, attention_bias=attention_bias)
            return output.logits[..., :self.vocab_size].float()

        ids, events = generate(forward, weight, embeds, mask_id=self.mask_id,
                               gen_length=gen_length, steps=steps, temperature=temperature,
                               forbidden_ids=forbidden_tokens(self.tokenizer, weight.shape[0]), config=config)
        return self.tokenizer.decode(ids[0].tolist(), skip_special_tokens=True).strip(), events
