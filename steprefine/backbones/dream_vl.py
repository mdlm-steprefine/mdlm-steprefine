import torch
import torch.nn.functional as F
from PIL import Image

from ..core import StepRefineConfig, generate
from . import forbidden_tokens


class DreamVL:
    """Dream-VL (https://github.com/DreamLM/Dream-VLX); model code ships with the checkpoint."""

    mask_id = 151666

    def __init__(self, model_path, device="cuda:0", vision_tower=None):
        from transformers import AutoModel, AutoProcessor

        if vision_tower is not None:
            raise ValueError("Dream-VL loads its vision encoder from the checkpoint; omit --vision-tower")
        self.model = AutoModel.from_pretrained(model_path, torch_dtype=torch.bfloat16,
                                               trust_remote_code=True).to(device).eval()
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        self.tokenizer = self.processor.tokenizer
        self.forward_calls = 0

    @torch.no_grad()
    def answer(self, image_path, question, *, gen_length=256, steps=256, temperature=1.0,
               config=StepRefineConfig()):
        weight = self.model.get_input_embeddings().weight
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        with Image.open(image_path) as image:
            inputs = self.processor(text=[text], images=[image.convert("RGB")],
                                    padding=True, return_tensors="pt")
        inputs = {k: v.to(weight.device) if torch.is_tensor(v) else v for k, v in inputs.items()}

        # Multimodal RoPE positions for prompt + response, then one forward to embed the image.
        padded = F.pad(inputs["input_ids"], (0, gen_length), value=self.mask_id)
        attention = F.pad(inputs.get("attention_mask", torch.ones_like(inputs["input_ids"])),
                          (0, gen_length), value=1)
        position_ids, _ = self.model.get_rope_index(padded, inputs.get("image_grid_thw"), None, attention)
        self.forward_calls += 1
        output = self.model(input_ids=padded, attention_mask=attention, position_ids=position_ids,
                            pixel_values=inputs.get("pixel_values"), image_grid_thw=inputs.get("image_grid_thw"),
                            return_dict=True, use_cache=False)
        prompt = output.inputs_embeds[:, :inputs["input_ids"].shape[1]].to(dtype=weight.dtype)

        def forward(embeds):
            self.forward_calls += 1
            result = self.model(inputs_embeds=embeds, attention_mask=attention,
                                position_ids=position_ids, return_dict=True, use_cache=False)
            logits = result.logits.float()
            return torch.cat([logits[:, :1], logits[:, :-1]], dim=1)  # Dream predicts token i at i-1

        ids, events = generate(forward, weight, prompt, mask_id=self.mask_id,
                               gen_length=gen_length, steps=steps, temperature=temperature,
                               forbidden_ids=forbidden_tokens(self.tokenizer, weight.shape[0]), config=config)
        return self.tokenizer.decode(ids[0].tolist(), skip_special_tokens=True).strip(), events
