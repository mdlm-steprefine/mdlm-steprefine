import torch
from PIL import Image

from ..core import StepRefineConfig, generate

SYSTEM_PROMPT = (
    "You are a helpful language and vision assistant. "
    "You are able to understand the visual content that the user provides, "
    "and assist the user with a variety of tasks using natural language."
)
FORBIDDEN_TOKEN_IDS = (126081, 126080, 126346, 126347)


class LLaDAV:
    """LLaDA-V (https://github.com/ML-GSAI/LLaDA-V); upstream path: LLaDA-V/train."""

    mask_id = 126336

    def __init__(self, model_path, device="cuda:0", vision_tower=None):
        from transformers import AutoTokenizer
        from llava.constants import DEFAULT_IMAGE_PATCH_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
        from llava.model.language_model.llava_llada import LlavaLLaDAConfig, LlavaLLaDAModelLM

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
        model_config = LlavaLLaDAConfig.from_pretrained(model_path)
        model_config.use_cache = False
        if vision_tower is not None:
            model_config.mm_vision_tower = vision_tower
        self.model = LlavaLLaDAModelLM.from_pretrained(
            model_path, config=model_config, torch_dtype=torch.float16,
            device_map=device, attn_implementation="eager",
        ).eval()
        if getattr(model_config, "mm_use_im_patch_token", True):
            self.tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
        if getattr(model_config, "mm_use_im_start_end", False):
            self.tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)
        self.model.resize_token_embeddings(len(self.tokenizer))
        tower = self.model.get_vision_tower()
        if not tower.is_loaded:
            tower.load_model(device_map=device)
        tower.to(device=device, dtype=torch.float16)
        self.image_processor = tower.image_processor
        self.backbone = self.model.get_model()
        self.forward_calls = 0

    def _forward_logits(self, embeds):
        self.forward_calls += 1
        output = self.backbone(inputs_embeds=embeds, return_dict=True, use_cache=False)
        return self.model.lm_head(output[0]).float()

    @torch.no_grad()
    def answer(self, image_path, question, *, gen_length=256, steps=256, temperature=1.0,
               config=StepRefineConfig()):
        from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
        from llava.mm_utils import process_images, tokenizer_image_token

        weight = self.backbone.embed_tokens.weight
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT},
             {"role": "user", "content": DEFAULT_IMAGE_TOKEN + "\n" + question}],
            tokenize=False, add_generation_prompt=True,
        )
        input_ids = tokenizer_image_token(
            prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt",
        ).unsqueeze(0).to(weight.device)
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image_tensor = process_images([image], self.image_processor, self.model.config)
            if isinstance(image_tensor, list):
                image_tensor = [item.to(device=weight.device, dtype=weight.dtype) for item in image_tensor]
            else:
                image_tensor = image_tensor.to(device=weight.device, dtype=weight.dtype)
            embeds = self.model.prepare_inputs_labels_for_multimodal(
                input_ids, None, torch.ones_like(input_ids), None, None,
                image_tensor, ["image"], image_sizes=[image.size],
            )[4]

        forbidden = set(FORBIDDEN_TOKEN_IDS)
        if self.tokenizer.eos_token_id is not None:
            forbidden.add(self.tokenizer.eos_token_id)
        stop_ids = self.tokenizer.encode("<|eot_id|>", add_special_tokens=False)
        if len(stop_ids) == 1:
            forbidden.add(stop_ids[0])
        ids, events = generate(
            self._forward_logits, weight, embeds, mask_id=self.mask_id,
            gen_length=gen_length, steps=steps, temperature=temperature,
            forbidden_ids=tuple(sorted(forbidden)), config=config,
        )
        return self.tokenizer.decode(ids[0].tolist(), skip_special_tokens=True).strip(), events
