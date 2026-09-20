from typing import Optional

import torch
from transformers import AutoConfig

from loc3r_vlm.constants import (
    DEFAULT_IM_END_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IMAGE_TOKEN,
    IMAGE_TOKEN_INDEX,
)
from loc3r_vlm.conversation import SeparatorStyle, conv_templates
from loc3r_vlm.mm_utils import KeywordsStoppingCriteria, tokenizer_image_token
from loc3r_vlm.model.builder import load_pretrained_model
from loc3r_vlm.model.language_model.llava_qwen import LlavaQwenConfig

AutoConfig.register("llava_qwen", LlavaQwenConfig)

MODEL_NAME = "LLaVA-NeXT-Video-7B-Qwen2"


class LlavaNext:
    """A loaded checkpoint, ready for greedy decoding."""

    def __init__(
        self,
        pretrained: str,
        device: Optional[str] = "cuda:0",
        device_map: str = "cuda:0",
        conv_template: str = "vicuna_v1",
    ) -> None:
        self._device = torch.device(device)
        self.pretrained = pretrained
        self.conv_template = conv_template

        self.model_name = MODEL_NAME
        self.tokenizer, self.model, self._image_processor, _ = load_pretrained_model(
            pretrained,
            None,
            MODEL_NAME,
            device_map=device_map,
        )

        self.config = self.model.config
        self.model.eval()

    def _build_inputs(self, text: str, frames):
        if self.model.config.mm_use_im_start_end:
            text = (
                DEFAULT_IM_START_TOKEN
                + DEFAULT_IMAGE_TOKEN
                + DEFAULT_IM_END_TOKEN
                + "\n"
                + text
            )
        else:
            text = DEFAULT_IMAGE_TOKEN + "\n" + text

        conv = conv_templates[self.conv_template].copy()
        conv.append_message(conv.roles[0], text)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        video = [
            self._image_processor.preprocess(frames, return_tensors="pt")[
                "pixel_values"
            ]
            .cuda()
            .half()
        ]

        input_ids = (
            tokenizer_image_token(
                prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
            )
            .unsqueeze(0)
            .cuda()
        )

        pad_token_ids = self.tokenizer.pad_token_id
        if pad_token_ids is None:
            pad_token_ids = self.tokenizer.eos_token_id
        if "llama_3" in self.conv_template:
            pad_token_ids = 0
        attention_mask = input_ids.ne(pad_token_ids).long().cuda()

        stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
        return input_ids, video, attention_mask, stop_str

    def __call__(
        self,
        input: str,
        frames,
        max_new_tokens: int = 128,
        spatial_features=None,
    ) -> str:
        """Decoding is greedy."""
        input_ids, video, attention_mask, stop_str = self._build_inputs(input, frames)
        stopping_criteria = KeywordsStoppingCriteria(
            [stop_str], self.tokenizer, input_ids
        )

        with torch.inference_mode():
            output_ids = self.model.generate(
                inputs=input_ids,
                images=video,
                attention_mask=attention_mask,
                modalities=["video"],
                use_cache=True,
                stopping_criteria=[stopping_criteria],
                do_sample=False,
                temperature=0,
                top_p=1.0,
                max_new_tokens=max_new_tokens,
                spatial_features=spatial_features,
            )

        return self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)[
            0
        ].strip()

    def predict_situation(self, input: str, images, spatial_features=None) -> dict:
        """Raw situation-head outputs, as plain lists."""
        input_ids, video, attention_mask, _ = self._build_inputs(input, images)

        output_dic = self.model.predict_situation_pose(
            input_ids=input_ids,
            images=video,
            modalities=["video"],
            spatial_features=spatial_features,
            attention_mask=attention_mask,
        )

        return {
            k: v if v is None else v.cpu().float().tolist()
            for k, v in output_dic.items()
        }
