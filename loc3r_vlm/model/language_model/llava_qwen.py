#    Copyright 2024 Hao Zhang
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM
from transformers import Qwen2Config, Qwen2Model, Qwen2ForCausalLM
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.generation.utils import GenerateOutput

from loc3r_vlm.model.llava_arch import LlavaMetaModel, LlavaMetaForCausalLM
from loc3r_vlm.model.utils import ForCausalLMLoss
from loc3r_vlm.model.custom_loss import (
    SituationOrientationClassificationLoss,
    LayoutReconstructionGaussianNLLLoss,
    SituationPositionGaussianNLL,
)
from loc3r_vlm.utils import rank0_print


@dataclass
class CausalLMOutputWithLayout(CausalLMOutputWithPast):
    """
    Same as `CausalLMOutputWithPast`, plus BEV-layout and situation diagnostics.
    """

    lm_loss: Optional[torch.FloatTensor] = None
    layout_reconstruction_loss: Optional[torch.FloatTensor] = None
    layout_reconstruction_error_m: Optional[torch.FloatTensor] = None
    situation_modeling_loss: Optional[torch.FloatTensor] = None
    situation_position_loss: Optional[torch.FloatTensor] = None
    situation_orientation_loss: Optional[torch.FloatTensor] = None
    situation_position_error_m: Optional[torch.FloatTensor] = None
    situation_orientation_error_deg: Optional[torch.FloatTensor] = None
    situation_position_sigma_x: Optional[torch.FloatTensor] = None
    situation_position_sigma_z: Optional[torch.FloatTensor] = None
    situation_orientation_sigma_yaw: Optional[torch.FloatTensor] = None
    layout_sigma_x: Optional[torch.FloatTensor] = None
    layout_sigma_z: Optional[torch.FloatTensor] = None


class LlavaQwenConfig(Qwen2Config):
    model_type = "llava_qwen"


class LlavaQwenModel(LlavaMetaModel, Qwen2Model):
    config_class = LlavaQwenConfig

    def __init__(self, config: Qwen2Config):
        super(LlavaQwenModel, self).__init__(config)


class LlavaQwenForCausalLM(Qwen2ForCausalLM, LlavaMetaForCausalLM):
    config_class = LlavaQwenConfig

    def __init__(self, config):
        Qwen2ForCausalLM.__init__(self, config)
        config.model_type = "llava_qwen"
        config.rope_scaling = None

        self.model = LlavaQwenModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if getattr(self.config, "layout_reconstruction_loss", False):
            rank0_print("Initializing Layout Reconstruction Head...")
            rank0_print(
                f"  Layout Reconstruction Weight: {self.config.layout_reconstruction_weight}"
            )

            if self.config.layout_reconstruction_type == "gaussian_nll":
                output_dim = 4
                bias = True
                self.layout_reconstruction_loss_fn = (
                    LayoutReconstructionGaussianNLLLoss(config)
                )
            else:
                raise NotImplementedError

            if self.config.layout_reconstruction_head == "linear":
                self.layout_reconstruction_head = nn.Linear(
                    config.hidden_size, output_dim, bias=bias
                )
            elif self.config.layout_reconstruction_head == "two_layer_gelu":
                self.layout_reconstruction_head = nn.Sequential(
                    nn.Linear(config.hidden_size, config.hidden_size),
                    nn.GELU(),
                    nn.Linear(config.hidden_size, output_dim, bias=bias),
                )
            else:
                raise NotImplementedError

            rank0_print(
                f"Layout Reconstruction Type: {self.config.layout_reconstruction_type}"
            )
            rank0_print(
                f"Layout Reconstruction Head type: {self.config.layout_reconstruction_head}"
            )

        # --- Situation Modeling Configuration ---
        if getattr(self.config, "situation_modeling", False):
            rank0_print(
                f"Situation Orientation Prediction Type: {self.config.situation_orientation_type}"
            )
            rank0_print(
                f"Situation Orientation Prediction Head type: {self.config.situation_orientation_head}"
            )

            # Standalone situation position head (not shared with the layout head).
            if getattr(self.config, "situation_position_head", False):
                if self.config.situation_position_type == "gaussian_nll":
                    output_dim = 4
                    bias = True
                    self.situation_position_loss_fn = SituationPositionGaussianNLL(
                        config
                    )
                else:
                    raise NotImplementedError
                rank0_print(
                    f"Situation Position Prediction Type: {self.config.situation_position_type}"
                )

                if self.config.situation_position_head == "linear":
                    self.situation_position_head = nn.Linear(
                        config.hidden_size, output_dim, bias=bias
                    )
                elif self.config.situation_position_head == "two_layer_gelu":
                    self.situation_position_head = nn.Sequential(
                        nn.Linear(config.hidden_size, config.hidden_size),
                        nn.GELU(),
                        nn.Linear(config.hidden_size, output_dim, bias=bias),
                    )
                else:
                    raise NotImplementedError
                rank0_print("Situation Position Head is separate from the layout head")
                rank0_print(
                    f"Situation Position Head type: {self.config.situation_position_head}"
                )
            # if the layout head is re-used as situation position head
            else:
                self.situation_position_head = self.layout_reconstruction_head
                assert (
                    self.config.layout_reconstruction_type
                    == self.config.situation_position_type
                ), (
                    f"Need the same objective when the layout head is reused as the situation position head. Layout objective: {self.config.layout_reconstruction_type}, position objective: {self.config.situation_position_type}"
                )
                rank0_print("Situation Position Prediction is using the Layout Head")
                if self.config.situation_position_type == "gaussian_nll":
                    self.situation_position_loss_fn = SituationPositionGaussianNLL(
                        config
                    )
                else:
                    raise NotImplementedError

            # orientation head: one logit per yaw bin
            if self.config.situation_orientation_type == "classification":
                num_bins = self.config.situation_orientation_num_bins
                if self.config.situation_orientation_head == "linear":
                    self.situation_orientation_head = nn.Linear(
                        config.hidden_size, num_bins, bias=False
                    )
                elif self.config.situation_orientation_head == "two_layer_gelu":
                    self.situation_orientation_head = nn.Sequential(
                        nn.Linear(config.hidden_size, config.hidden_size),
                        nn.GELU(),
                        nn.Linear(config.hidden_size, num_bins),
                    )
                else:
                    raise NotImplementedError

                rank0_print(
                    f"Situation Orientation Classfication Sigma: {self.config.situation_orientation_sigma}"
                )
                self.situation_orientation_loss_fn = (
                    SituationOrientationClassificationLoss(config)
                )
            else:
                raise NotImplementedError

        # Initialize weights and apply final processing
        self.post_init()

        # vocab size taken from the logits, since adding the situation tokens resizes it
        self.lm_loss = ForCausalLMLoss

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        model = super().from_pretrained(pretrained_model_name_or_path, *args, **kwargs)

        if model.get_spatial_tower() is not None:
            model.get_spatial_tower().is_loaded = False
            model.get_spatial_tower().load_model()
            model.get_spatial_tower().is_loaded = True
            model.get_spatial_tower().to(kwargs.get("torch_dtype", torch.float16))

        return model

    def get_model(self):
        return self.model

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        images: Optional[torch.FloatTensor] = None,
        spatial_features: Optional[Dict[str, torch.FloatTensor]] = None,
        point_maps: Optional[torch.FloatTensor] = None,
        situation_pos: Optional[torch.FloatTensor] = None,
        image_sizes: Optional[List[List[int]]] = None,
        return_dict: Optional[bool] = None,
        modalities: Optional[List[str]] = ["image"],
        dpo_forward: Optional[bool] = False,
        cache_position=None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        bev_patch_targets: Optional[Dict] = None,
        **kwargs,
    ) -> Union[Tuple, CausalLMOutputWithLayout]:

        if inputs_embeds is None:
            (
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                inputs_embeds,
                labels,
                img_pos_list,
                img_length_list,
                situation_pos_list,
            ) = self.prepare_inputs_labels_for_multimodal(
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                labels,
                images,
                spatial_features,
                point_maps,
                modalities,
                image_sizes,
            )

        if dpo_forward:
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )

            hidden_states = outputs[0]
            logits = self.lm_head(hidden_states)
            return logits, labels

        else:
            # from https://github.com/huggingface/transformers/blob/51d732709e5ae424e8fb6c4e58b72057a3e413c2/src/transformers/models/qwen2/modeling_qwen2.py#L465

            output_attentions = (
                output_attentions
                if output_attentions is not None
                else self.config.output_attentions
            )
            output_hidden_states = (
                output_hidden_states
                if output_hidden_states is not None
                else self.config.output_hidden_states
            )

            # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
            )

            hidden_states = (
                outputs.last_hidden_state
            )  # (Batch, Sequence length, Hidden dimension)

            # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
            slice_indices = (
                slice(-logits_to_keep, None)
                if isinstance(logits_to_keep, int)
                else logits_to_keep
            )
            logits = self.lm_head(
                hidden_states[:, slice_indices, :]
            )  # (Batch, Sequence length, Vocab size)

            # loss here: https://github.com/huggingface/transformers/blob/51d732709e5ae424e8fb6c4e58b72057a3e413c2/src/transformers/loss/loss_utils.py#L42
            lm_loss = None
            if labels is not None:  # labels shape (Batch, sequence_length)
                actual_vocab_size = logits.shape[-1]
                lm_loss = self.lm_loss(
                    logits=logits, labels=labels, vocab_size=actual_vocab_size, **kwargs
                )

            total_loss = lm_loss
            situation_modeling_loss = None
            layout_reconstruction_loss = None
            layout_reconstruction_error_m = None
            situation_position_loss = None
            situation_orientation_loss = None
            situation_position_error_m = None
            situation_orientation_error_deg = None
            situation_position_sigma_x = None
            situation_position_sigma_z = None
            layout_sigma_x = None
            layout_sigma_z = None
            situation_orientation_sigma_yaw = None

            if getattr(self.config, "situation_modeling", False) and labels is not None:
                has_situation_data = (
                    len(situation_pos_list) > 0
                    and situation_pos_list[0][0] != -1
                    and situation_pos_list[0][1] != -1
                    and situation_pos is not None
                )

                # run the heads on every rank regardless, so the graph stays identical
                # across ranks; a rank without a situation token falls back to index 0
                # and has its loss gated to zero below
                position_idx = (
                    situation_pos_list[0][0]
                    if has_situation_data and len(situation_pos_list) > 0
                    else 0
                )
                orientation_idx = (
                    situation_pos_list[0][1]
                    if has_situation_data and len(situation_pos_list) > 0
                    else 0
                )

                position_h = hidden_states[
                    :, position_idx : position_idx + 1, :
                ].squeeze(0)
                orientation_h = hidden_states[
                    :, orientation_idx : orientation_idx + 1, :
                ].squeeze(0)

                position_logits = self.situation_position_head(position_h)
                orientation_logits = self.situation_orientation_head(orientation_h)

                # zero-valued anchors keep every head and learnable token in the graph
                anchor = (position_logits.sum() + orientation_logits.sum()) * 0.0
                total_loss = (total_loss if total_loss is not None else 0.0) + anchor

                if hasattr(self.get_model(), "situation_position_token"):
                    anchor = self.get_model().situation_position_token.sum() * 0.0
                    total_loss = total_loss + anchor
                if hasattr(self.get_model(), "situation_orientation_token"):
                    anchor = self.get_model().situation_orientation_token.sum() * 0.0
                    total_loss = total_loss + anchor

                if has_situation_data:
                    sit_target = (
                        situation_pos[0]
                        .unsqueeze(0)
                        .to(device=hidden_states.device, dtype=hidden_states.dtype)
                    )
                else:
                    # dummy target keeps the graph consistent; the loss is gated to zero below
                    target_dim = (
                        situation_pos.shape[-1]
                        if isinstance(situation_pos, torch.Tensor)
                        else 4
                    )
                    sit_target = torch.zeros(
                        (1, target_dim),
                        device=hidden_states.device,
                        dtype=hidden_states.dtype,
                    )

                position_loss_outputs = self.situation_position_loss_fn(
                    position_logits, sit_target
                )
                situation_position_loss = position_loss_outputs["loss"]

                gate_value = 1.0 if has_situation_data else 0.0
                gate = position_logits.new_tensor(gate_value)

                orientation_loss_outputs = self.situation_orientation_loss_fn(
                    orientation_logits, sit_target
                )
                situation_orientation_loss = orientation_loss_outputs["loss"]

                situation_modeling_loss = (
                    self.config.situation_position_weight * situation_position_loss
                    + self.config.situation_orientation_weight
                    * situation_orientation_loss
                )
                w = self.config.situation_modeling_weight
                total_loss = (
                    total_loss if total_loss is not None else 0.0
                ) + w * situation_modeling_loss * gate

                # Ensure heads are always part of the graph on every rank (ZeRO-3 safe)
                total_loss = total_loss + 0.0 * (
                    position_logits.sum() + orientation_logits.sum()
                )

                if orientation_loss_outputs.get("gt_bin", None) is not None:
                    with torch.no_grad():
                        pred_bin = orientation_loss_outputs["pred_bin"]
                        gt_bin = orientation_loss_outputs["gt_bin"]
                        num_bins = self.config.situation_orientation_num_bins
                        diff_bins = (pred_bin - gt_bin).abs()
                        wrap_diff = torch.minimum(
                            diff_bins, diff_bins.new_tensor(num_bins) - diff_bins
                        )
                        deg_per_bin = 360.0 / float(num_bins)
                        situation_orientation_error_deg = (
                            wrap_diff.float() * deg_per_bin
                        ).mean()

                # pos_l2 is already in meters
                if (
                    situation_position_error_m is None
                    and "position_error_m" in position_loss_outputs
                ):
                    situation_position_error_m = position_loss_outputs[
                        "position_error_m"
                    ]

                situation_position_sigma_x = position_loss_outputs.get("sigma_x", None)
                situation_position_sigma_z = position_loss_outputs.get("sigma_z", None)

                if (
                    situation_orientation_error_deg is None
                    and "ori_deg" in orientation_loss_outputs
                ):
                    situation_orientation_error_deg = orientation_loss_outputs[
                        "ori_deg"
                    ]

                situation_orientation_sigma_yaw = orientation_loss_outputs.get(
                    "sigma_yaw", None
                )

                # drop the dummy-target metrics so they do not pollute logging
                if not has_situation_data:
                    situation_modeling_loss = None
                    situation_position_loss = None
                    situation_orientation_loss = None
                    situation_position_error_m = None
                    situation_orientation_error_deg = None
                    situation_position_sigma_x = None
                    situation_position_sigma_z = None
                    situation_orientation_sigma_yaw = None

            if (
                getattr(self.config, "layout_reconstruction_loss", False)
                and bev_patch_targets is not None
                and labels is not None
            ):
                num_frames = images[0].shape[0]
                C = hidden_states.shape[-1]

                fusion_block_type = getattr(self.config, "fusion_block", None)
                # extract hidden states corresponding to vision tokens
                if (
                    fusion_block_type == "mlp_after_clip_proj_w_camera"
                    or fusion_block_type == "only_camera_mlp"
                ):
                    vision_hidden_states = hidden_states[
                        :,
                        img_pos_list[0].item() : img_pos_list[0].item()
                        + img_length_list[0],
                        :,
                    ].view(num_frames, -1, C)  # (num_frames, 211, 3584)
                    # remove the camera token (in the front)
                    vision_hidden_states = vision_hidden_states[
                        :, 1:, :
                    ].contiguous()  # (num_frames, 210, 3584)
                    vision_hidden_states = vision_hidden_states.view(
                        num_frames, 14, 15, C
                    )
                    # remove the newline grid token
                    vision_hidden_states = (
                        vision_hidden_states[:, :, :-1, :]
                        .contiguous()
                        .view(num_frames * 14 * 14, C)
                    )
                else:
                    vision_hidden_states = hidden_states[
                        :,
                        img_pos_list[0].item() : img_pos_list[0].item()
                        + img_length_list[0],
                        :,
                    ].view(num_frames, 14, 15, C)
                    # remove the newline grid token
                    vision_hidden_states = (
                        vision_hidden_states[:, :, :-1, :]
                        .contiguous()
                        .view(num_frames * 14 * 14, C)
                    )

                layout_logits = self.layout_reconstruction_head(vision_hidden_states)

                single_target = bev_patch_targets[0]
                layout_loss_outputs = self.layout_reconstruction_loss_fn(
                    layout_logits, single_target
                )

                if layout_loss_outputs is None:
                    # no supervised token in this sample; anchor the head anyway
                    anchor = layout_logits.sum() * 0.0
                    total_loss = (
                        total_loss if total_loss is not None else 0.0
                    ) + anchor
                else:
                    layout_reconstruction_loss = layout_loss_outputs["loss"]

                    if (
                        layout_reconstruction_error_m is None
                        and "position_error_m" in layout_loss_outputs
                    ):
                        layout_reconstruction_error_m = layout_loss_outputs[
                            "position_error_m"
                        ]

                    if "layout_sigma_x" in layout_loss_outputs:
                        layout_sigma_x = layout_loss_outputs["layout_sigma_x"]
                        layout_sigma_z = layout_loss_outputs["layout_sigma_z"]

                    if total_loss is not None:
                        total_loss = (
                            total_loss
                            + self.config.layout_reconstruction_weight
                            * layout_reconstruction_loss
                        )
                    else:
                        total_loss = (
                            self.config.layout_reconstruction_weight
                            * layout_reconstruction_loss
                        )

            output = CausalLMOutputWithLayout(
                loss=total_loss,
                logits=logits,
                lm_loss=lm_loss,
                layout_reconstruction_loss=layout_reconstruction_loss,
                layout_reconstruction_error_m=layout_reconstruction_error_m,
                situation_modeling_loss=situation_modeling_loss,
                situation_position_loss=situation_position_loss,
                situation_orientation_loss=situation_orientation_loss,
                situation_position_error_m=situation_position_error_m,
                situation_orientation_error_deg=situation_orientation_error_deg,
                situation_position_sigma_x=situation_position_sigma_x,
                situation_position_sigma_z=situation_position_sigma_z,
                layout_sigma_x=layout_sigma_x,
                layout_sigma_z=layout_sigma_z,
                situation_orientation_sigma_yaw=situation_orientation_sigma_yaw,
                past_key_values=outputs.past_key_values,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
            )

            return output

    @torch.no_grad()
    def generate(
        self,
        inputs: Optional[torch.Tensor] = None,
        images: Optional[torch.Tensor] = None,
        spatial_features: Optional[torch.Tensor] = None,
        point_maps: Optional[torch.Tensor] = None,
        situation_pos=None,
        image_sizes: Optional[torch.Tensor] = None,
        modalities: Optional[List[str]] = ["image"],
        **kwargs,
    ) -> Union[GenerateOutput, torch.LongTensor]:
        position_ids = kwargs.pop("position_ids", None)
        attention_mask = kwargs.pop("attention_mask", None)
        if "inputs_embeds" in kwargs:
            raise NotImplementedError("`inputs_embeds` is not supported")

        if images is not None:
            (
                inputs,
                position_ids,
                attention_mask,
                _,
                inputs_embeds,
                _,
                img_pos_list,
                img_length_list,
                situation_pos_list,
            ) = self.prepare_inputs_labels_for_multimodal(
                inputs,
                position_ids,
                attention_mask,
                None,
                None,
                images,
                spatial_features,
                point_maps,
                modalities,
                image_sizes=image_sizes,
            )
        else:
            inputs_embeds = self.get_model().embed_tokens(inputs)

        return super().generate(
            position_ids=position_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )

    def prepare_inputs_for_generation(
        self, input_ids, past_key_values=None, inputs_embeds=None, **kwargs
    ):
        images = kwargs.pop("images", None)
        image_sizes = kwargs.pop("image_sizes", None)
        inputs = super().prepare_inputs_for_generation(
            input_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        if images is not None:
            inputs["images"] = images
        if image_sizes is not None:
            inputs["image_sizes"] = image_sizes
        return inputs

    @torch.no_grad()
    def predict_situation_pose(
        self,
        input_ids: torch.LongTensor,
        images: Optional[torch.FloatTensor] = None,
        spatial_features: Optional[Dict[str, torch.FloatTensor]] = None,
        point_maps: Optional[torch.FloatTensor] = None,
        modalities: Optional[List[str]] = ["image"],
        image_sizes: Optional[List[List[int]]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
    ) -> Optional[torch.FloatTensor]:
        """
        Read the complete situation pose from the position/orientation token states.

        Returns {"situation": (4,) = [x, z, cos, sin], "position_sigma": (2,),
        "orientation_sigma"}, or None if the model has no situation heads.
        """
        if not getattr(self.config, "situation_modeling", False):
            print("Warning: `situation_modeling` is not enabled in the model config.")
            return None
        if not hasattr(self, "situation_position_head") or not hasattr(
            self, "situation_orientation_head"
        ):
            print("Warning: Situation heads are not initialized on this model.")
            return None

        (
            _,
            position_ids,
            attention_mask,
            _,
            inputs_embeds,
            _,
            _,
            _,
            situation_pos_list,
        ) = self.prepare_inputs_labels_for_multimodal(
            input_ids,
            position_ids,
            attention_mask,
            None,
            None,
            images,
            spatial_features,
            point_maps,
            modalities,
            image_sizes,
        )

        if situation_pos_list is None or len(situation_pos_list) == 0:
            raise ValueError(
                "No situation_pos_list produced by prepare_inputs_labels_for_multimodal."
            )
        entry = situation_pos_list[0]
        if isinstance(entry, (list, tuple)) and len(entry) >= 2:
            position_idx = int(entry[0])
            orientation_idx = int(entry[1])
        elif isinstance(entry, dict):
            position_idx = int(entry.get("position", -1))
            orientation_idx = int(entry.get("orientation", -1))
        else:
            raise ValueError("Unsupported situation_pos_list entry format.")

        if position_idx < 0 or orientation_idx < 0:
            raise ValueError(
                "Situation position/orientation token indices invalid ( -1 )."
            )

        outputs = self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            return_dict=True,
        )
        hidden_states = outputs.last_hidden_state  # (B, T, C)
        position_h = hidden_states[:, position_idx, :]  # (B, C)
        orientation_h = hidden_states[:, orientation_idx, :]  # (B, C)

        position_sigma = None
        orientation_sigma = None
        position_type = getattr(self.config, "situation_position_type", "gaussian_nll")
        if position_type == "gaussian_nll":
            # Head outputs: [μx, μz, rawσx, rawσz]
            position_out = self.situation_position_head(position_h)  # (B, 4)
            if position_out.shape[-1] != 4:
                raise ValueError(
                    f"Gaussian NLL position head must output 4 dims, got {position_out.shape[-1]}"
                )
            mu_x = position_out[:, 0]
            mu_z = position_out[:, 1]
            sigma_x = F.softplus(position_out[:, 2]) + getattr(
                self.config, "situation_gauss_min_sigma_m", 0.4
            )
            sigma_z = F.softplus(position_out[:, 3]) + getattr(
                self.config, "situation_gauss_min_sigma_m", 0.4
            )
            xz = torch.stack([mu_x, mu_z], dim=-1)  # (B, 2)
            position_sigma = torch.stack([sigma_x[0], sigma_z[0]])
        else:
            raise ValueError(
                f"Unsupported situation_position_type '{position_type}' in predict_situation_pose()."
            )

        orientation_type = getattr(
            self.config, "situation_orientation_type", "regression"
        )
        if orientation_type == "regression":
            orientation_out = self.situation_orientation_head(orientation_h)  # (B, 2)
            cs = F.normalize(orientation_out, p=2, dim=-1, eps=1e-8)
        elif orientation_type == "classification":
            num_bins = int(getattr(self.config, "situation_orientation_num_bins", 36))
            temp = float(
                getattr(self.config, "situation_orientation_softargmax_temp", 1.0)
            )

            orientation_logits = self.situation_orientation_head(
                orientation_h
            )  # (B, num_bins)

            # circular soft-argmax: continuous decode, not the hard argmax bin
            bin_width = 2 * math.pi / float(num_bins)
            dtype = orientation_logits.dtype
            device = orientation_logits.device
            centers = (
                -math.pi
                + (torch.arange(num_bins, device=device, dtype=dtype) + 0.5) * bin_width
            )  # (num_bins,)
            probs = F.softmax(
                orientation_logits / max(temp, 1e-8), dim=-1
            )  # (B, num_bins)

            cos_c = torch.cos(centers)  # (num_bins,)
            sin_c = torch.sin(centers)  # (num_bins,)
            cos_mean = torch.sum(probs * cos_c, dim=-1)  # (B,)
            sin_mean = torch.sum(probs * sin_c, dim=-1)  # (B,)

            cs = torch.stack([cos_mean, sin_mean], dim=-1)  # (B, 2)
            cs = F.normalize(cs, p=2, dim=-1, eps=1e-8)

        else:
            raise ValueError(
                f"Unsupported situation_orientation_type '{orientation_type}' in predict_situation_pose()."
            )

        situation = torch.cat([xz, cs], dim=-1).squeeze().cpu()  # (4,)

        return {
            "situation": situation,
            "position_sigma": position_sigma,
            "orientation_sigma": orientation_sigma,
        }

    @torch.no_grad()
    def get_layout_reconstruction_logits(
        self,
        input_ids: torch.LongTensor,
        images: Optional[torch.FloatTensor] = None,
        spatial_features: Optional[Dict[str, torch.FloatTensor]] = None,
        point_maps: Optional[torch.FloatTensor] = None,
        modalities: Optional[List[str]] = ["image"],
        image_sizes: Optional[List[List[int]]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        bev_patch_targets: Optional[Dict] = None,
        compute_metrics: bool = True,
    ) -> Optional[Dict[str, torch.Tensor]]:
        """
        Run the BEV layout head over every vision patch. Batch size 1 only, and the token
        slicing must stay in sync with forward().

        Returns {"logits": (N_patches, D), "logits_per_frame": (F, 14, 14, D)}, plus
        "metrics" with BEV errors when bev_patch_targets supplies ground truth.
        """
        if not getattr(self.config, "layout_reconstruction_loss", False):
            print("Warning: layout reconstruction is not enabled in the model config.")
            return None
        if not hasattr(self, "layout_reconstruction_head"):
            print(
                "Warning: Layout reconstruction head is not initialized on this model."
            )
            return None
        if images is None:
            raise ValueError("images must be provided to compute layout logits.")

        (
            _,
            position_ids,
            attention_mask,
            _,
            inputs_embeds,
            _,
            img_pos_list,
            img_length_list,
            _,
        ) = self.prepare_inputs_labels_for_multimodal(
            input_ids,
            position_ids,
            attention_mask,
            None,
            None,
            images,
            spatial_features,
            point_maps,
            modalities,
            image_sizes,
        )

        outputs = self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            return_dict=True,
        )
        hidden_states = outputs.last_hidden_state  # (B, T, C)
        B, _, C = hidden_states.shape
        if B != 1:
            raise ValueError(
                f"get_layout_reconstruction_logits currently assumes batch size 1, got {B}."
            )

        num_frames = images[0].shape[0]
        fusion_block_type = getattr(self.config, "fusion_block", None)

        # Slice the vision tokens the same way as in forward()
        start = img_pos_list[0].item()
        end = start + img_length_list[0]
        vision_h = hidden_states[:, start:end, :]  # (1, V, C)

        if fusion_block_type in ("mlp_after_clip_proj_w_camera", "only_camera_mlp"):
            # camera token is at the front; newline at last col
            vision_h = vision_h.view(num_frames, -1, C)[
                :, 1:, :
            ].contiguous()  # drop cam token
            vision_h = vision_h.view(num_frames, 14, 15, C)[:, :, :-1, :].contiguous()
            vision_h = vision_h.view(num_frames * 14 * 14, C)
        else:
            # newline at last col only
            vision_h = vision_h.view(num_frames, 14, 15, C)[:, :, :-1, :].contiguous()
            vision_h = vision_h.view(num_frames * 14 * 14, C)

        logits = self.layout_reconstruction_head(vision_h)  # (F*14*14, D)
        D = logits.shape[-1]

        out = {
            "logits": logits,  # (N_patches, D)
            "logits_per_frame": logits.view(num_frames, 14, 14, D),  # (F, 14, 14, D)
        }

        # ---- Optional metrics (requires BEV targets from preprocessor) ----
        if compute_metrics and bev_patch_targets is not None:
            try:
                # Support either a list/tuple of dicts or a single dict
                single_target = (
                    bev_patch_targets[0]
                    if isinstance(bev_patch_targets, (list, tuple))
                    else bev_patch_targets
                )

                # Totals based on logits length
                num_total = logits.shape[0]

                # Move PGD tensors to the same device
                valid_mask = single_target["valid_token_mask"][:num_total].to(
                    device=logits.device
                )
                bev_coords_gt = single_target["bev_coords_gt"][:num_total].to(
                    device=logits.device
                )

                num_valid = int(valid_mask.sum().item())
                pct_valid = (
                    float(num_valid) / float(num_total) if num_total > 0 else 0.0
                )

                # If nothing valid, still report counts and return
                if num_valid == 0 or num_total == 0:
                    out["metrics"] = {
                        "mean_bev_pos_error_m": torch.tensor(float("nan")),
                        "median_bev_pos_error_m": torch.tensor(float("nan")),
                        "rmse_bev_pos_error_m": torch.tensor(float("nan")),
                        "p90_bev_pos_error_m": torch.tensor(float("nan")),
                        "p95_bev_pos_error_m": torch.tensor(float("nan")),
                        "acc_0p25m": torch.tensor(0.0),
                        "acc_0p5m": torch.tensor(0.0),
                        "acc_1p0m": torch.tensor(0.0),
                        "num_total_patches": torch.tensor(num_total),
                        "num_valid_patches": torch.tensor(num_valid),
                        "pct_valid_patches": torch.tensor(pct_valid),
                    }
                    return out

                gt_x = bev_coords_gt[:, 0][valid_mask]
                gt_z = bev_coords_gt[:, 1][valid_mask]

                layout_type = getattr(
                    self.config, "layout_reconstruction_type", "gaussian_nll"
                )

                if layout_type == "gaussian_nll":
                    # logits: (N_valid, 4) => μx, μz, rawσx, rawσz
                    preds_valid = logits[valid_mask]
                    pred_x = preds_valid[:, 0]
                    pred_z = preds_valid[:, 1]
                else:
                    out["metrics"] = None
                    return out

                if pred_x.numel() == 0:
                    out["metrics"] = None
                    return out

                # Distances in meters on BEV (x,z)
                dx = pred_x - gt_x
                dz = pred_z - gt_z
                distances = torch.sqrt(dx.pow(2) + dz.pow(2))  # (N_eval,)

                # Scalar metrics
                mean_err = distances.mean()
                median_err = distances.median()
                rmse = torch.sqrt((distances.pow(2)).mean())
                p90 = torch.quantile(distances, 0.90)
                p95 = torch.quantile(distances, 0.95)

                def _acc(th: float):
                    return (distances <= th).float().mean()

                out["metrics"] = {
                    "mean_bev_pos_error_m": mean_err.detach(),
                    "median_bev_pos_error_m": median_err.detach(),
                    "rmse_bev_pos_error_m": rmse.detach(),
                    "p90_bev_pos_error_m": p90.detach(),
                    "p95_bev_pos_error_m": p95.detach(),
                    "acc_0p25m": _acc(0.25).detach(),
                    "acc_0p5m": _acc(0.5).detach(),
                    "acc_1p0m": _acc(1.0).detach(),
                    "num_total_patches": torch.tensor(num_total, device=logits.device),
                    "num_valid_patches": torch.tensor(num_valid, device=logits.device),
                    "pct_valid_patches": torch.tensor(pct_valid, device=logits.device),
                }
                out["distances_m"] = distances.detach()
            except Exception as e:
                print(
                    f"[get_layout_reconstruction_logits] Metric computation failed: {e}"
                )
                out["metrics"] = None

        return out


AutoConfig.register("llava_qwen", LlavaQwenConfig)
AutoModelForCausalLM.register(LlavaQwenConfig, LlavaQwenForCausalLM)
