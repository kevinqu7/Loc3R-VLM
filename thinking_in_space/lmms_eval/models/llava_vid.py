import math
from datetime import timedelta
from typing import List, Optional, Tuple, Union
import os


import numpy as np
import torch
from accelerate import Accelerator, DistributedType, InitProcessGroupKwargs
from accelerate.state import AcceleratorState
from loguru import logger as eval_logger
from tqdm import tqdm
from transformers import AutoConfig


from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model
from lmms_eval.models.model_utils.load_video import read_video_pyav

from loc3r_vlm.constants import (
    DEFAULT_IM_END_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IMAGE_TOKEN,
    IGNORE_INDEX,
    IMAGE_TOKEN_INDEX,
    SITUATION_ORIENTATION_TOKEN,
    SITUATION_POS_TOKEN,
)
from loc3r_vlm.conversation import SeparatorStyle, conv_templates
from loc3r_vlm.mm_utils import (
    KeywordsStoppingCriteria,
    get_model_name_from_path,
    process_images,
    tokenizer_image_token,
)
from loc3r_vlm.situation_prompting import inject_situation_tokens

from loc3r_vlm.model.builder import load_pretrained_model

from loc3r_vlm.model.language_model.llava_qwen import LlavaQwenConfig

AutoConfig.register("llava_qwen", LlavaQwenConfig)


@register_model("llava_vid")
class LlavaVid(lmms):
    """
    LlavaVid Model
    """

    def __init__(
        self,
        pretrained: str = "liuhaotian/llava-v1.5-7b",
        truncation: Optional[bool] = True,
        device: Optional[str] = "cuda:0",
        batch_size: Optional[Union[int, str]] = 1,
        device_map="cuda:0",
        conv_template="qwen_1_5",
        use_cache=True,
        truncate_context=False,  # whether to truncate the context in generation, set it False for LLaVA-1.6
        overwrite: bool = True,
        video_decode_backend: str = "pyav",
        delay_load: bool = False,
        max_frames_num=32,
        spatial_features=True,
        lora=False,
        data_root="data",
        **kwargs,
    ) -> None:
        super().__init__()
        assert kwargs == {}, f"Unexpected kwargs: {kwargs}"

        accelerator_kwargs = InitProcessGroupKwargs(timeout=timedelta(weeks=52))
        accelerator = Accelerator(kwargs_handlers=[accelerator_kwargs])
        if accelerator.num_processes > 1:
            self._device = torch.device(f"cuda:{accelerator.local_process_index}")
            self.device_map = f"cuda:{accelerator.local_process_index}"
        elif accelerator.num_processes == 1 and device_map == "auto":
            self._device = torch.device(device)
            self.device_map = device_map
        else:
            self._device = torch.device(f"cuda:{accelerator.local_process_index}")
            self.device_map = f"cuda:{accelerator.local_process_index}"

        self.spatial_features = spatial_features
        self.data_root = data_root

        self.pretrained = pretrained
        self.max_frames_num = max_frames_num
        self.model_name = get_model_name_from_path(pretrained)
        self.video_decode_backend = video_decode_backend
        self.overwrite = overwrite
        self.lora = lora

        overwrite_config = {}

        # Build the CUT3R tower so features can be computed from the frames we decode.
        # They are cached to disk per scene, so the tower only runs on the first
        # question about a scene -- see _scene_spatial_features.
        if self.spatial_features is not None:
            overwrite_config["spatial_features_mode"] = "on_the_fly"

        if self.lora:
            self.model_name = (
                "LLaVA-NeXT-Video-7B-Qwen2_lora"  # needs to have lora in the name
            )
            model_base = "lmms-lab/LLaVA-NeXT-Video-7B-Qwen2"
            # TODO: add qwen in the lora options for from_pretrained (not there for lora models) -> LLaVA-NeXT/llava/model/builder.py
            self._tokenizer, self._model, self._image_processor, self._max_length = (
                load_pretrained_model(
                    model_path=pretrained,
                    model_base=model_base,
                    model_name=self.model_name,
                    device_map=self.device_map,
                    overwrite_config=overwrite_config,
                )
            )
        else:
            self.model_name = "LLaVA-NeXT-Video-7B-Qwen2"
            self._tokenizer, self._model, self._image_processor, self._max_length = (
                load_pretrained_model(
                    pretrained,
                    None,
                    self.model_name,
                    device_map=self.device_map,
                    overwrite_config=overwrite_config,
                )
            )

        self._config = self._model.config
        self.model.eval()
        self.batch_size_per_gpu = int(batch_size)
        self.conv_template = conv_template
        self.use_cache = use_cache
        # assert self.batch_size_per_gpu == 1, "Llava currently does not support batched generation. See https://github.com/haotian-liu/LLaVA/issues/754. HF Llava also has this issue."
        if accelerator.num_processes > 1:
            assert accelerator.distributed_type in [
                DistributedType.FSDP,
                DistributedType.MULTI_GPU,
                DistributedType.DEEPSPEED,
            ], "Unsupported distributed type provided. Only DDP and FSDP are supported."
            # If you want to use DistributedType.DEEPSPEED, you have to run accelerate config before using the model
            # Also, you have to select zero stage 0 (equivalent to DDP) in order to make the prepare model works
            # I tried to set different parameters in the kwargs to let default zero 2 stage works, but it didn't work.
            if accelerator.distributed_type == DistributedType.DEEPSPEED:
                kwargs = {
                    "train_micro_batch_size_per_gpu": self.batch_size_per_gpu,
                    "train_batch_size": self.batch_size_per_gpu
                    * accelerator.num_processes,
                }
                AcceleratorState().deepspeed_plugin.deepspeed_config_process(
                    must_match=True, **kwargs
                )
                eval_logger.info(
                    "Detected that you are using DistributedType.DEEPSPEED. Make sure you run `accelerate config` and set zero stage to 0"
                )
            if (
                accelerator.distributed_type == DistributedType.FSDP
                or accelerator.distributed_type == DistributedType.DEEPSPEED
            ):
                self._model = accelerator.prepare(self.model)
            else:
                self._model = accelerator.prepare_model(
                    self.model, evaluation_mode=True
                )
            self.accelerator = accelerator
            if self.accelerator.is_local_main_process:
                eval_logger.info(
                    f"Using {accelerator.num_processes} devices with data parallelism"
                )
            self._rank = self.accelerator.local_process_index
            self._world_size = self.accelerator.num_processes
        elif accelerator.num_processes == 1 and device_map == "auto":
            eval_logger.info(
                f"Using {accelerator.num_processes} devices with tensor parallelism"
            )
            self._rank = 0
            self._word_size = 1
        else:
            eval_logger.info(f"Using single device: {self._device}")
            self.model.to(self._device)
            self._rank = 0
            self._world_size = 1

    @property
    def config(self):
        # return the associated transformers.AutoConfig for the given pretrained model.
        return self._config

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def model(self):
        # returns the model, unwrapping it if using Accelerate
        if hasattr(self, "accelerator"):
            return self.accelerator.unwrap_model(self._model)
        else:
            return self._model

    @property
    def eot_token_id(self):
        # we use EOT because end of *text* is more accurate for what we're doing than end of *sentence*
        return self.tokenizer.eos_token_id

    @property
    def max_length(self):
        return self._max_length

    def pad_sequence(self, input_ids, batch_first, padding_value):
        if self.tokenizer.padding_side == "left":
            input_ids = [torch.flip(_input_ids, [0]) for _input_ids in input_ids]
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=batch_first, padding_value=padding_value
        )
        if self.tokenizer.padding_side == "left":
            input_ids = torch.flip(input_ids, [1])
        return input_ids

    @property
    def batch_size(self):
        return self.batch_size_per_gpu

    @property
    def device(self):
        return self._device

    @property
    def rank(self):
        return self._rank

    @property
    def world_size(self):
        return self._world_size

    def tok_encode(
        self, string: str, left_truncate_len=None, add_special_tokens=None
    ) -> List[int]:
        """ """
        add_special_tokens = False if add_special_tokens is None else add_special_tokens
        encoding = self.tokenizer.encode(string, add_special_tokens=add_special_tokens)
        # left-truncate the encoded context to be at most `left_truncate_len` tokens long
        if left_truncate_len:
            encoding = encoding[-left_truncate_len:]
        return encoding

    def _spatial_features_path(self, dataset_name, scene_id):
        # Same layout as the rest of the repo, so a VSI-Bench cache and a
        # scripts/preprocessing/extract_spatial_features.sh run are interchangeable.
        return os.path.join(
            self.data_root,
            "spatial_features",
            dataset_name,
            str(self.max_frames_num),
            f"{scene_id}.pt",
        )

    def _scene_spatial_features(self, dataset_name, scene_id, video):
        """CUT3R features for one scene's clip, computed once and cached on disk.

        VSI-Bench asks many questions per scene, so the tower would otherwise re-encode
        the same clip for every one of them.
        """
        path = self._spatial_features_path(dataset_name, scene_id)
        if os.path.exists(path):
            features = torch.load(path, map_location="cpu")
        else:
            with torch.inference_mode():
                camera_tokens, _ = self._model.get_model().get_spatial_tower()(video)
            features = {"camera_tokens": camera_tokens.cpu()}
            os.makedirs(os.path.dirname(path), exist_ok=True)
            # Write via a temp file so a crash mid-write cannot leave a truncated
            # cache entry that later runs would happily load.
            torch.save(features, path + ".tmp")
            os.replace(path + ".tmp", path)
        return [{k: v.to(self.device) for k, v in features.items()}]

    def tok_decode(self, tokens):
        return self.tokenizer.decode(tokens)

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        res = []
        pbar = tqdm(
            total=len(requests), disable=(self.rank != 0), desc="Model Responding"
        )

        for contexts, doc_to_target, doc_to_visual, doc_id, task, split in [
            reg.args for reg in requests
        ]:
            # encode, pad, and truncate contexts for this batch
            if type(doc_to_target) == str:
                continuation = doc_to_target
            else:
                continuation = doc_to_target(self.task_dict[task][split][doc_id])
            visuals = [doc_to_visual(self.task_dict[task][split][doc_id])]
            visuals = self.flatten(visuals)
            videos = []
            for visual in visuals:
                video = self.load_video(visual, self.max_frames_num)
                video = (
                    self._image_processor.preprocess(video, return_tensors="pt")[
                        "pixel_values"
                    ]
                    .half()
                    .cuda()
                )
                videos.append(video)

            qs = contexts
            if self.model.config.mm_use_im_start_end:
                qs = (
                    DEFAULT_IM_START_TOKEN
                    + DEFAULT_IMAGE_TOKEN
                    + DEFAULT_IM_END_TOKEN
                    + "\n"
                    + qs
                )
            else:
                qs = DEFAULT_IMAGE_TOKEN + "\n" + qs

            conv = conv_templates[self.conv_template].copy()
            conv.append_message(conv.roles[0], qs)
            conv.append_message(conv.roles[1], None)
            prompt = conv.get_prompt()

            contxt_id = (
                tokenizer_image_token(
                    prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
                )
                .unsqueeze(0)
                .to(self.device)
            )

            conv = conv_templates[self.conv_template].copy()
            conv.append_message(conv.roles[0], qs)
            conv.append_message(conv.roles[1], continuation)
            prompt = conv.get_prompt()

            input_ids = (
                tokenizer_image_token(
                    prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
                )
                .unsqueeze(0)
                .cuda()
            )
            attention_masks = input_ids.ne(self.tokenizer.pad_token_id).long().cuda()

            labels = input_ids.clone()
            # Context part no need to calculate for loss
            labels[0, : contxt_id.shape[1]] = -100

            with torch.inference_mode():
                outputs = self.model(
                    input_ids=input_ids,
                    labels=labels,
                    images=videos,
                    modalities="video",
                )

            loss = outputs["loss"]
            # loss = torch.exp(loss)
            logits = outputs["logits"]
            greedy_tokens = logits.argmax(dim=-1)
            cont_toks = input_ids[:, contxt_id.shape[1] :]  # [1, seq]
            greedy_tokens = greedy_tokens[
                :, contxt_id.shape[1] : input_ids.shape[1]
            ]  # [1, seq]
            max_equal = (greedy_tokens == cont_toks).all()
            res.append((float(loss.item()), bool(max_equal)))
            pbar.update(1)
        pbar.close()
        return res

    def flatten(self, input):
        new_list = []
        for i in input:
            for j in i:
                new_list.append(j)
        return new_list

    def generate_until(self, requests) -> List[str]:
        res = []
        pbar = tqdm(
            total=len(requests), disable=(self.rank != 0), desc="Model Responding"
        )

        _iter = 0
        for contexts, gen_kwargs, doc_to_visual, doc_id, task, split in [
            reg.args for reg in requests
        ]:
            # encode, pad, and truncate contexts for this batch
            visuals = [doc_to_visual(self.task_dict[task][split][doc_id])]
            if visuals != [None]:
                visuals = self.flatten(visuals)
                videos = []
                # try:
                for visual in visuals:
                    if self.video_decode_backend != "pyav":
                        raise ValueError(
                            "The released VSI-Bench path supports video_decode_backend=pyav"
                        )
                    video = read_video_pyav(
                        visual, num_frm=self.max_frames_num
                    )  # (frames, height, width, channels)
                    video = (
                        self._image_processor.preprocess(video, return_tensors="pt")[
                            "pixel_values"
                        ]
                        .half()
                        .cuda()
                    )
                    videos.append(video)
                # except Exception as e:
                #     eval_logger.info(f"{e}")
                #     eval_logger.info(f"Video {visuals} can not load, check the source")
                #     video_path = "\n".join(visuals)
                #     res.append(f"Video {video_path} can not load, check the source")
                #     pbar.update(1)
                #     continue

                if getattr(self.model.config, "always_sit_tokens", False):
                    if getattr(self.model.config, "old_prompt", False):
                        qs = inject_situation_tokens(contexts)
                        print("Question: ", qs)
                    else:
                        qs = (
                            "The video captures 3D spatial information of a scene. "
                            "Focus on the spatial relationships in the video and answer "
                            "the following questions.\nI am standing in the room."
                            f"{SITUATION_POS_TOKEN}{SITUATION_ORIENTATION_TOKEN}{contexts}"
                        )
                else:
                    qs = contexts

                if self.model.config.mm_use_im_start_end:
                    qs = (
                        DEFAULT_IM_START_TOKEN
                        + DEFAULT_IMAGE_TOKEN
                        + DEFAULT_IM_END_TOKEN
                        + "\n"
                        + qs
                    )
                else:
                    # kev: default img token is placeholder for frame embedding. For this model, every frame needs one placeholder (llave_onevision only needs one for all frames)
                    qs = DEFAULT_IMAGE_TOKEN + "\n" + qs
            else:
                videos = None
                qs = contexts

            conv = conv_templates[self.conv_template].copy()

            # ############################################################ Memory Start ###########################################################################
            # # kev added
            # if self.memory_type == "conceptgraphs":
            #     # load introduction prompt
            #     with open(f"lmms_eval/memory/{self.memory_type}/prompts/prompt.json", "r") as f:
            #         intro_prompt = json.load(f)

            #     # load scene graph
            #     scene_name = visuals[0].split("/")[-1].strip(".mp4") # e.g. visuals[0] = '/home/kev/.cache/huggingface/vsibench/scannet/scene0643_00.mp4'
            #     dataset_name = visuals[0].split("/")[-2]
            #     with open(f"/home/kev/datasets/{dataset_name}/{scene_name}/sg_cache/scene_graph.json", "r") as f:
            #     # with open(f"/home/kev/datasets/Replica/office3/sg_cache/scene_graph.json", "r") as f:
            #         scene_graph_nodes = json.load(f)

            #     if os.path.exists(f"/home/kev/datasets/{dataset_name}/{scene_name}/sg_cache/cfslam_scenegraph_edges.pkl"):
            #         # load scene graph edges
            #         with open(f"/home/kev/datasets/{dataset_name}/{scene_name}/sg_cache/cfslam_scenegraph_edges.pkl","rb") as f:
            #             scene_graph_edges = pickle.load(f)

            #         # filter out "FAIL" relationships
            #         filtered_scene_graph_edges = []
            #         for entry in scene_graph_edges:
            #             obj1_idx, obj2_idx, relation = entry
            #             if "FAIL" not in relation:
            #                 filtered_scene_graph_edges.append((obj1_idx, obj2_idx, relation))
            #     else:
            #         filtered_scene_graph_edges = None

            #     # pre-pend the introduction prompt and the scene graph to the conversation
            #     for idx, item in enumerate(intro_prompt):
            #         role = conv.roles[idx % 2]
            #         message = item["content"]
            #         # for the first user message, also provide the scene graph
            #         if idx == 0:
            #             message += f"\nObjects: \n {scene_graph_nodes} \n Spatial relationships: \n {filtered_scene_graph_edges}"

            #         conv.append_message(role, message)

            # ############################################################ Memory End ###########################################################################
            if self.spatial_features is not None:
                # e.g. visuals[0] = '.../vsibench/scannet/scene0643_00.mp4'
                scene_id = visuals[0].split("/")[-1].replace(".mp4", "")
                dataset_name = visuals[0].split("/")[-2]
                spatial_features = self._scene_spatial_features(
                    dataset_name, scene_id, videos[0]
                )
            else:
                spatial_features = None

            print("Max frames num: ", self.max_frames_num)

            conv.append_message(conv.roles[0], qs)
            conv.append_message(conv.roles[1], None)
            prompt = conv.get_prompt()

            # kev: print the whole input with context for the first question
            if _iter == 0:
                print(prompt)
                _iter += 1

            input_ids = (
                tokenizer_image_token(
                    prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
                )
                .unsqueeze(0)
                .cuda()
            )
            pad_token_ids = (
                self.tokenizer.pad_token_id
                if self.tokenizer.pad_token_id is not None
                else self.tokenizer.eos_token_id
            )
            if "llama_3" in self.conv_template:
                pad_token_ids = 0  # lmms-lab/llama3-llava-8b is trained on this pad token id. You may need to customize this for other models.
            attention_masks = input_ids.ne(pad_token_ids).long().cuda()

            stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
            keywords = [stop_str]
            stopping_criteria = KeywordsStoppingCriteria(
                keywords, self.tokenizer, input_ids
            )

            cur_prompt = contexts

            if "max_new_tokens" not in gen_kwargs:
                gen_kwargs["max_new_tokens"] = 1024
            if "temperature" not in gen_kwargs:
                gen_kwargs["temperature"] = 0
            if "top_p" not in gen_kwargs:
                gen_kwargs["top_p"] = None
            if "num_beams" not in gen_kwargs:
                gen_kwargs["num_beams"] = 1
            with torch.inference_mode():
                # torch.cuda.synchronize()
                # torch.cuda.empty_cache()  # optional

                # base_memory = torch.cuda.memory_allocated()  # bytes
                # torch.cuda.reset_peak_memory_stats()

                # start = time.perf_counter()

                output_ids = self.model.generate(
                    inputs=input_ids,
                    images=videos,
                    attention_mask=attention_masks,
                    modalities=(
                        ["video" for _ in videos] if videos is not None else None
                    ),
                    use_cache=self.use_cache,
                    stopping_criteria=[stopping_criteria],
                    do_sample=True if gen_kwargs["temperature"] > 0 else False,
                    temperature=gen_kwargs["temperature"],
                    top_p=gen_kwargs["top_p"],
                    num_beams=gen_kwargs["num_beams"],
                    max_new_tokens=gen_kwargs["max_new_tokens"],
                    spatial_features=spatial_features,
                )
                # output_ids = model.generate(inputs=input_ids, images=video, attention_mask=attention_masks, modalities="video", do_sample=True, temperature=0.2, use_cache=True, stopping_criteria=[stopping_criteria])

            outputs = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)[
                0
            ].strip()

            # torch.cuda.synchronize()
            # end = time.perf_counter()

            # peak_memory = torch.cuda.max_memory_allocated()  # bytes
            # activation_memory = peak_memory - base_memory

            # elapsed = end - start

            # print(f"Time: {elapsed:.4f}s")
            # print(f"Peak VRAM: {peak_memory / 1024**3:.3f} GB")
            # print(f"Activation VRAM: {activation_memory / 1024**3:.3f} GB")
            # print(f"Base VRAM: {base_memory / 1024**3:.3f} GB")

            print("Answer: ", outputs)
            # inputs = self.tokenizer.batch_decode(input_ids % self.tokenizer.vocab_size, skip_special_tokens=True)[0].strip()
            # print(inputs, outputs)

            res.append(outputs)
            pbar.update(1)
        return res
