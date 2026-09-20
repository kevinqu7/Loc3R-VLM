<p align="center">
  <h2 align="center"> Loc3R-VLM: Language-based Localization and 3D Reasoning with Vision-Language Models </h2>
  <p align="center">
    <a href="https://kevinqu7.github.io">Kevin Qu</a><sup> 1,2* </sup>,
    <a href="https://scholar.google.com/citations?user=BajLgxUAAAAJ&hl=en">Haozhe Qi</a><sup> 3 </sup>,
    <a href="https://dusmanu.com/">Mihai Dusmanu</a><sup> 1 </sup>,
    <a href="https://radmahdi.github.io/Home.html">Mahdi Rad</a><sup>1</sup>,
    <a href="https://rui2016.github.io/">Rui Wang</a><sup>1</sup>,
    <a href="https://people.inf.ethz.ch/pomarc/">Marc Pollefeys</a><sup>1,2</sup>
  </p>
  <p align="center">
    <sup>1</sup>Microsoft Spatial AI Lab &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; <sup>2</sup>ETH Zurich &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; <sup>3</sup>EPFL
  </p>
  <p align="center">
    <small>*work done during an internship at Microsoft</small>
  </p>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2603.18002">
    <img src="https://img.shields.io/badge/arXiv-2603.18002-blue?logo=arxiv&color=%23B31B1B" alt="arXiv">
  </a>
  <a href="https://kevinqu7.github.io/loc3r-vlm">
    <img src="https://img.shields.io/badge/Project_Page-Loc3R--VLM-blue" alt="Project Page">
  </a>
<a href="https://huggingface.co/kevinqu7/loc3r-vlm-llava">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-yellow" alt="Hugging Face">
  </a>
</p>

<p align="center">
We introduce Loc3R-VLM, a novel framework that equips 2D VLMs with advanced 3D spatial understanding capabilities from video. Inspired by human cognition, it builds an internal cognitive map of the global environment while explicitly modeling an agent’s position and orientation. By jointly capturing global layout and egocentric state, the model excels at two core tasks: language-driven localization and viewpoint-aware 3D reasoning.
</p>


<p align="center">
  <img src="./assets/teaser.png" width="70%">
</p>

## ⚙️ Setup

### 1. Clone the repository

```bash
git clone https://github.com/kevinqu7/Loc3R-VLM.git
cd Loc3R-VLM
```

### 2. Create the conda environment

```bash
conda create -n loc3r python=3.10 -y
conda activate loc3r

# Install PyTorch with CUDA 12.8 support.
pip install --upgrade pip
pip install --index-url https://download.pytorch.org/whl/cu128 \
    torch==2.7.1+cu128 torchvision==0.22.1+cu128

pip install -r requirements.txt
pip install -e .
```

### 3. Set up CUT3R

Build the CUDA extension:

```bash
cd CUT3R/src/croco/models/curope
CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH pip install --no-build-isolation .
cd ../../../../../
```

Download the checkpoint:

```bash
gdown 1Asz-ZB3FfpzZYwunhQvNPZEUA8XUNAYD \
    -O CUT3R/src/cut3r_512_dpt_4_64.pth
```

The inference code has been tested with:
- Ubuntu 24.04.4 LTS, Python 3.10, PyTorch 2.7.1+cu128 (CUDA 12.8), NVIDIA GeForce RTX 5090.

## 📥 Model Weights

The Loc3R-VLM model weights can be found on Hugging Face [here](https://huggingface.co/kevinqu7/loc3r-vlm-llava). You can also download them using this command:

```bash
# Download model weights from Hugging Face
git lfs install
git clone https://huggingface.co/kevinqu7/loc3r-vlm-llava
```

## 📂 Data Preparation

Please refer to **[here](scripts/preprocessing/README.md)** for detailed instructions on data preprocessing for both evaluation and training.

## 📈 Evaluation on Benchmarks

Set the checkpoint path and dataset root:

```bash
export CKPT=loc3r-vlm-llava   # path to the downloaded checkpoint
export DATA_ROOT=data         # directory containing the datasets
```

Then launch inference and evaluation. Predictions and metrics are written to `results/`.

### 3D Question Answering

```bash
bash scripts/eval/eval_scanqa.sh
bash scripts/eval/eval_sqa3d.sh
bash scripts/eval/eval_vsibench.sh

# Beacon3D and MSR3D score their predictions with a GPT judge
export OPENAI_API_KEY=<your_api_key>
bash scripts/eval/eval_msr3d.sh
bash scripts/eval/eval_beacon3d.sh
```

### Language-based Localization

```bash
bash scripts/eval/eval_sqa3d_localization.sh
```

The model receives RGB frames and a natural language description of a situation and predicts the position and orientation of the agent.

To inspect one result after inference, open an interactive visualization on the
ScanNet mesh. 

```bash
python loc3r_vlm/eval/eval_sqa3d_localization.py \
    --pred_json_path "results/$(basename "$CKPT")/sqa3d_localization_predictions.json" \
    --data-root "$DATA_ROOT" \
    --visualize-question-id 220602000002
```

## 🏋️ Training

Training was originally conducted on Microsoft Azure ML using 16xV100 GPUs (32GB VRAM) with FP16 precision and PyTorch SDPA attention. We adapted the training code to also run seamlessly on newer GPU architectures (e.g., using FlashAttention-2 and BF16).

### 1. Install Training Dependencies

```bash
pip install -r requirements_train.txt
```

### 2. Prepare Training Data

Prepare the required training target artifacts following **[these instructions](scripts/preprocessing/README.md)**.

### 3. Launch Training

```bash
# Default: 8 GPUs, SDPA attention, FP16 precision
bash scripts/train/train_loc3r.sh 8

# On newer GPUs (Ampere/Hopper/Blackwell), you can enable FlashAttention-2 and BF16:
ATTN=flash_attention_2 PRECISION=bf16 bash scripts/train/train_loc3r.sh 8
```

## ☑️ Todo List
- [x] Release model weights & evaluation code
- [x] Release training code
- [x] Release data preprocessing code


## 🙏 Acknowledgements
We would like to thank the following works for their valuable contributions:

- [LLaVA-NeXT](https://github.com/LLaVA-VL/LLaVA-NeXT) and [VLM-3R](https://github.com/vita-group/vlm-3r): the codebases our work builds upon.
- [CUT3R](https://github.com/CUT3R/CUT3R): provides the camera tokens used by our model.
- [ScanQA](https://github.com/ATR-DBI/ScanQA), [SQA3D](https://github.com/SilongYong/SQA3D), [MSQA](https://github.com/MSR3D/MSR3D), [Beacon3D](https://github.com/beacon-3d/Beacon3D), [VSI-Bench](https://github.com/vision-x-nyu/thinking-in-space): training datasets and evaluation benchmarks.

## 📜 License

The Loc3R-VLM code is released under the Apache License 2.0. CUT3R, which supplies the camera-pose priors, is licensed CC BY-NC-SA 4.0.

## 🎓 Citation

If you find our work useful, please consider citing:

```bibtex
@article{qu2026loc3rvlm, 
    title={Loc3R-VLM: Language-based Localization and 3D Reasoning with Vision-Language Models},
    author={Kevin Qu and Haozhe Qi and Mihai Dusmanu and Mahdi Rad and Rui Wang and Marc Pollefeys}, 
    journal={arXiv preprint arXiv:2603.18002}, 
    year={2026} 
}
```
