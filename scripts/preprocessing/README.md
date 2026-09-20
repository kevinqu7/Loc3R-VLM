# 📂 Data Preparation

## 1. Annotations

We provide the processed annotation files for both training and evaluation on Hugging Face. You can easily download them using the Hugging Face CLI:

```bash
hf download --repo-type dataset kevinqu7/loc3r-vlm-data --local-dir data
```
This will create `data/evaluation/` and `data/training/` with all the necessary JSON files.

*(Note: If you wish to build the annotations from scratch from the original datasets, refer to the [last section](#optional-rebuilding-annotations) below.)*

## 2. Raw Scenes

You will need the raw RGB frames to run the model. Depending on your use case (Evaluation vs. Training), download the datasets:
- **[ScanNet](https://www.scan-net.org/)**: Needed for evaluating ScanQA, SQA3D, MSQA, and Beacon3D, as well as for training.
- **[ScanNet++](https://kaldir.vc.in.tum.de/scannetpp/)**: Needed for training.
- **[ARKitScenes](https://github.com/apple/ARKitScenes)**: Needed for training.

*Note: For VSI-Bench, the datasets are downloaded automatically so no manual preparation is required.*

Organize the datasets following their original structures:
```text
<DATA_ROOT>/
├── scannet/scans/<scene>/
│   ├── color/                                # RGB (required)
│   ├── depth/                                # BEV targets
│   ├── pose/                                 # BEV targets and localization scoring
│   ├── intrinsic/intrinsic_color.txt         # BEV targets
│   ├── <scene>.txt                           # MSQA situation targets
│   └── <scene>_vh_clean.ply                  # Optional for BEV targets
├── scannetpp/data/<scene>/
│   ├── iphone/rgb/
│   ├── iphone/depth/
│   ├── iphone/pose_intrinsic_imu.json
│   └── scans/mesh_aligned_0.05.ply           
└── arkitscenes/raw/<split>/<video-id>/
    ├── vga_wide/
    ├── lowres_depth/
    ├── vga_wide_intrinsics/
    ├── lowres_wide.traj
    └── <video-id>_3dod_mesh.ply              
```

## 3. Extracting Spatial Features (CUT3R)

To accelerate the inference, you can pre-extract spatial features from all your videos beforehand. You can use the provided script for this purpose:

For **evaluation** on the 108 ScanNet scenes (ScanQA, SQA3D, MSQA, Beacon3D), run:
```bash
python scripts/preprocessing/extract_spatial_features.py \
    --data-root data \
    --dataset scannet \
    --cut3r-weights-path CUT3R/src/cut3r_512_dpt_4_64.pth \
    --processor-config-path scripts/preprocessing/preprocessor_config.json \
    --num-frames 32 \
    --num-gpus 1
```

For **training**, you will need to process the full scene list, and repeat for the other datasets (`scannetpp`, `arkitscenes`):
```bash
python scripts/preprocessing/extract_spatial_features.py \
    --data-root data \
    --dataset scannet \
    --scene-list scripts/preprocessing/scene_lists/scannet.txt \
    --cut3r-weights-path CUT3R/src/cut3r_512_dpt_4_64.pth \
    --processor-config-path scripts/preprocessing/preprocessor_config.json \
    --num-frames 32 \
    --num-gpus 1
```

## 4. Targets for Training

If you are only evaluating the model, you can skip this section.

### Situation Targets
The agent pose for localization is provided in the annotations. However, if you need to recompute or add them for a standalone file (e.g. SQA3D or MSQA):
```bash
python scripts/preprocessing/convert_situation_targets.py \
    sqa3d \
    --input_json /path/to/ScanQA_format/SQA_train.json \
    --output_json /path/to/SQA_train_with_targets.json \
    --data-root data
```

### BEV Layout Targets
Compute the targets for the global layout reconstruction loss (from depth, intrinsics, and poses):
```bash
# Arguments: <dataset> <frames per scene>
DATA_ROOT=data bash scripts/preprocessing/compute_bev_patch_targets.sh scannet 32
```
*Repeat for `scannetpp` and `arkitscenes`.*

---

## (Optional) Rebuilding Annotations
We provide the preprocessed annotations in Section 1. If you want to regenerate the annotations from the original source files, you can use the provided scripts. 

### ScanQA
```bash
python scripts/preprocessing/process_scanqa.py --input-dir /path/to/ScanQA/annotations
```

### SQA3D
```bash
python scripts/preprocessing/process_sqa3d.py \
    --input-file /path/to/ScanQA_format/SQA_train.json \
    --questions-file /path/to/sqa_task/balanced/v1_balanced_questions_train_scannetv2.json \
    --data-root data
```

### MSQA
```bash
python scripts/preprocessing/process_msqa.py \
    --data-root data \
    --input-file /path/to/MSR3D/MSQA/msqa_scannet_train.json
```

### Beacon3D
```bash
python scripts/preprocessing/process_beacon3d.py --input-dir /path/to/Beacon3D/annotations
```

### VSI-Bench and VLM-3R
Process each source file separately:
```bash
for f in /path/to/VSI-Train-10k/vsi_train_10k.jsonl \
         /path/to/VLM-3R-DATA/merged_qa_scannet_train.json \
         /path/to/VLM-3R-DATA/merged_qa_scannetpp_train.json \
         /path/to/VLM-3R-DATA/merged_qa_route_plan_train.json; do
    python scripts/preprocessing/process_vsibench.py --input-file "$f" --output-dir data/training
done
```
