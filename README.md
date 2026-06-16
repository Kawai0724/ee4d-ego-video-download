# EE4D / EgoExo4D 下载与可视化

## 0. 路径

```bash
export PROJECT_DIR=/path/to/ee4d_download_pipeline
export DATA_ROOT=/path/to/ee4d
export SMPL_DATA_DIR=/path/to/smpl_data

cd "$PROJECT_DIR"
mkdir -p "$DATA_ROOT/raw_downloads" "$DATA_ROOT/annotations" "$SMPL_DATA_DIR"
```

## 1. 安装依赖

```bash
apt-get update
apt-get install -y ffmpeg unzip git libegl1 libgl1-mesa-glx libgl1-mesa-dri libosmesa6
```

```bash
conda create -n uem python=3.10 -y
conda activate uem
python -m pip install -U pip setuptools wheel
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
python scripts/check_env.py
```

应看到：

```text
Python modules: OK
Command line tools: OK
```

## 2. AWS / EgoExo4D 验证

```bash
aws configure
aws configure list
aws sts get-caller-identity
which egoexo
egoexo --help | head -40
```

应看到：

```text
aws configure list: access_key / secret_key 已配置
aws sts get-caller-identity: 返回 Account / Arn / UserId
which egoexo: 返回 egoexo 可执行文件路径
egoexo --help: 打印 EgoExo4D CLI 帮助
```

## 3. 下载 EE4D

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

```bash
hf download chaitanya100100/uniegomotion \
  ee4d_motion_uniegomotion.zip \
  --repo-type dataset \
  --local-dir "$DATA_ROOT/raw_downloads"

unzip -q "$DATA_ROOT/raw_downloads/ee4d_motion_uniegomotion.zip" \
  -d "$DATA_ROOT/annotations"
```

```bash
hf download chaitanya100100/uniegomotion \
  ee4d_motion.zip \
  --repo-type dataset \
  --local-dir "$DATA_ROOT/raw_downloads"
```

应看到：

```text
$DATA_ROOT/raw_downloads/ee4d_motion_uniegomotion.zip
$DATA_ROOT/raw_downloads/ee4d_motion.zip
$DATA_ROOT/annotations/takes.json
$DATA_ROOT/annotations/uniegomotion/ee_train.pt
$DATA_ROOT/annotations/uniegomotion/ee_val.pt
```

## 4. 创建 take 清单

```bash
cd "$PROJECT_DIR"

python scripts/export_take_lists.py \
  --data_dir "$DATA_ROOT/annotations" \
  --out_dir "$DATA_ROOT" \
  --source processed \
  --splits train val
```

```bash
head -1 "$DATA_ROOT/processed_take_uids.txt" > "$DATA_ROOT/pilot_1_uids.txt"
head -1 "$DATA_ROOT/processed_take_names.txt" > "$DATA_ROOT/pilot_1_names.txt"
```

应看到：

```text
train: 2032 takes
val: 560 takes
all: 2592 unique takes
```

## 5. 下载 EgoExo4D 视频

```bash
python scripts/download_egoexo_batches.py \
  --uids_file "$DATA_ROOT/pilot_1_uids.txt" \
  --out_dir "$DATA_ROOT/egoexo_videos_ego_fullres" \
  --parts takes take_trajectory take_vrs_noimagestream \
  --views ego \
  --chunk_size 1 \
  --num_workers 2 \
  --yes
```

```bash
python scripts/clean_keep_ego.py \
  --data_dir "$DATA_ROOT" \
  --video_dirs "$DATA_ROOT/egoexo_videos_ego_fullres" \
  --delete
```

```bash
find "$DATA_ROOT/egoexo_videos_ego_fullres" -type f -name "*.mp4*" | sort
find "$DATA_ROOT/egoexo_videos_ego_fullres" -type f \( -name "cam*.mp4*" -o -name "ego_preview.mp4" -o -name "aria*_1201-*.mp4" -o -name "aria*_211-*.mp4" \)
```

应看到：

```text
$DATA_ROOT/egoexo_videos_ego_fullres/takes/<take_name>/frame_aligned_videos/<ego_rgb>.mp4
$DATA_ROOT/egoexo_videos_ego_fullres/takes/<take_name>/<aria>_noimagestreams.vrs
$DATA_ROOT/egoexo_videos_ego_fullres/takes/<take_name>/trajectory/
```

第二个 `find` 应无输出。

## 6. 解压 EE4D 标注

```bash
TAKE_NAME=$(cat "$DATA_ROOT/pilot_1_names.txt")

unzip -n -q "$DATA_ROOT/raw_downloads/ee4d_motion.zip" \
  "ee4d_motion/${TAKE_NAME}/*" \
  -d "$DATA_ROOT"
```

应看到：

```text
$DATA_ROOT/ee4d_motion/<take_name>/multiview_optim_2.pkl
$DATA_ROOT/ee4d_motion/<take_name>/bboxes_clean.pkl
$DATA_ROOT/ee4d_motion/<take_name>/aria_extrinsics.json
```

## 7. 整理目录

```bash
python scripts/prepare_data_layout.py \
  --data_dir "$DATA_ROOT" \
  --annotations_dir "$DATA_ROOT/annotations" \
  --videos_dir "$DATA_ROOT/egoexo_videos_ego_fullres" \
  --force
```

应看到：

```text
$DATA_ROOT/takes.json -> $DATA_ROOT/annotations/takes.json
$DATA_ROOT/takes -> $DATA_ROOT/egoexo_videos_ego_fullres/takes
```

## 8. 准备 SMPL-X

```bash
mkdir -p "$SMPL_DATA_DIR/smplx"
cp /path/to/extracted_smplx/models/smplx/SMPLX_*.npz "$SMPL_DATA_DIR/smplx/"
cp /path/to/extracted_smplx/models/smplx/SMPLX_*.pkl "$SMPL_DATA_DIR/smplx/"
```

应看到：

```text
$SMPL_DATA_DIR/smplx/SMPLX_NEUTRAL.npz
$SMPL_DATA_DIR/smplx/SMPLX_NEUTRAL.pkl
```

## 9. 可视化

```bash
export PYOPENGL_PLATFORM=egl
export SMPL_DATA_DIR="$SMPL_DATA_DIR"
TAKE_NAME=$(cat "$DATA_ROOT/pilot_1_names.txt")
```

```bash
python scripts/vis_ee4d_ego.py \
  --data_dir "$DATA_ROOT" \
  --take_name "$TAKE_NAME" \
  --out_dir "$DATA_ROOT/vis_${TAKE_NAME}_ego" \
  --max_frames -1 \
  --overwrite
```

应看到：

```text
$DATA_ROOT/vis_<take_name>_ego/<ego_cam>.mp4
```
