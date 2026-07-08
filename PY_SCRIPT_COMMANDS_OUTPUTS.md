# MovingDroneCrowd Python 脚本命令与输出目录说明

本文档整理当前仓库中主要 Python 脚本的功能、常用命令、输出目录、文件名前缀、生成的图片/视频/结果文件。

项目源地址：[fyw1999/MovingDroneCrowd](https://github.com/fyw1999/MovingDroneCrowd)

本地代码根目录：

```text
D:\MovingDroneCrowd-main\MovingDroneCrowd-main
```

云端 README/脚本默认代码根目录通常是：

```text
/workspace/MovingDroneCrowd-main
```

> 说明：本文档只描述脚本用法和输出规则，不代表所有命令都需要跑。训练/测试前请先确认数据集路径、权重路径和 GPU 编号。

## 0. 基础配置文件

### `config.py`

功能：训练主配置。没有独立运行命令，供 `train.py`、模型构建和部分脚本读取。

关键字段：

```python
cfg.MODEL = "GD3A"              # "GD3A" 或 "SDNet"
cfg.NAME = "mdc++_vgg16"        # 实验名的一部分
cfg.DATASET = "MovingDroneCrowd"
cfg.encoder = "VGG16_FPN"       # VGG16_FPN / ResNet_50_FPN / PCPVT(SDNet)
cfg.GPU_ID = "3,4,6,7"

# GD3A
cfg.global_counter = "STEERER"  # "STEERER" 或 "customed"
cfg.pre_trained_global_counter = ""
cfg.down_scale = 8
cfg.filter_thre = 0.005
cfg.matched_thre = 0.1
cfg.top_k = 9

# SDNet
cfg.PRE_TRAIN_COUNTER = ""
```

训练输出命名规则：

```text
cfg.EXP_NAME = <当前时间>_<DATASET>_<LR_Base>_<NAME>
cfg.EXP_PATH = ./exp/<DATASET>
```

例如：

```text
./exp/MovingDroneCrowd/06-11_20-30_MovingDroneCrowd_5e-05_mdc++_vgg16/
```

### `cusdatasets/setting/MovingDroneCrowd.py`

功能：MovingDroneCrowd / MovingDroneCrowd++ 数据配置。没有独立运行命令。

关键字段：

```python
cfg_data.DATA_PATH = "/workspace/MovingDroneCrowd-main/MovingDroneCrowd++/"
cfg_data.TRAIN_LST = "train.txt"
cfg_data.VAL_LST = "val.txt"
cfg_data.TEST_LST = "test.txt"
cfg_data.TRAIN_SIZE = (768, 1024)
cfg_data.TEST_MAX_LONG = 1920
cfg_data.TEST_MAX_SHORT = 1080
cfg_data.DEN_FACTOR = 200.
cfg_data.TRAIN_BATCH_SIZE = 4
cfg_data.VAL_FRAME_INTERVALS = 4
```

数据集预期结构：

```text
MovingDroneCrowd++/
  frames/
    scene_1/
      1/
        1.jpg
        2.jpg
  annotations/
    scene_1/
      1.csv
  train.txt
  val.txt
  test.txt
  scene_labels.txt
```

## 1. 训练脚本

### `train.py`

功能：训练 `SDNet` 或 `GD3A`。

训练前需要改：

- `config.py` 中的 `MODEL`、`NAME`、`DATASET`、`encoder`、`GPU_ID`。
- `cusdatasets/setting/MovingDroneCrowd.py` 中的 `DATA_PATH`。
- GD3A 需要设置 `cfg.global_counter` 和 `cfg.pre_trained_global_counter`。
- SDNet 可设置 `cfg.PRE_TRAIN_COUNTER`。

单机单进程训练：

```bash
python train.py
```

多卡分布式训练：

```bash
torchrun --master_port 29515 --nproc_per_node=4 train.py
```

GD3A 推荐配置示例：

```python
cfg.MODEL = "GD3A"
cfg.encoder = "VGG16_FPN"
cfg.global_counter = "STEERER"
cfg.pre_trained_global_counter = "./pretrained/GD3A_pre_trained_global_counter_STEERER_MDC++_ep_201_mae_13.5_mse_19.1.pth"
cfg.LR_Base = 5e-5
cfg.LR_Thre = 1e-4
cfg.WEIGHT_DECAY = 1e-5
cfg.MAX_EPOCH = 20
cfg.VAL_INTERVAL = 2
cfg.START_VAL = 1
```

SDNet 推荐配置示例：

```python
cfg.MODEL = "SDNet"
cfg.encoder = "VGG16_FPN"
cfg.PRE_TRAIN_COUNTER = "/path/to/SDNet_pre_trained_counter_MDC++_VGG16_FPN_ep_150_downscale_16.pth"
cfg.LR_Base = 1e-5
cfg.WEIGHT_DECAY = 1e-6
cfg.MAX_EPOCH = 120
cfg.VAL_INTERVAL = 10
cfg.START_VAL = 20
```

训练输出目录：

```text
./exp/<DATASET>/<EXP_NAME>/
```

主要输出文件：

```text
<EXP_NAME>.txt                         # 训练配置和日志
events.out.tfevents.*                  # TensorBoard 日志
code/                                  # 当前代码快照
best_model.pth                         # 当前主指标最优模型
latest_state.pth                       # 断点续训状态
ep_<epoch>_iter_<iter>_mae_...pth       # 每次验证保存的快照
training_visual/<rank>_<iter>_visual.jpg
val_visual/<scene>/<rank>_<epoch>_visual.tiff
```

生成图片说明：

- `training_visual/*.jpg`：训练中每 100 iteration 保存一次可视化。
- `val_visual/**/*.tiff`：验证时保存大图，包含原图、GT/Pred global density、shared density、in/out density 等。

训练结果返回：

- 控制台打印 loss、learning rate、匹配指标、计数误差。
- `best_model.pth` 和 `latest_state.pth` 是后续 `test.py` / `DVTracker.py` 的常用输入。

## 2. MovingDroneCrowd++ 计数测试脚本

### `test.py`

功能：在 MovingDroneCrowd / MovingDroneCrowd++ 上测试 `SDNet` 或 `GD3A` 的视频个体计数结果。

GD3A 测试命令：

```bash
python test.py \
  --MODEL GD3A \
  --DATASET MovingDroneCrowd \
  --model_path ./pretrained/GD3A_MDC++_best_model_VGG16.pth \
  --counter STEERER \
  --pre_trained_counter_path "./pretrained/GD3A_pre_trained_global_counter_STEERER_MDC++_ep_201_mae_13.5_mse_19.1.pth" \
  --output_dir test_results \
  --test_name gd3a_vgg16 \
  --test_interval 4 \
  --test_split test \
  --GPU_ID 0
```

SDNet 测试命令：

```bash
python test.py \
  --MODEL SDNet \
  --DATASET MovingDroneCrowd \
  --model_path /path/to/sdnet_model.pth \
  --output_dir test_results \
  --test_name sdnet_vgg16 \
  --test_interval 4 \
  --test_split test \
  --GPU_ID 0
```

保存可视化：

```bash
python test.py \
  --MODEL GD3A \
  --DATASET MovingDroneCrowd \
  --model_path ./pretrained/GD3A_MDC++_best_model_VGG16.pth \
  --counter STEERER \
  --pre_trained_counter_path "./pretrained/GD3A_pre_trained_global_counter_STEERER_MDC++_ep_201_mae_13.5_mse_19.1.pth" \
  --output_dir test_results \
  --test_name gd3a_vgg16_visual \
  --test_interval 4 \
  --test_visual True \
  --GPU_ID 0
```

输出目录命名规则：

```text
GD3A:
test_results/<DATASET>/GD3A_<test_name>_<test_split>_<test_interval>_<counter_ep>_<assoc_ep>/

SDNet:
test_results/<DATASET>/SDNet_<test_name>_<test_split>_<test_interval>_<assoc_ep>/
```

其中：

- `counter_ep` 从 `--pre_trained_counter_path` 文件名中提取 `ep_xxx`，没有则为 `best_model`。
- `assoc_ep` 从 `--model_path` 文件名中提取 `ep_xxx`，没有则为 `best_model`。

示例输出目录：

```text
test_results/MovingDroneCrowd/GD3A_gd3a_vgg16_test_4_ep_201_best_model/
```

主要输出文件：

```text
results.txt
<scene>/<clip>/0_0_visual.tiff        # 仅 --test_visual True 时生成
```

`results.txt` 内容：

```text
====================all====================
MAE: xx.xx, MSE: xx.xx  WRAE: xx.xx WIAE: xx.xx WOAE: xx.xx
====================density0====================
...
Pre vs GT: tensor(...)
mae: xx.xx, mse: xx.xx
```

可视化 TIFF 内容：

- 原图。
- GT / Pred global density。
- GT / Pred shared density。
- GT / Pred inflow density。
- GT / Pred outflow density。

## 3. VSCrowd / SENSE 测试脚本

### `test_VSCrowd.py`

功能：在 VSCrowd / SENSE 数据集上测试 `GD3A` 或 `SDNet`。整体逻辑与 `test.py` 类似，但读取的是 `cusdatasets/setting/SENSE.py` 和 `scene_label.txt`。

常用命令：

```bash
python test_VSCrowd.py \
  --MODEL GD3A \
  --DATASET SENSE \
  --model_path /path/to/gd3a_sense_model.pth \
  --counter customed \
  --pre_trained_counter_path /path/to/GD3A_pre_trained_global_counter_VGG16_FPN_VSCrowd_kernel_size_25_epoch_50.pth \
  --output_dir test_results \
  --test_name gd3a_sense \
  --test_interval 15 \
  --test_split test \
  --GPU_ID 0
```

输出目录命名规则：

```text
test_results/SENSE/<test_name>_<test_split>_<test_interval>_<counter_ep>_<assoc_ep>/
```

主要输出文件：

```text
results.txt
<scene>/0_0_visual.tiff        # 仅 --test_visual True 时生成
```

结果指标：

- `all`
- `density0` 到 `density4`
- `MAE / MSE / WRAE / WIAE / WOAE`

## 4. DVTrack 跟踪脚本

### `DVTracker.py`

功能：基于 GD3A 的描述子匹配结果生成跟踪结果。该脚本只支持 `MODEL=GD3A`。

常用命令：

```bash
python DVTracker.py \
  --MODEL GD3A \
  --DATASET MovingDroneCrowd \
  --model_path ./pretrained/GD3A_MDC++_best_model_VGG16.pth \
  --counter STEERER \
  --pre_trained_counter_path "./pretrained/GD3A_pre_trained_global_counter_STEERER_MDC++_ep_201_mae_13.5_mse_19.1.pth" \
  --output_dir test_results \
  --test_name tracker_evaluation \
  --test_interval 4 \
  --test_split test \
  --GPU_ID 0
```

输出目录命名规则：

```text
test_results/<DATASET>/<test_name>_<test_split>_<test_interval>_<counter>_<counter_ep>_<assoc_ep>/
```

示例：

```text
test_results/MovingDroneCrowd/tracker_evaluation_test_4_STEERER_ep_201_best_model/
```

主要输出文件：

```text
results.txt
scene_1/1.txt
scene_1/2.txt
...
```

每个 `scene_x/<clip>.txt` 是 MOT 风格预测文件：

```text
frame,id,x,y,w,h,1,-1,-1,-1
```

注意：

- `frame` 从 1 开始。
- `x,y,w,h` 会按测试时 resize scale 还原回原图尺度。
- `results.txt` 仍然保存计数相关指标。
- 该脚本的核心跟踪类是 `PedestrianTracker`，用 GD3A 的 `matched_results` 将上一帧 ID 传播到下一帧。

## 5. TrackEval 跟踪评估脚本

### `DVTack_evaluation.py`

功能：把 MovingDroneCrowd++ 的 GT 和 `DVTracker.py` 的预测结果转换为 TrackEval 的 MOTChallenge 目录格式，并调用 HOTA / CLEAR / Identity 指标评估。

常用命令：

```bash
python DVTack_evaluation.py \
  --dataset_root /path/to/MovingDroneCrowd++ \
  --pred_root test_results/MovingDroneCrowd/tracker_evaluation_test_4_STEERER_ep_201_best_model \
  --split_file test.txt \
  --interval 4 \
  --fixed_w 20 \
  --fixed_h 20 \
  --temp_dir ./temp_eval_workspace
```

输入：

```text
dataset_root/
  annotations/<scene>/<clip>.csv
  test.txt

pred_root/
  <scene>/<clip>.txt
```

中间输出目录：

```text
temp_eval_workspace/
  data/
    gt/
      mot_challenge/
        MyBench-test/
          scene_1_1/
            gt/gt.txt
            seqinfo.ini
        seqmaps/
          MyBench-test.txt
    trackers/
      mot_challenge/
        MyBench-test/
          MyTracker/
            data/
              scene_1_1.txt
```

评估输出：

- 控制台打印 HOTA、CLEAR、Identity 等指标。
- TrackEval 通常还会在 tracker 输出目录下生成 summary / detailed 结果文件，具体路径由 TrackEval 内部配置决定。

文件名前缀规则：

```text
scene_1/1     -> TrackEval 序列名 scene_1_1
scene_30/3    -> TrackEval 序列名 scene_30_3
```

## 6. 单图、视频 Demo 和可视化脚本

这些脚本主要用于云端演示、调参和结果展示，不是论文训练主流程。

### `test_single_image.py`

功能：对单张图片做 STEERER 密度估计，峰值检测成人头框，保存拼接图。

命令：

```bash
python test_single_image.py \
  --image dataset/test.png \
  --output dataset/test_result.jpg \
  --counter_path "./pretrained/GD3A_pre_trained_global_counter_STEERER_MDC++_ep_201_mae_13.5_mse_19.1.pth" \
  --GPU_ID 0 \
  --max_long 1920 \
  --max_short 1080 \
  --min_distance 10 \
  --threshold_rel 0.15
```

输出：

```text
dataset/test_result.jpg
```

图片内容：

```text
原图 | 检测框结果 | 密度热力图
```

控制台返回：

- 检测人数。
- 密度图最大值。
- 密度图总和。
- 输出图片尺寸。

### `frame_by_frame_demo.py`

功能：逐帧读取视频，每一帧都用 STEERER 做单图计数，再合成带框视频。

命令：

```bash
python frame_by_frame_demo.py \
  --video input.mp4 \
  --output frame_result.mp4 \
  --counter_path "./pretrained/GD3A_pre_trained_global_counter_STEERER_MDC++_ep_201_mae_13.5_mse_19.1.pth" \
  --GPU_ID 0 \
  --max_long 1920 \
  --max_short 1080 \
  --min_distance 10 \
  --threshold_rel 0.15
```

输出：

```text
frame_result.mp4
```

视频内容：

- 原视频帧。
- 绿色检测框。
- 黄色编号。
- 左上角 `Frame <idx> | Count: <count>`。

### `video_demo.py`

功能：离线视频检测和轻量跟踪。脚本会加载 GD3A 权重和 STEERER 计数器，但当前实际逐帧检测主要使用 STEERER 全局密度图，再用 `SimpleTracker` 做位置匹配。

命令：

```bash
python video_demo.py \
  --video /path/to/your/drone_video.mp4 \
  --output output_annotated.mp4 \
  --model_path ./pretrained/GD3A_MDC++_best_model_VGG16.pth \
  --counter_path "./pretrained/GD3A_pre_trained_global_counter_STEERER_MDC++_ep_201_mae_13.5_mse_19.1.pth" \
  --interval 4 \
  --GPU_ID 0 \
  --max_long 1920 \
  --max_short 1080 \
  --threshold_rel 0.1 \
  --min_distance 8
```

输出：

```text
output_annotated.mp4
```

视频内容：

- 检测框。
- 简单跟踪 ID。
- 可选推理耗时显示。

注意：

- `--interval` 控制多少帧做一次推理。
- 该脚本的跟踪不是正式 `DVTracker.py` 评估流程。

### `track_my_video.py`

功能：对自有视频逐帧 STEERER 推理，然后用匈牙利匹配做简单轨迹，输出带轨迹线的视频。

命令：

```bash
python track_my_video.py \
  --video dataset/your_video.mp4 \
  --output track_my_video.mp4 \
  --counter_path "./pretrained/GD3A_pre_trained_global_counter_STEERER_MDC++_ep_201_mae_13.5_mse_19.1.pth" \
  --max_long 1920 \
  --max_short 1080 \
  --min_distance 10 \
  --threshold_rel 0.15 \
  --max_frames 0 \
  --start_frame 0 \
  --fps_out 10 \
  --trail_length 10 \
  --gpu 0
```

输出：

```text
track_my_video.mp4
```

视频内容：

- 彩色 ID。
- 检测框。
- 圆点。
- 最近若干帧轨迹线。
- 左上角 `Frame i/N | Tracked: count`。

注意：

- 该脚本会先把视频帧读入内存，大视频需要注意内存。
- 不生成 MOT txt，不参与 TrackEval。

### `track_video.py`

功能：读取 `DVTracker.py` 生成的 MOT txt 结果，并把它画回数据集帧序列，合成可视化视频。

命令：

```bash
python track_video.py \
  --pred_root test_results/MovingDroneCrowd/tracker_evaluation_test_4_STEERER_ep_201_best_model \
  --dataset MovingDroneCrowd++ \
  --scene scene_1/1 \
  --output track_scene_1_1.mp4 \
  --max_frames 0 \
  --trail_length 10 \
  --fps 10 \
  --box_size 6
```

输入：

```text
--pred_root/<scene>/<clip>.txt
--dataset/frames/<scene>/<clip>/*.jpg
```

输出：

```text
track_scene_1_1.mp4
```

视频内容：

- 当前帧检测框。
- ID。
- 轨迹线。
- 左上角帧号和跟踪人数。

### `vis_boxes.py`

功能：把 GT 标注或 DVTracker 预测结果画成图片，同时生成局部放大图和胶卷拼图。

可视化 GT：

```bash
python vis_boxes.py \
  --mode gt \
  --dataset MovingDroneCrowd++ \
  --split MovingDroneCrowd++/test.txt \
  --output vis_boxes_gt \
  --max_scenes 5 \
  --max_frames 30
```

可视化预测：

```bash
python vis_boxes.py \
  --mode pred \
  --dataset MovingDroneCrowd++ \
  --split MovingDroneCrowd++/test.txt \
  --pred_root test_results/MovingDroneCrowd/tracker_evaluation_test_4_STEERER_ep_201_best_model \
  --output vis_boxes_pred \
  --max_scenes 5 \
  --max_frames 30
```

输出目录：

```text
<output>/<mode>_<scene>_<clip>/
```

示例：

```text
vis_boxes_gt/gt_scene_1_1/
vis_boxes_pred/pred_scene_1_1/
```

输出文件：

```text
0001_vis.jpg       # 原图 + 框 + ID + 点
0001_zoom.jpg      # 主图 + 红色虚线 ROI + 右侧局部放大
0002_vis.jpg
0002_zoom.jpg
...
filmstrip.jpg      # 多帧胶卷拼图，至少 5 帧时生成
```

注意：

- 脚本默认 `--split test.txt` 是相对当前工作目录读取；云端更建议传绝对路径或 `MovingDroneCrowd++/test.txt`。
- GT 的 CSV 帧号从 0 开始，图片从 1.jpg 开始；脚本内部用了 `frame_offset=-1` 对齐。

### `run_video_demo.py`

功能：把某个数据集帧序列合成视频，然后自动调用 `video_demo.py`。

默认硬编码：

```python
scene = "scene_1"
clip = "1"
frame_dir = "MovingDroneCrowd++/frames/scene_1/1"
video_path = "dataset/scene_1_1.mp4"
output_path = "dataset/scene_1_1_result.mp4"
```

命令：

```bash
python run_video_demo.py
```

输出：

```text
dataset/scene_1_1.mp4           # 由帧序列合成的原始视频
dataset/scene_1_1_result.mp4    # video_demo.py 处理后的视频
```

### `analyze_density.py`

功能：调试单张图片密度图阈值和峰值参数。该脚本输入和权重路径是硬编码的。

命令：

```bash
python analyze_density.py
```

硬编码输入：

```text
dataset/test.png
./pretrained/GD3A_pre_trained_global_counter_STEERER_MDC++_ep_201_mae_13.5_mse_19.1.pth
```

输出：

- 不保存文件。
- 控制台打印不同 `threshold_rel` 和 `min_distance` 下的检测人数。
- 打印密度值百分位和低密度区域贡献。

### `debug_density.py`

功能：比较单图方式和视频第一帧方式得到的密度图统计。输入路径硬编码。

命令：

```bash
python debug_density.py
```

硬编码输入：

```text
dataset/a0efd725418009ad3b7838f4eb6b3ec4.png
dataset/13423250_3840_2160_30fps.mp4
```

输出：

- 不保存文件。
- 控制台打印 shape、max、sum、threshold_abs。

## 7. 云端平台后端脚本

### `platform_backend/run.py`

功能：启动 FastAPI 后端服务。

命令：

```bash
cd platform_backend
python run.py --host 0.0.0.0 --port 8000
```

开发热重载：

```bash
cd platform_backend
python run.py --host 0.0.0.0 --port 8000 --reload
```

API 文档：

```text
http://localhost:8000/docs
```

### `platform_backend/app/api/video.py`

功能：视频/图片上传、分析、下载、WebSocket 进度接口。

主要接口：

```text
POST /api/v1/video/upload
POST /api/v1/video/analyze
GET  /api/v1/video/task/{task_id}
GET  /api/v1/video/result/{task_id}
GET  /api/v1/video/list
GET  /api/v1/video/download/{task_id}

POST /api/v1/video/image/upload
POST /api/v1/video/image/analyze
GET  /api/v1/video/image/result/{image_id}
WS   /api/v1/video/ws/{task_id}
```

上传输出：

```text
platform_backend/app/uploads/<原文件名>
platform_backend/app/uploads/img_<uuid>.<ext>
```

### `platform_backend/app/services/inference_service.py`

功能：平台推理服务。当前实际接入的是 `MODE_COUNTING`，也就是逐帧 STEERER 计数。

视频任务输出：

```text
platform_backend/results/<task_id>_result.mp4
platform_backend/results/<task_id>_result.json
```

路径注意：

- `platform_backend/app/config.py` 中的 `RESULT_DIR` 是 `platform_backend/app/results`。
- `platform_backend/app/services/inference_service.py` 中的 `RESULT_DIR` 是 `platform_backend/results`。
- 当前推理服务实际写入 `platform_backend/results`，但 `/download/{task_id}` 和静态挂载按 `platform_backend/app/results` 查找。部署时建议统一这两个路径，否则可能出现“推理完成但下载接口找不到视频”的情况。

JSON 内容：

```json
{
  "task_id": "...",
  "video_path": "...",
  "output_video": "...",
  "fps": 30.0,
  "total_frames": 100,
  "width": 1920,
  "height": 1080,
  "total_time": 12.3,
  "frames": [
    {
      "frame": 1,
      "count": 35,
      "peaks": [[x, y]]
    }
  ]
}
```

单图任务输出：

```text
platform_backend/results/<image_id>_result.jpg
```

注意：

- API 里有 `mode=tracking`，但当前返回“暂未接入，请使用 counting 模式”。
- `load_gd3a()` 是为后续 tracking 接入预留的，不是当前平台主流程。

## 8. 前端平台命令

虽然这部分不是 Python，但部署平台时会用到。

安装依赖：

```bash
cd platform_frontend
npm install
```

开发启动：

```bash
cd platform_frontend
npm run dev
```

构建：

```bash
cd platform_frontend
npm run build
```

输出：

```text
platform_frontend/dist/
```

Vite 代理规则：

```text
/api     -> http://localhost:8000
/uploads -> http://localhost:8000
/results -> http://localhost:8000
```

## 9. 数据准备/旧工具脚本

这些文件多数含有硬编码本地路径，建议作为参考，不直接在云端主流程中使用。

### `cusdatasets/dataset_prepare/train_val_divide.py`

功能：为旧数据集 HT21 生成 `train.txt`、`val.txt`、`test.txt`。

命令：

```bash
python cusdatasets/dataset_prepare/train_val_divide.py
```

硬编码路径：

```python
Root = "/media/E/ht/dataset/HT21"
```

输出：

```text
<Root>/train.txt
<Root>/val.txt
<Root>/test.txt
```

### `cusdatasets/dataset_prepare/scene_label.py`

功能：基于 `info.json` 和 `new_label.txt` 生成 `scene_label.txt`。

命令：

```bash
python cusdatasets/dataset_prepare/scene_label.py
```

硬编码路径：

```python
root = "T:\\CVPR2022"
```

输出：

```text
T:\CVPR2022\scene_label.txt
```

### `cusdatasets/dataset_prepare/video_vis.py`

功能：旧数据集可视化和统计脚本，默认 `__main__` 会执行 `SensorCrowd()` 和 `Infor_statistics()`。

命令：

```bash
python cusdatasets/dataset_prepare/video_vis.py
```

硬编码路径：

```python
video_path = "E:/netdisk\\SenseCrowd/video_ori"
label_path = "E:/netdisk\\SenseCrowd/label_list_all_rmInvalid"
```

输出：

- `info.json`
- 可能弹出 OpenCV 窗口。
- 可能绘制 matplotlib 直方图。

建议：云端部署时不要直接运行，除非先改硬编码路径。

## 10. 目录和文件反查表

看到这些文件时，可以按下表判断来源。

| 文件/目录 | 生成脚本 | 含义 |
| --- | --- | --- |
| `exp/<DATASET>/<EXP_NAME>/best_model.pth` | `train.py` | 验证主指标最优权重 |
| `exp/<DATASET>/<EXP_NAME>/latest_state.pth` | `train.py` | 断点续训状态 |
| `exp/<DATASET>/<EXP_NAME>/ep_*_iter_*.pth` | `train.py` | 每次验证保存的模型快照 |
| `exp/<DATASET>/<EXP_NAME>/training_visual/*.jpg` | `train.py` | 训练中密度图可视化 |
| `exp/<DATASET>/<EXP_NAME>/val_visual/**/*.tiff` | `train.py` | 验证集大图可视化 |
| `test_results/<DATASET>/GD3A_*/results.txt` | `test.py` | GD3A 计数指标 |
| `test_results/<DATASET>/SDNet_*/results.txt` | `test.py` | SDNet 计数指标 |
| `test_results/<DATASET>/*/<scene>/<clip>.txt` | `DVTracker.py` | MOT 风格跟踪预测 |
| `temp_eval_workspace/data/gt/...` | `DVTack_evaluation.py` | TrackEval GT 临时目录 |
| `temp_eval_workspace/data/trackers/...` | `DVTack_evaluation.py` | TrackEval 预测临时目录 |
| `*_result.jpg` | `test_single_image.py` 或平台图片接口 | 单图检测结果 |
| `frame_result*.mp4` | `frame_by_frame_demo.py` | 逐帧计数视频 |
| `track_*.mp4` | `track_my_video.py` 或 `track_video.py` | 跟踪可视化视频 |
| `vis_boxes*/**/*_vis.jpg` | `vis_boxes.py` | 标注框/ID 可视化 |
| `vis_boxes*/**/*_zoom.jpg` | `vis_boxes.py` | 局部放大可视化 |
| `vis_boxes*/**/filmstrip.jpg` | `vis_boxes.py` | 胶卷拼图 |
| `platform_backend/results/<task_id>_result.mp4` | 平台后端 | Web 视频分析结果 |
| `platform_backend/results/<task_id>_result.json` | 平台后端 | 每帧人数和峰值坐标 |

## 11. 推荐云端执行顺序

如果只是部署演示平台：

```bash
cd /workspace/MovingDroneCrowd-main
pip install -r requirements.txt

cd platform_backend
pip install -r requirements.txt
python run.py --host 0.0.0.0 --port 8000
```

另开终端：

```bash
cd /workspace/MovingDroneCrowd-main/platform_frontend
npm install
npm run dev
```

如果要跑论文测试：

```bash
cd /workspace/MovingDroneCrowd-main
python test.py \
  --MODEL GD3A \
  --DATASET MovingDroneCrowd \
  --model_path ./pretrained/GD3A_MDC++_best_model_VGG16.pth \
  --counter STEERER \
  --pre_trained_counter_path "./pretrained/GD3A_pre_trained_global_counter_STEERER_MDC++_ep_201_mae_13.5_mse_19.1.pth" \
  --output_dir test_results \
  --test_name gd3a_vgg16 \
  --test_interval 4 \
  --GPU_ID 0
```

如果要跑正式跟踪评估：

```bash
python DVTracker.py \
  --MODEL GD3A \
  --DATASET MovingDroneCrowd \
  --model_path ./pretrained/GD3A_MDC++_best_model_VGG16.pth \
  --counter STEERER \
  --pre_trained_counter_path "./pretrained/GD3A_pre_trained_global_counter_STEERER_MDC++_ep_201_mae_13.5_mse_19.1.pth" \
  --output_dir test_results \
  --test_name tracker_evaluation \
  --test_interval 4 \
  --GPU_ID 0

python DVTack_evaluation.py \
  --dataset_root /workspace/MovingDroneCrowd-main/MovingDroneCrowd++ \
  --pred_root test_results/MovingDroneCrowd/tracker_evaluation_test_4_STEERER_ep_201_best_model \
  --split_file test.txt \
  --interval 4
```
