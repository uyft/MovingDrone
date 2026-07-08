"""
推理服务 —— 核心引擎
封装 frame_by_frame_demo.py 逻辑，提供可调用接口

支持两种模式:
  MODE_COUNTING  → 逐帧 STEERER 密度估计 + 峰值检测
  MODE_TRACKING  → GD³A + DVTrack 个体跟踪（后续接入）

注意: 重型依赖（torch/cv2/skimage）全部延迟加载，避免路由导入时 500
"""
import os
import sys
import time
import json
import uuid
import threading
from enum import Enum

# ============================================================
#  基础配置（不依赖重型库，可在导入期安全计算）
# ============================================================
GPU_ID = "0"
MAX_LONG = 1920
MAX_SHORT = 1080
MIN_DISTANCE = 10
THRESHOLD_REL = 0.15

# BASE_DIR: 从 platform_backend/app/services/ 往上推 2 层 → platform_backend/
_UPLOAD_BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
UPLOAD_DIR = os.path.join(_UPLOAD_BASE, "uploads")
RESULT_DIR = os.path.join(_UPLOAD_BASE, "results")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# ============================================================
#  延迟初始化标志
# ============================================================
_heavy_loaded = False


def _init_heavy():
    """首次调用时加载所有重型依赖 + 算法路径"""
    global _heavy_loaded, _mdc_cfg, cv2, torch, F, np, Image, standard_transforms, peak_local_max
    global _ALGORITHM_PATH, COUNTER_WEIGHT, GD3A_WEIGHT

    if _heavy_loaded:
        return
    _heavy_loaded = True

    import cv2 as _cv2; globals()["cv2"] = _cv2
    import torch as _torch; globals()["torch"] = _torch
    import torch.nn.functional as _F; globals()["F"] = _F
    import numpy as _np; globals()["np"] = _np
    from PIL import Image as _Image; globals()["Image"] = _Image
    import torchvision.transforms as _tt; globals()["standard_transforms"] = _tt
    from skimage.feature import peak_local_max as _plm; globals()["peak_local_max"] = _plm

    # 算法根目录：从 platform_backend/app/services/inference_service.py 往上推 4 层到项目根
    _ALGORITHM_PATH = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    if _ALGORITHM_PATH not in sys.path:
        sys.path.insert(0, _ALGORITHM_PATH)

    from cusdatasets.setting.MovingDroneCrowd import cfg_data as _mdc
    globals()["_mdc_cfg"] = _mdc

    COUNTER_WEIGHT = os.path.join(_ALGORITHM_PATH,
        "pretrained/GD3A_pre_trained_global_counter_STEERER_MDC++_ep_201_mae_13.5_mse_19.1.pth")
    GD3A_WEIGHT = os.path.join(_ALGORITHM_PATH,
        "pretrained/GD3A_MDC++_best_model_VGG16.pth")

    # 构建图像预处理器
    _mean_std = _mdc_cfg.MEAN_STD
    globals()["_img_transform"] = standard_transforms.Compose([
        standard_transforms.ToTensor(),
        standard_transforms.Normalize(*_mean_std)
    ])


class TaskMode(str, Enum):
    COUNTING = "counting"
    TRACKING = "tracking"

MODE_COUNTING = TaskMode.COUNTING
MODE_TRACKING = TaskMode.TRACKING


# ============================================================
#  全局模型单例（只加载一次，线程安全）
# ============================================================
_counter = None
_gd3a_model = None
_model_lock = threading.Lock()
_device = None


def _get_device():
    global _device
    if _device is None:
        _init_heavy()
        os.environ["CUDA_VISIBLE_DEVICES"] = GPU_ID
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[InferenceService] 设备: {_device}")
    return _device


def load_counter():
    """加载 STEERER 全局密度估计器"""
    global _counter
    if _counter is not None:
        return _counter

    _init_heavy()  # 延迟加载重型依赖

    with _model_lock:
        if _counter is not None:
            return _counter

        print("[InferenceService] 加载 STEERER 计数器...")
        from model.density_estimator.STEERER.build_counter import Baseline_Counter as STEERER
        from mmcv import Config

        counter_config = Config.fromfile(os.path.join(
            _ALGORITHM_PATH, "model/density_estimator/STEERER/configs/MDC.py"))

        device = _get_device()
        _counter = STEERER(
            counter_config.network,
            counter_config.dataset.den_factor,
            counter_config.train.route_size
        ).to(device)

        sd = torch.load(COUNTER_WEIGHT, map_location="cpu")
        clean = {}
        for k, v in sd.items():
            while k.startswith("module."):
                k = k[7:]
            clean[k] = v
        _counter.load_state_dict(clean, strict=True)
        _counter.eval()
        print(f"[InferenceService] STEERER 加载完成")
        return _counter


def load_gd3a():
    """加载 GD³A 完整模型（预留，用于 MODE_TRACKING）"""
    global _gd3a_model
    if _gd3a_model is not None:
        return _gd3a_model

    _init_heavy()  # 延迟加载重型依赖

    with _model_lock:
        if _gd3a_model is not None:
            return _gd3a_model

        print("[InferenceService] 加载 GD³A 模型...")
        from model.VIC import Video_Counter
        from config import cfg as model_cfg

        model_cfg.MODEL = "GD3A"
        model_cfg.global_counter = "STEERER"
        model_cfg.encoder = "VGG16_FPN"

        device = _get_device()
        _gd3a_model = Video_Counter(model_cfg).to(device)
        sd = torch.load(GD3A_WEIGHT, map_location="cpu")
        clean = {}
        for k, v in sd.items():
            while k.startswith("module."):
                k = k[7:]
            clean[k] = v
        _gd3a_model.load_state_dict(clean, strict=False)
        _gd3a_model.eval()
        print(f"[InferenceService] GD³A 加载完成")
        return _gd3a_model


# ============================================================
#  图像预处理器
# ============================================================
# _img_transform 在 _init_heavy() 中延迟构建


def preprocess_frame(frame_bgr, max_long=MAX_LONG, max_short=MAX_SHORT):
    """单帧预处理: BGR → RGB → resize → normalize → pad → tensor"""
    _init_heavy()
    img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)
    w, h = img_pil.size

    # 等比缩放
    scale = 1.0
    scale_long = max_long / max(w, h) if max(w, h) > 0 else 1
    scale_short = max_short / min(w, h) if min(w, h) > 0 else 1
    if scale_long < 1 or scale_short < 1:
        scale = min(scale_long, scale_short)
        new_w, new_h = int(w * scale), int(h * scale)
        img_pil = img_pil.resize((new_w, new_h), Image.LANCZOS)

    # 转 tensor + normalize
    tensor = _img_transform(img_pil).unsqueeze(0)  # [1, C, H, W]
    _, _, th, tw = tensor.shape

    # pad 到 32 的倍数
    pad_h = (32 - th % 32) % 32
    pad_w = (32 - tw % 32) % 32
    if pad_h > 0 or pad_w > 0:
        tensor = F.pad(tensor, (0, pad_w, 0, pad_h), "constant")

    return tensor, (th, tw), (pad_h, pad_w), scale


def extract_peaks(density_map, original_hw, pad_hw, scale):
    """从密度图中提取峰值坐标（还原到原始分辨率）"""
    _init_heavy()
    th, tw = original_hw
    pad_h, pad_w = pad_hw

    # 上采样
    den = F.interpolate(density_map, size=(th + pad_h, tw + pad_w),
                        mode='bilinear', align_corners=False)[0, 0]
    if pad_h > 0 or pad_w > 0:
        den = den[:th, :tw]
    den_np = den.cpu().numpy()

    # 峰值检测
    threshold_abs = den_np.max() * THRESHOLD_REL
    peaks = peak_local_max(den_np, min_distance=MIN_DISTANCE,
                           threshold_abs=threshold_abs)
    peaks_xy = peaks[:, ::-1].astype(np.float32)  # (x, y)
    if scale != 1.0:
        peaks_xy = peaks_xy / scale  # 还原到原始分辨率

    return peaks_xy, den_np


def draw_result(frame_bgr, peaks_xy, frame_idx, count):
    """在帧上绘制检测框 + 人数统计"""
    _init_heavy()
    vis = frame_bgr.copy()
    fh, fw = vis.shape[:2]
    box_size = 16

    for i, (x, y) in enumerate(peaks_xy):
        x, y = int(x), int(y)
        # 绿色检测框
        cv2.rectangle(vis,
                      (max(0, x - box_size // 2), max(0, y - box_size // 2)),
                      (min(fw, x + box_size // 2), min(fh, y + box_size // 2)),
                      (0, 255, 0), 2)
        cv2.putText(vis, str(i + 1), (x - 8, y - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

    # 左上角帧号 + 人数
    cv2.putText(vis, f"Frame {frame_idx} | Count: {count}",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
    return vis


# ============================================================
#  任务管理
# ============================================================
_task_store: dict = {}     # task_id → {"status", "progress", "message", ...}
_result_store: dict = {}   # task_id → TaskResult dict
_progress_callbacks: dict = {}  # task_id → callback(progress_dict)


def create_task(mode=TaskMode.COUNTING):
    """创建新任务，返回 task_id"""
    task_id = str(uuid.uuid4())[:8]
    _task_store[task_id] = {
        "status": "pending",
        "progress": 0,
        "message": "等待处理",
        "mode": mode,
    }
    return task_id


def get_task_status(task_id):
    """查询任务进度"""
    return _task_store.get(task_id, None)


def get_task_result(task_id):
    """查询任务结果"""
    return _result_store.get(task_id, None)


def list_tasks():
    """列出所有历史任务"""
    tasks = []
    for tid, t in _task_store.items():
        item = {"task_id": tid, **t}
        if tid in _result_store:
            item["result"] = _result_store[tid]
        tasks.append(item)
    return sorted(tasks, key=lambda x: x.get("created_at", ""), reverse=True)


def register_progress_callback(task_id, callback):
    """注册 WebSocket 进度回调"""
    _progress_callbacks[task_id] = callback


def unregister_progress_callback(task_id):
    """取消注册"""
    _progress_callbacks.pop(task_id, None)


def _emit_progress(task_id):
    """向 WebSocket 推送进度"""
    cb = _progress_callbacks.get(task_id)
    if cb and task_id in _task_store:
        cb(_task_store[task_id])


# ============================================================
#  推理任务执行
# ============================================================
def run_counting(task_id, video_path):
    """
    执行人群计数任务（同步，调用方需开线程）
    
    参数:
        task_id: 任务ID
        video_path: 输入视频绝对路径
    
    返回:
        dict: {output_video, total_frames, total_time, frames[...]}
    """
    t = _task_store[task_id]
    t["status"] = "running"
    t["progress"] = 0
    t["message"] = "加载模型..."
    _emit_progress(task_id)

    # 加载模型
    counter = load_counter()
    device = _get_device()

    # 打开视频
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        t["status"] = "failed"
        t["message"] = f"无法打开视频: {video_path}"
        _emit_progress(task_id)
        return None

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # 输出路径
    output_video = os.path.join(RESULT_DIR, f"{task_id}_result.mp4")
    output_json = os.path.join(RESULT_DIR, f"{task_id}_result.json")

    t["message"] = f"开始推理, 共 {total_frames} 帧, {width}x{height}"
    _emit_progress(task_id)

    out_writer = None
    frame_idx = 0
    all_frame_counts = []
    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        # 预处理
        tensor, (th, tw), (pad_h, pad_w), scale = preprocess_frame(frame)

        # 推理
        with torch.no_grad():
            density_map = counter(tensor.to(device))

        # 提取峰值
        peaks_xy, _ = extract_peaks(density_map, (th, tw), (pad_h, pad_w), scale)
        count = len(peaks_xy)

        # 绘制结果帧
        vis = draw_result(frame, peaks_xy, frame_idx, count)

        # 写入输出视频 (优先 H.264 浏览器兼容)
        if out_writer is None:
            vh, vw = vis.shape[:2]
            for codec in ('avc1', 'mp4v'):
                fourcc = cv2.VideoWriter_fourcc(*codec)
                out_writer = cv2.VideoWriter(output_video, fourcc, fps, (vw, vh))
                if out_writer.isOpened():
                    print(f"[InferenceService] 使用编码: {codec}")
                    break
            if not out_writer.isOpened():
                raise RuntimeError("无法创建视频写入器，请确认 ffmpeg 已安装")

        out_writer.write(vis)

        # 记录每帧统计
        all_frame_counts.append({
            "frame": frame_idx,
            "count": count,
            "peaks": peaks_xy.tolist() if len(peaks_xy) > 0 else []
        })

        # 更新进度
        progress = int(frame_idx / total_frames * 100)
        t["progress"] = progress
        t["message"] = f"处理中 {frame_idx}/{total_frames}, 当前 {count} 人"
        if frame_idx % 10 == 0:  # 每10帧推送一次，降低开销
            _emit_progress(task_id)

    # 收尾
    cap.release()
    if out_writer:
        out_writer.release()

    elapsed = time.time() - start_time
    t["status"] = "done"
    t["progress"] = 100
    t["message"] = f"完成! 共 {frame_idx} 帧, 耗时 {elapsed:.1f}s"
    _emit_progress(task_id)

    # 保存结果 JSON
    result = {
        "task_id": task_id,
        "video_path": video_path,
        "output_video": output_video,
        "fps": fps,
        "total_frames": frame_idx,
        "width": width,
        "height": height,
        "total_time": round(elapsed, 1),
        "frames": all_frame_counts,
    }
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    _result_store[task_id] = result
    return result


def run_counting_async(task_id, video_path):
    """异步启动计数任务（在后台线程中运行）"""
    t = threading.Thread(
        target=run_counting,
        args=(task_id, video_path),
        daemon=True
    )
    t.start()
    return task_id


# ============================================================
#  单张图片推理
# ============================================================
def run_single_image(image_path):
    """
    对单张图片执行人群计数，返回结果图片路径 + 统计信息

    返回:
        dict: {result_image, count, peaks_count, elapsed}
    """
    start_time = time.time()

    # 加载模型
    counter = load_counter()
    device = _get_device()

    # 读取图片
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"无法读取图片: {image_path}")

    h, w = img.shape[:2]

    # 预处理
    tensor, (th, tw), (pad_h, pad_w), scale = preprocess_frame(img)

    # 推理
    with torch.no_grad():
        density_map = counter(tensor.to(device))

    # 提取峰值
    peaks_xy, _ = extract_peaks(density_map, (th, tw), (pad_h, pad_w), scale)
    count = len(peaks_xy)

    # 绘制结果
    vis = draw_result(img, peaks_xy, 1, count)

    # 保存结果图片
    img_id = str(uuid.uuid4())[:8]
    result_img_path = os.path.join(RESULT_DIR, f"{img_id}_result.jpg")
    cv2.imwrite(result_img_path, vis, [cv2.IMWRITE_JPEG_QUALITY, 95])

    elapsed = round(time.time() - start_time, 2)

    return {
        "image_id": img_id,
        "result_image": result_img_path,
        "original_size": [w, h],
        "count": count,
        "peaks_count": count,
        "elapsed": elapsed,
    }
