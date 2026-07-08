"""
视频处理 API
注意: inference_service 重型依赖全部延迟导入，避免启动时 500
"""
import os
import uuid
import aiofiles
from fastapi import APIRouter, UploadFile, File, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from app.config import UPLOAD_DIR, RESULT_DIR, ALLOWED_EXTENSIONS, MAX_VIDEO_SIZE_MB
from app.schemas.models import VideoUploadResponse, TaskSubmitResponse

router = APIRouter()


# ============================================================
#  POST /upload  上传视频
# ============================================================
@router.post("/upload", response_model=VideoUploadResponse)
async def upload_video(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        return {"error": f"不支持格式 {ext}, 允许: {ALLOWED_EXTENSIONS}"}

    safe_name = file.filename.replace(" ", "_")
    filepath = os.path.join(UPLOAD_DIR, safe_name)

    async with aiofiles.open(filepath, "wb") as f:
        content = await file.read()
        await f.write(content)

    size_mb = round(os.path.getsize(filepath) / (1024 * 1024), 2)

    return VideoUploadResponse(
        filename=safe_name,
        filepath=filepath,
        size_mb=size_mb,
        task_id="",
    )


# ============================================================
#  POST /analyze  发起分析
# ============================================================
@router.post("/analyze", response_model=TaskSubmitResponse)
async def analyze_video(
    filename: str = Query(..., description="视频文件名"),
    mode: str = Query("counting", description="模式: counting / tracking"),
):
    from app.services.inference_service import (
        create_task, run_counting_async, MODE_COUNTING, MODE_TRACKING
    )

    filepath = os.path.join(UPLOAD_DIR, filename)
    if not os.path.exists(filepath):
        return TaskSubmitResponse(task_id="", status="error", message=f"文件不存在: {filename}")

    if mode not in [MODE_COUNTING, MODE_TRACKING]:
        return TaskSubmitResponse(task_id="", status="error", message=f"未知模式: {mode}")

    task_id = create_task(mode)

    if mode == MODE_COUNTING:
        run_counting_async(task_id, filepath)
    else:
        return TaskSubmitResponse(
            task_id=task_id, status="pending",
            message="MODE_TRACKING 暂未接入，请使用 counting 模式"
        )

    return TaskSubmitResponse(
        task_id=task_id, status="submitted", message="推理任务已提交"
    )


# ============================================================
#  GET /task/{task_id}  查询进度
# ============================================================
@router.get("/task/{task_id}")
async def get_task(task_id: str):
    from app.services.inference_service import get_task_status
    status = get_task_status(task_id)
    if status is None:
        return {"error": "任务不存在"}
    return status


# ============================================================
#  GET /result/{task_id}  查询结果
# ============================================================
@router.get("/result/{task_id}")
async def get_result(task_id: str):
    from app.services.inference_service import get_task_result
    result = get_task_result(task_id)
    if result is None:
        return {"error": "结果不存在，任务可能未完成"}
    return result


# ============================================================
#  GET /list  历史任务
# ============================================================
@router.get("/list")
async def list_tasks():
    from app.services.inference_service import list_tasks
    return list_tasks()


# ============================================================
#  GET /download/{task_id}  下载标注视频
# ============================================================
@router.get("/download/{task_id}")
async def download_video(task_id: str):
    video_path = os.path.join(RESULT_DIR, f"{task_id}_result.mp4")
    if not os.path.exists(video_path):
        return {"error": "视频不存在"}
    return FileResponse(video_path, media_type="video/mp4",
                        filename=f"{task_id}_result.mp4")


# ============================================================
#  POST /image/upload  上传单张图片
# ============================================================
@router.post("/image/upload")
async def upload_image(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in [".jpg", ".jpeg", ".png", ".bmp", ".tiff"]:
        return {"error": f"不支持格式 {ext}, 允许: .jpg/.png/.bmp/.tiff"}

    safe_name = f"img_{uuid.uuid4().hex[:8]}{ext}"
    filepath = os.path.join(UPLOAD_DIR, safe_name)

    async with aiofiles.open(filepath, "wb") as f:
        content = await file.read()
        await f.write(content)

    return {"filename": safe_name, "filepath": filepath}


# ============================================================
#  POST /image/analyze  分析单张图片
# ============================================================
@router.post("/image/analyze")
async def analyze_image(filename: str = Query(..., description="图片文件名")):
    filepath = os.path.join(UPLOAD_DIR, filename)
    if not os.path.exists(filepath):
        return {"error": f"文件不存在: {filename}"}

    from app.services.inference_service import run_single_image
    result = run_single_image(filepath)
    return result


# ============================================================
#  GET /image/result/{image_id}  获取结果图片
# ============================================================
@router.get("/image/result/{image_id}")
async def get_result_image(image_id: str):
    result_path = os.path.join(RESULT_DIR, f"{image_id}_result.jpg")
    if not os.path.exists(result_path):
        return {"error": "结果图片不存在"}
    return FileResponse(result_path, media_type="image/jpeg",
                        filename=f"{image_id}_result.jpg")


# ============================================================
#  WS /ws/{task_id}  WebSocket 实时进度
# ============================================================
@router.websocket("/ws/{task_id}")
async def websocket_progress(ws: WebSocket, task_id: str):
    from app.services.inference_service import register_progress_callback, unregister_progress_callback
    import asyncio
    import json as json_module

    await ws.accept()

    queue = asyncio.Queue()

    def on_progress(data):
        asyncio.run_coroutine_threadsafe(queue.put(data), asyncio.get_event_loop())

    register_progress_callback(task_id, on_progress)

    try:
        while True:
            try:
                data = await asyncio.wait_for(queue.get(), timeout=5.0)
                await ws.send_text(json_module.dumps(data, ensure_ascii=False))
                queue.task_done()
            except asyncio.TimeoutError:
                await ws.send_text(json_module.dumps({"type": "ping"}))

            try:
                await ws.receive_text()
            except Exception:
                break
    except WebSocketDisconnect:
        pass
    finally:
        unregister_progress_callback(task_id)
