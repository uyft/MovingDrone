"""
API 路由汇总
"""
from fastapi import APIRouter
from app.api.video import router as video_router

api_router = APIRouter()

api_router.include_router(video_router, prefix="/video", tags=["视频处理"])
