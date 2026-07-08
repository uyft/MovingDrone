"""
FastAPI 主入口 - 启动服务、挂载路由
"""
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import UPLOAD_DIR, RESULT_DIR
from app.api.router import api_router

app = FastAPI(
    title="无人机视角动态密集人群计数与跟踪系统",
    description="MovingDroneCrowd Platform API",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS（开发阶段全放行）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册路由
app.include_router(api_router, prefix="/api/v1")

# 静态文件（结果预览）
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)
app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")
app.mount("/results", StaticFiles(directory=RESULT_DIR), name="results")


@app.get("/")
async def root():
    return {
        "service": "MovingDroneCrowd Platform",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs",
    }
