# 项目记忆

## MovingDroneCrowd 系统平台

### 项目概述
无人机视角动态密集人群计数与时空分布分析系统平台。基于 ICCV 2025 Highlight 论文的 MovingDroneCrowd 项目，搭建 Web 前后端平台。

### 运行环境
- Cloud Studio (GPU T4) + Python 3.11 + PyTorch 2.4.1 + CUDA 12.4
- 工作目录: /workspace/MovingDroneCrowd-main/

### 平台架构
- **后端**: FastAPI + uvicorn，封装 STEERER/GD³A/DVTrack 为 HTTP 服务
- **前端**: Vue 3 + Vite + ECharts，深蓝科技大屏风格
- **前端端口**: 5173 (dev) → nginx (prod)
- **后端端口**: 8000
- **API 文档**: http://IP:8000/docs

### 关键文件
- `platform_backend/app/services/inference_service.py` — 推理引擎核心
- `platform_backend/app/api/video.py` — API 路由
- `platform_frontend/src/App.vue` — 大屏主页面

### 预训练模型
- `pretrained/GD3A_MDC++_best_model_VGG16.pth` (131MB)
- `pretrained/GD3A_MDC++_best_model_ResNet50.pth` (168MB)
- `pretrained/GD3A_pre_trained_global_counter_STEERER_MDC++_ep_201_mae_13.5_mse_19.1.pth` (247MB)

### 视频推理脚本
- `video_demo.py` — 原始版：只用 STEERER 单帧密度估计 + 纯位置距离匈牙利匹配（跟踪粗糙）
- `video_demo_gd3a.py` — 改进版：用 GD³A 帧对推理 + Optimal Transport 描述符匹配 + 匈牙利算法（跟踪更准）
- `frame_by_frame_demo.py` — 逐帧独立检测，无跟踪 ID
- `run_video_demo.py` — 快捷脚本：帧序列→mp4→video_demo.py
- `track_my_video.py` — 轨迹追踪原始版：STEERER逐帧推理 + 位置距离匈牙利匹配 + 轨迹线可视化
- `track_my_video_v2.py` — 轨迹追踪改进版：卡尔曼滤波 + IOU+距离+外观三重匹配 + 渐变轨迹线，ID稳定性大幅提升

### 已知 Bug 修复记录
- **video_demo_gd3a.py 坐标偏移**：`_get_peaks` 在低分辨率密度图上提取峰值后未还原到原图分辨率，导致所有检测点堆在左上角。修复：峰值提取后先 zoom 上采样到预处理尺寸，再 /scale 还原到原图。

### 启动命令
```bash
# 后端
cd platform_backend && python run.py --reload

# 前端
cd platform_frontend && npm run dev

# GD³A 描述符匹配版视频推理
python video_demo_gd3a.py --video /path/to/video.mp4 --output output.mp4 --interval 4 --GPU_ID 0
```
