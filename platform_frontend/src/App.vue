<template>
  <div class="dashboard">
    <!-- 顶部标题栏 -->
    <header class="header">
      <div class="header-left">
        <div class="logo-icon">◈</div>
        <div>
          <h1>无人机视角动态密集人群计数与时空分布分析系统</h1>
          <div class="subtitle">MovingDroneCrowd — ICCV 2025 Highlight</div>
        </div>
      </div>
      <div class="header-right">
        <span class="system-status">
          <span class="dot online"></span>
          系统运行中 | GPU: T4 | 模型: STEERER
        </span>
      </div>
    </header>

    <!-- 主体三栏布局 -->
    <div class="main-content">
      <!-- 左侧面板 -->
      <aside class="left-panel">
        <!-- 模式切换 -->
        <div class="panel" style="padding:8px 12px">
          <div class="mode-tabs">
            <button class="mode-tab" :class="{ active: mode === 'video' }" @click="mode = 'video'">📹 视频</button>
            <button class="mode-tab" :class="{ active: mode === 'image' }" @click="mode = 'image'">🖼️ 图片</button>
          </div>
        </div>

        <!-- ===== 视频模式 ===== -->
        <template v-if="mode === 'video'">
        <div class="panel upload-panel">
          <h3>📹 视频上传</h3>
          <div class="upload-zone" @click="triggerUpload" @dragover.prevent @drop.prevent="handleDrop">
            <input ref="fileInput" type="file" accept=".mp4,.avi,.mov,.mkv" hidden @change="handleFile" />
            <template v-if="!uploading">
              <div style="font-size:32px; margin-bottom:8px">📁</div>
              <div>点击或拖拽上传视频</div>
              <div style="font-size:11px; color:#4a6a8a; margin-top:4px">支持 MP4 / AVI / MOV / MKV</div>
            </template>
            <template v-else>
              <div style="font-size:32px; margin-bottom:8px">⏳</div>
              <div>上传中...</div>
              <div class="progress-bar" style="margin-top:8px">
                <div class="fill" :style="{ width: uploadProgress + '%' }"></div>
              </div>
            </template>
          </div>
          <div v-if="uploadedFile" style="margin-top:8px; font-size:12px; color:#80b4e0">
            已上传: {{ uploadedFile }} ({{ uploadedSize }}MB)
          </div>
          <button class="btn" style="width:100%; margin-top:12px" :disabled="!uploadedFile || analyzing" @click="startAnalyze">
            {{ analyzing ? '分析中...' : '🚀 开始分析' }}
          </button>
        </div>
        </template>

        <!-- ===== 图片模式 ===== -->
        <template v-if="mode === 'image'">
        <div class="panel upload-panel">
          <h3>🖼️ 图片上传</h3>
          <div class="upload-zone" @click="triggerImgUpload" @dragover.prevent @drop.prevent="handleImgDrop">
            <input ref="imgFileInput" type="file" accept=".jpg,.jpeg,.png,.bmp,.tiff" hidden @change="handleImgFile" />
            <template v-if="!imgUploading">
              <div style="font-size:32px; margin-bottom:8px">🏞️</div>
              <div>点击或拖拽上传图片</div>
              <div style="font-size:11px; color:#4a6a8a; margin-top:4px">支持 JPG / PNG / BMP / TIFF</div>
            </template>
            <template v-else>
              <div style="font-size:32px; margin-bottom:8px">⏳</div>
              <div>上传中...</div>
            </template>
          </div>
          <div v-if="imgFile" style="margin-top:8px; font-size:12px; color:#80b4e0">
            已上传: {{ imgFile }}
          </div>
          <button class="btn" style="width:100%; margin-top:12px" :disabled="!imgFile || imgAnalyzing" @click="startImgAnalyze">
            {{ imgAnalyzing ? '分析中...' : '🔍 分析图片' }}
          </button>
          <div v-if="imgResult" class="img-result-stats" style="margin-top:10px">
            <div class="stat-row">
              <span>检测人数</span>
              <span class="digital" style="color:#2ed573;font-size:28px">{{ imgResult.count }}</span>
            </div>
            <div class="stat-row">
              <span>原始尺寸</span>
              <span style="font-size:12px;color:#80b4e0">{{ imgResult.original_size?.join(' × ') }}</span>
            </div>
            <div class="stat-row">
              <span>推理耗时</span>
              <span class="digital" style="font-size:12px">{{ imgResult.elapsed }}s</span>
            </div>
          </div>
        </div>
        </template>

        <!-- 参数设置 -->
        <div class="panel">
          <h3>⚙️ 参数设置</h3>
          <div class="param-row">
            <label>检测阈值</label>
            <input type="range" min="0.05" max="0.5" step="0.01" v-model="params.threshold" />
            <span class="digital" style="font-size:12px">{{ params.threshold }}</span>
          </div>
          <div class="param-row">
            <label>模型模式</label>
            <select v-model="params.mode" style="width:100%;background:#0a2030;color:#e0f0ff;border:1px solid #1a3a4a;padding:6px">
              <option value="counting">人群计数 (STEERER)</option>
              <option value="tracking" disabled>个体跟踪 (GD³A+DVTrack)</option>
            </select>
          </div>
        </div>

        <!-- 任务列表 -->
        <div class="panel task-panel">
          <h3>📋 任务列表</h3>
          <div class="task-list">
            <div v-for="task in tasks" :key="task.task_id"
                 class="task-item"
                 :class="{ active: currentTaskId === task.task_id }"
                 @click="selectTask(task.task_id)">
              <span class="status-dot" :class="'status-' + task.status"></span>
              <span style="font-family:monospace;font-size:12px">{{ task.task_id }}</span>
              <span style="color:#80b4e0;font-size:11px;margin-left:auto">{{ task.message?.substring(0, 15) }}</span>
            </div>
            <div v-if="tasks.length === 0" style="color:#4a6a8a; font-size:12px; text-align:center; padding:20px">
              暂无任务
            </div>
          </div>
        </div>
      </aside>

      <!-- 中央区域 -->
      <main class="center-panel">
        <div class="panel video-panel">
          <h3>{{ mode === 'video' ? '📺 实时分析画面' : '🖼️ 图片分析结果' }}</h3>
          <div class="video-container">
            <!-- 视频模式占位 -->
            <div v-if="mode === 'video' && !videoSrc" class="video-placeholder">
              <div style="font-size:48px">🎥</div>
              <div style="margin-top:16px; color:#4a6a8a">上传视频并开始分析后<br/>在此查看标注结果</div>
            </div>
            <!-- 视频播放 -->
            <video v-if="mode === 'video' && videoSrc" ref="videoPlayer" :src="videoSrc" controls autoplay loop
                   style="width:100%; max-height:60vh; border-radius:4px" />

            <!-- 图片模式占位 -->
            <div v-if="mode === 'image' && !imgResultSrc" class="video-placeholder">
              <div style="font-size:48px">🏞️</div>
              <div style="margin-top:16px; color:#4a6a8a">上传图片并点击分析<br/>在此查看检测结果</div>
            </div>
            <!-- 图片结果展示 -->
            <img v-if="mode === 'image' && imgResultSrc" :src="imgResultSrc"
                 style="max-width:100%; max-height:60vh; border-radius:4px; object-fit:contain" />
          </div>
          <!-- 视频进度信息 -->
          <div v-if="mode === 'video' && currentTask" class="video-info">
            <div class="progress-bar" style="margin: 8px 0">
              <div class="fill" :style="{ width: currentTask.progress + '%' }"></div>
            </div>
            <div style="display:flex;justify-content:space-between;font-size:12px;color:#80b4e0">
              <span>{{ currentTask.message }}</span>
              <span v-if="currentTask.progress === 100" class="digital" style="color:#2ed573">✅ 完成</span>
              <span v-else class="digital">{{ currentTask.progress }}%</span>
            </div>
          </div>
        </div>
      </main>

      <!-- 右侧面板 -->
      <aside class="right-panel">
        <!-- 实时统计 -->
        <div class="panel">
          <h3>📊 实时统计</h3>
          <div class="stats-grid">
            <div class="stat-card">
              <div class="stat-value digital">{{ currentStats.totalCount }}</div>
              <div class="stat-label">当前帧人数</div>
            </div>
            <div class="stat-card">
              <div class="stat-value digital">{{ currentStats.frameIdx }}</div>
              <div class="stat-label">当前帧号</div>
            </div>
            <div class="stat-card">
              <div class="stat-value digital">{{ currentStats.fps }}</div>
              <div class="stat-label">推理速度 (FPS)</div>
            </div>
            <div class="stat-card">
              <div class="stat-value digital" style="color:#ffa502">{{ currentStats.peakCount }}</div>
              <div class="stat-label">峰值人数</div>
            </div>
          </div>
        </div>

        <!-- 密度分布 -->
        <div class="panel">
          <h3>🎯 密度分布</h3>
          <div ref="densityChart" style="height:180px"></div>
        </div>
      </aside>
    </div>

    <!-- 底部图表区 -->
    <footer class="bottom-panel">
      <div class="panel chart-panel">
        <h3>📈 人群数量变化曲线</h3>
        <div ref="countChart" style="height:180px"></div>
      </div>
    </footer>
  </div>
</template>

<script>
import { ref, reactive, watch, onMounted, onUnmounted, nextTick } from 'vue'
import axios from 'axios'
import * as echarts from 'echarts'

export default {
  name: 'Dashboard',
  setup() {
    // ---- 状态 ----
    const fileInput = ref(null)
    const imgFileInput = ref(null)
    const videoPlayer = ref(null)
    const densityChart = ref(null)
    const countChart = ref(null)

    const mode = ref('video')            // 'video' | 'image'
    const uploadedFile = ref('')
    const uploadedSize = ref(0)
    const uploading = ref(false)
    const uploadProgress = ref(0)
    const analyzing = ref(false)

    // 图片专用
    const imgFile = ref('')
    const imgUploading = ref(false)
    const imgAnalyzing = ref(false)
    const imgResult = ref(null)
    const imgResultSrc = ref('')

    const currentTaskId = ref('')
    const currentTask = ref(null)
    const videoSrc = ref('')

    const tasks = ref([])
    const params = reactive({
      mode: 'counting',
      threshold: 0.15,
    })

    const currentStats = reactive({
      totalCount: 0,
      frameIdx: 0,
      fps: 0,
      peakCount: 0,
    })

    let pollingTimer = null
    let densityChartInst = null
    let countChartInst = null

    // ---- 上传 ----
    function triggerUpload() {
      fileInput.value?.click()
    }

    async function handleFile(e) {
      const file = e.target.files[0]
      if (!file) return
      await doUpload(file)
    }

    async function handleDrop(e) {
      const file = e.dataTransfer.files[0]
      if (!file) return
      await doUpload(file)
    }

    async function doUpload(file) {
      uploading.value = true
      uploadProgress.value = 0

      const form = new FormData()
      form.append('file', file)

      try {
        const res = await axios.post('/api/v1/video/upload', form, {
          onUploadProgress: (e) => {
            uploadProgress.value = Math.round((e.loaded / e.total) * 100)
          }
        })
        uploadedFile.value = res.data.filename
        uploadedSize.value = res.data.size_mb
      } catch (e) {
        alert('上传失败: ' + e.message)
      }
      uploading.value = false
    }

    // ---- 图片上传 ----
    function triggerImgUpload() {
      imgFileInput.value?.click()
    }
    function handleImgFile(e) {
      const file = e.target.files[0]
      if (!file) return
      doImgUpload(file)
    }
    function handleImgDrop(e) {
      const file = e.dataTransfer.files[0]
      if (!file) return
      doImgUpload(file)
    }
    async function doImgUpload(file) {
      imgUploading.value = true
      const form = new FormData()
      form.append('file', file)
      try {
        const res = await axios.post('/api/v1/video/image/upload', form)
        imgFile.value = res.data.filename
      } catch (e) {
        alert('图片上传失败: ' + e.message)
      }
      imgUploading.value = false
    }

    // ---- 图片分析 ----
    async function startImgAnalyze() {
      if (!imgFile.value) return
      imgAnalyzing.value = true
      imgResult.value = null
      try {
        const res = await axios.post('/api/v1/video/image/analyze', null, {
          params: { filename: imgFile.value }
        })
        imgResult.value = res.data
        imgResultSrc.value = `/api/v1/video/image/result/${res.data.image_id}`
      } catch (e) {
        alert('图片分析失败: ' + e.message)
      }
      imgAnalyzing.value = false
    }

    // ---- 分析 ----
    async function startAnalyze() {
      if (!uploadedFile.value) return
      analyzing.value = true

      try {
        const res = await axios.post('/api/v1/video/analyze', null, {
          params: { filename: uploadedFile.value, mode: params.mode }
        })
        currentTaskId.value = res.data.task_id
        await loadTasks()
        startPolling()
      } catch (e) {
        alert('分析失败: ' + e.message)
      }
      analyzing.value = false
    }

    // ---- 轮询 ----
    function startPolling() {
      if (pollingTimer) clearInterval(pollingTimer)
      pollingTimer = setInterval(async () => {
        await loadTasks()
        if (currentTaskId.value) {
          await loadTaskDetail(currentTaskId.value)
        }
      }, 2000)
    }

    async function loadTasks() {
      try {
        const res = await axios.get('/api/v1/video/list')
        tasks.value = res.data
      } catch (e) { /* ignore */ }
    }

    async function loadTaskDetail(taskId) {
      try {
        const res = await axios.get(`/api/v1/video/task/${taskId}`)
        currentTask.value = res.data

        if (res.data.status === 'done') {
          videoSrc.value = `/api/v1/video/download/${taskId}`
          // 加载结果
          const resultRes = await axios.get(`/api/v1/video/result/${taskId}`)
          const frames = resultRes.data.frames || []
          if (frames.length > 0) {
            const last = frames[frames.length - 1]
            currentStats.totalCount = last.count
            currentStats.frameIdx = last.frame
            currentStats.fps = Math.round(frames.length / (resultRes.data.total_time || 1))
            currentStats.peakCount = Math.max(...frames.map(f => f.count))

            // 更新图表
            updateCountChart(frames)
          }
        }

        if (res.data.status === 'failed') {
          clearInterval(pollingTimer)
        }
      } catch (e) { /* ignore */ }
    }

    function selectTask(taskId) {
      currentTaskId.value = taskId
      loadTaskDetail(taskId)
    }

    // ---- 图表 ----
    function updateCountChart(frames) {
      if (!countChartInst) return
      const xs = frames.map(f => f.frame)
      const ys = frames.map(f => f.count)
      countChartInst.setOption({
        grid: { top: 8, right: 20, bottom: 20, left: 50 },
        xAxis: { type: 'category', data: xs, axisLabel: { color: '#80b4e0', fontSize: 10, interval: Math.floor(xs.length / 10) } },
        yAxis: { type: 'value', axisLabel: { color: '#80b4e0', fontSize: 10 } },
        series: [{
          data: ys, type: 'line', smooth: true,
          lineStyle: { color: '#00bfff', width: 1.5 },
          areaStyle: { color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
            { offset: 0, color: 'rgba(0,191,255,0.3)' },
            { offset: 1, color: 'rgba(0,191,255,0.02)' }
          ]) },
          symbol: 'none'
        }]
      })
    }

    function initCharts() {
      if (densityChart.value) {
        densityChartInst = echarts.init(densityChart.value, 'dark')
        densityChartInst.setOption({
          tooltip: { trigger: 'item' },
          series: [{
            type: 'pie', radius: ['50%', '75%'],
            label: { color: '#80b4e0', fontSize: 10 },
            data: [
              { value: 30, name: '低密度', itemStyle: { color: '#2ed573' } },
              { value: 50, name: '中密度', itemStyle: { color: '#ffa502' } },
              { value: 20, name: '高密度', itemStyle: { color: '#ff4757' } },
            ]
          }]
        })
      }
      if (countChart.value) {
        countChartInst = echarts.init(countChart.value, 'dark')
      }
    }

    // ---- 生命周期 ----
    onMounted(() => {
      nextTick(initCharts)
      loadTasks()
    })
    onUnmounted(() => {
      if (pollingTimer) clearInterval(pollingTimer)
      densityChartInst?.dispose()
      countChartInst?.dispose()
    })

    return {
      fileInput, imgFileInput, videoPlayer, densityChart, countChart,
      mode,
      uploadedFile, uploadedSize, uploading, uploadProgress, analyzing,
      imgFile, imgUploading, imgAnalyzing, imgResult, imgResultSrc,
      currentTaskId, currentTask, videoSrc,
      tasks, params, currentStats,
      triggerUpload, handleFile, handleDrop, startAnalyze, selectTask,
      triggerImgUpload, handleImgFile, handleImgDrop, startImgAnalyze,
    }
  }
}
</script>

<style scoped>
.dashboard {
  display: flex;
  flex-direction: column;
  height: 100vh;
  background: #0a1628;
  background-image:
    radial-gradient(ellipse at 20% 50%, rgba(0, 100, 200, 0.05) 0%, transparent 50%),
    radial-gradient(ellipse at 80% 20%, rgba(0, 150, 255, 0.03) 0%, transparent 50%);
}

/* ===== 顶部 ===== */
.header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 12px 24px;
  background: rgba(10, 22, 40, 0.95);
  border-bottom: 1px solid rgba(0, 150, 255, 0.2);
  flex-shrink: 0;
}
.header-left {
  display: flex;
  align-items: center;
  gap: 14px;
}
.logo-icon {
  font-size: 32px;
  color: #00bfff;
  text-shadow: 0 0 20px rgba(0, 191, 255, 0.5);
}
.header-left h1 {
  font-size: 18px;
  font-weight: 400;
  letter-spacing: 2px;
  background: linear-gradient(90deg, #e0f0ff, #00bfff);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}
.subtitle {
  font-size: 11px;
  color: #4a6a8a;
  letter-spacing: 1px;
}
.header-right {
  display: flex;
  align-items: center;
  gap: 16px;
}
.system-status {
  font-size: 12px;
  color: #80b4e0;
  display: flex;
  align-items: center;
  gap: 6px;
}
.dot {
  width: 8px; height: 8px;
  border-radius: 50%;
  display: inline-block;
}
.dot.online {
  background: #2ed573;
  box-shadow: 0 0 8px rgba(46, 213, 115, 0.5);
}

/* ===== 主体 ===== */
.main-content {
  display: flex;
  flex: 1;
  overflow: hidden;
  gap: 0;
}

/* ===== 左侧栏 ===== */
.left-panel {
  width: 280px;
  flex-shrink: 0;
  display: flex;
  flex-direction: column;
  gap: 12px;
  padding: 12px;
  overflow-y: auto;
}
.upload-panel { flex-shrink: 0; }
.task-panel { flex: 1; overflow-y: auto; }

.param-row {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-bottom: 10px;
}
.param-row label {
  font-size: 12px;
  color: #80b4e0;
  white-space: nowrap;
  min-width: 60px;
}
.param-row input[type="range"] {
  flex: 1;
  accent-color: #00bfff;
}

/* ===== 中央 ===== */
.center-panel {
  flex: 1;
  padding: 12px 0 12px 0;
  display: flex;
  flex-direction: column;
}
.video-panel { flex: 1; display: flex; flex-direction: column; }
.video-container {
  flex: 1;
  display: flex;
  align-items: center;
  justify-content: center;
  min-height: 300px;
  background: rgba(0, 0, 0, 0.3);
  border-radius: 4px;
  overflow: hidden;
}
.video-placeholder {
  text-align: center;
  color: #4a6a8a;
}
.video-info {
  margin-top: 8px;
}

/* ===== 右侧栏 ===== */
.right-panel {
  width: 260px;
  flex-shrink: 0;
  display: flex;
  flex-direction: column;
  gap: 12px;
  padding: 12px;
  overflow-y: auto;
}
.stats-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 10px;
}
.stat-card {
  background: rgba(0, 150, 255, 0.05);
  border: 1px solid rgba(0, 150, 255, 0.1);
  border-radius: 4px;
  padding: 12px;
  text-align: center;
}

/* ===== 底部 ===== */
.bottom-panel {
  padding: 0 12px 12px;
  flex-shrink: 0;
}
.chart-panel { width: 100%; }

/* ===== 任务列表滚动 ===== */
.task-list {
  max-height: 200px;
  overflow-y: auto;
}

/* ===== 模式切换 ===== */
.mode-tabs {
  display: flex;
  gap: 6px;
}
.mode-tab {
  flex: 1;
  padding: 8px 0;
  background: rgba(0, 150, 255, 0.05);
  border: 1px solid rgba(0, 150, 255, 0.1);
  border-radius: 4px;
  color: #4a6a8a;
  font-size: 13px;
  cursor: pointer;
  transition: all 0.2s;
}
.mode-tab.active {
  background: rgba(0, 191, 255, 0.15);
  border-color: rgba(0, 191, 255, 0.4);
  color: #00bfff;
  font-weight: bold;
}

/* ===== 图片结果统计 ===== */
.img-result-stats {
  background: rgba(0, 150, 255, 0.05);
  border: 1px solid rgba(0, 150, 255, 0.1);
  border-radius: 4px;
  padding: 10px 12px;
}
.stat-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 4px 0;
  font-size: 12px;
  color: #80b4e0;
}

/* ===== 上传区域 ===== */
.upload-zone {
  border: 2px dashed rgba(0, 150, 255, 0.25);
  border-radius: 6px;
  padding: 20px;
  text-align: center;
  cursor: pointer;
  transition: border-color 0.2s;
  color: #80b4e0;
  font-size: 13px;
}
.upload-zone:hover {
  border-color: rgba(0, 191, 255, 0.5);
}
</style>
