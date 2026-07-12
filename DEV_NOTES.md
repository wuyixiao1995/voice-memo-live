# Whisper 实时语音转文字 — 项目笔记

> 基于 [dj0le/whisper](https://github.com/dj0le/whisper) 的 Windows 优化版
> 当前状态：✅ 可用 | 下一步：换 UI、提高实时性

---

## 一、当前架构

```
麦克风 (48kHz) → sounddevice InputStream
    → audio_callback → audio_queue
        → 音量检测 + 静音判断 (1.5s)
            → numpy resample 48k→16k
                → Whisper model.transcribe("zh")
                    → 结果显示 + 剪贴板
```

### 技术栈

| 组件 | 当前方案 | 说明 |
|------|---------|------|
| 音频采集 | sounddevice 0.5.5 | PortAudio 后端，Windows 兼容好 |
| 语音识别 | OpenAI Whisper `small` | 离线本地，中文准确率高 |
| 框架层 | PyTorch 2.4.1 + DirectML | AMD RX 6600 GPU 加速 (~3.7x) |
| 重采样 | numpy interp | 48kHz→16kHz，纯 CPU |
| 剪贴板 | pyperclip 1.11 | Windows 原生支持 |
| 运行环境 | Python 3.11 | 全局安装，非 venv |

### 当前配置 (`mic-record.py`)

```python
WHISPER_MODEL = "small"        # tiny/base/small/medium/large-v3
WHISPER_LANG = "zh"            # 中文识别
INPUT_SAMPLE_RATE = 48000      # 输入采样率
WHISPER_SAMPLE_RATE = 16000    # Whisper 要求采样率
SILENCE_THRESHOLD = 0.01       # 静音阈值（越小越灵敏）
SILENCE_DURATION = 1.5         # 静音多少秒触发识别
BUFFER_SIZE = 1024             # 音频缓冲区大小
```

---

## 二、当前实时性瓶颈分析

### 时间线（一句话的处理过程）

```
用户说话 ──────────────────────────────────────────→ 看到结果
  │                                                    │
  ├─ 说话中 (2~10s)                                     │
  ├─ 静音等待 (1.5s)                                    │
  ├─ Whisper 推理 (0.5~3s，取决于句子长度和模型大小)      │
  └─ 总延迟 ≈ 说话时长 + 2~5s
```

### 瓶颈排序（影响从大到小）

| # | 瓶颈 | 当前耗时 | 影响 |
|---|------|---------|------|
| 1 | **Whisper 非流式** | 0.5~3s/次 | 必须等整句说完才推理，不是逐字出 |
| 2 | **静音等待固定 1.5s** | 1.5s | 可以调小但容易切句不准 |
| 3 | **模型加载时延** | 启动时 2s | 只影响启动，不影响实时性 |
| 4 | **Python GIL** | 微小 | sounddevice 回调是 C 层，影响不大 |

### 根本问题

Whisper 是**整句推理**，不是流式解码。它必须拿到完整的音频才能输出文本。官方 OpenAI Whisper 不支持 streaming。要做真正的实时（逐字/逐词出），需要换方案。

---

## 三、GPU 加速（✅ 已启用）

| 项目 | 详情 |
|------|------|
| GPU | AMD Radeon RX 6600 (4GB VRAM) |
| 技术 | **DirectML** (torch-directml 0.2.5) |
| PyTorch | 2.4.1 (DirectML backend) |
| 状态 | **✅ 已集成，开箱即用** |

### 实测数据（small 模型，中文）

| 音频长度 | CPU | GPU (DirectML) | 加速比 |
|---------|-----|---------------|--------|
| 1s | 3.42s | 0.81s (首次预热后) | **4.2x** |
| 2s | 3.10s | 0.81s | **3.8x** |
| 3s | 3.03s | 0.83s | **3.7x** |

> 启动时有 2~3 秒 GPU 预热（编译 shader），之后每次推理稳定在 ~0.8s。
> 脚本检测不到 DirectML 会自动回退 CPU，无需手动切换。

### 集成方式

```python
# mic-record.py 已内置
import torch_directml
GPU_DEVICE = torch_directml.device()
model.encoder.to(GPU_DEVICE)
model.decoder.to(GPU_DEVICE)
```

---

## 四、提高实时性的方案（除 GPU 之外）

### 方案 A：降低静音等待 + 小模型（改动最小）

```python
SILENCE_DURATION = 0.8    # 从 1.5 降到 0.8
WHISPER_MODEL = "base"    # 从 small 降到 base（推理快 2-3x）
SILENCE_THRESHOLD = 0.005 # 降低阈值，更快检测静音
```

**优点**：改 3 行代码
**缺点**：改善有限，还是整句出

### 方案 B：faster-whisper（CTranslate2 后端，推理加速 3-4x）

```python
# 替换 import whisper 为 faster_whisper
from faster_whisper import WhisperModel

model = WhisperModel("small", device="cpu", compute_type="int8")
segments, info = model.transcribe(audio, language="zh")
```

**优点**：推理速度翻倍，支持 int8 量化
**缺点**：还是非流式，多一个依赖

### 方案 C：whisper.cpp + streaming（真正的实时方案）

```
麦克风 → WebRTC VAD（语音活动检测）
    → 活动音频片段（300ms~500ms）
        → whisper.cpp streaming 模式
            → 逐 token 出字（~100ms 延迟）
```

**关键组件**：
- `whisper.cpp`：C++ 实现的 Whisper，支持 streaming
- `pywhispercpp`：Python 绑定
- `webrtcvad`：语音活动检测，比静音阈值准得多

**优点**：真正的实时，延迟可降到 <500ms
**缺点**：需要编译 whisper.cpp，架构大改

### 方案 D：分段识别 + 逐段输出（折中方案）

```
麦克风 → VAD 切成 2-3 秒片段
    → 每段独立推理（可并发）
        → 结果流式拼接输出
```

**优点**：不改推理引擎，实现相对简单
**缺点**：切段边界可能不准确

### 推荐路线

| 阶段 | 方案 | 效果 | 改动量 |
|------|------|------|--------|
| 快速优化 | A（调参） | 延迟 -30% | 3 行 |
| 推理加速 | B（faster-whisper） | 推理 3-4x 快 | 改十几行 |
| 真正实时 | C（whisper.cpp） | 延迟 <500ms | 大改 |

---

## 五、UI 改进方向

### 当前问题
- 纯控制台，黑底白字，不够直观
- 历史记录不持久（关了就没）
- 不能实时看到"正在识别中"的反馈

### 可选 UI 方案

| 方案 | 技术 | 优点 | 缺点 |
|------|------|------|------|
| **Tkinter 悬浮窗** | Python 内置 | 无额外依赖，简单 | 界面丑 |
| **PyQt/PySide 桌面应用** | Qt for Python | 功能强，好看 | 重，打包大 |
| **Flask + 浏览器** | Web 技术 | UI 灵活，远程可用 | 需要浏览器 |
| **Textual TUI** | 终端框架 | 终端内但好看 | 学习成本 |
| **系统托盘 + 通知** | pystray + toast | 不占屏幕 | 交互有限 |
| **Electron/tauri** | Web 前端 | 最美观 | 太重 |

### 推荐：系统托盘 + 悬浮小窗（轻量实用）

```
┌─────────────────────────┐
│  🎤 录音中...     2.3s   │  ← 半透明悬浮窗
│  "今天我们来学习反手..."  │  ← 实时显示识别结果
└─────────────────────────┘

系统托盘图标：
  🔴 录音中（右键菜单：暂停/退出）
  ⚪ 空闲
```

**技术选型**：PyQt6 QSystemTrayIcon + 无边框悬浮窗
**大约代码量**：~200 行 UI

---

## 六、模型对比（实测参考）

| 模型 | 大小 | 推理速度 | 中文准确率 | 适合 |
|------|------|---------|-----------|------|
| `tiny` | 150MB | 最快 (~0.3s) | 一般 | 实时性优先 |
| `base` | 290MB | 快 (~0.6s) | 中等 | 快速日常 |
| `small` | 461MB | 中等 (~1.2s) | **好** ✅ | **当前使用** |
| `medium` | 3.1GB | 慢 (~3s) | 很好 | 离线高精度 |
| `large-v3` | 3.1GB | 很慢 (~5s) | 最好 | 专业场景 |

> 以上推理时间是在 CPU (无 GPU) 下说 5 秒中文的粗略估计

---

## 七、TODO 清单

- [ ] **调静音参数** — SILENCE_DURATION 从 1.5 试降到 0.8
- [ ] **试 base 模型** — 看中文准确率够不够
- [ ] **VAD 替换静音检测** — webrtcvad 更准
- [ ] **换 UI** — 系统托盘 + 悬浮窗
- [ ] **faster-whisper** — 推理加速
- [ ] **whisper.cpp streaming** — 真正的实时
- [ ] **自动标点** — 长句自动加逗号句号
- [ ] **历史保存** — 存为 txt/md，方便回顾
- [ ] **热键控制** — 不用切窗口，快捷键开关录音
- [ ] **打包 exe** — PyInstaller 打成独立 exe

---

## 八、快速参考

```powershell
# 运行
cd C:\Users\fox\Desktop\whisper-mic-record
双击 run.bat

# 或命令行
python mic-record.py

# 查看日志
notepad mic-record.log

# 切换模型 → 编辑 mic-record.py 第 43 行
WHISPER_MODEL = "base"  # 改成 tiny/base/small/medium/large-v3

# 切换语言 → 编辑 mic-record.py 第 44 行
WHISPER_LANG = "en"     # 改成 zh/en/ja/ko 等
```
