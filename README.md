# 实时语音转写 · SenseVoice / Qwen3-ASR

> 秒开启动 · 说完即显 · 单击复制 · 双击编辑 · 录制开关 · CPU 极速推理

桌面端实时语音转写工具。对着麦克风说话，停顿 0.3 秒自动转成文字。**254MB 模型，纯 CPU 推理，说完 ~0.6 秒出结果**。

> **v6**: 窗口秒开（模型后台加载）+ 顶栏一键录制开关 (Ctrl+R) + 动态均衡器状态动画

## 双引擎

默认引擎为 SenseVoice-Small Q8（快、延迟低）。另内置 Qwen3-ASR-0.6B Q4_K 本地引擎，识别更稳，但每句耗时约 1-2 秒。

- 双击 `run.bat`：SenseVoice（原版行为）
- 双击 `run_qwen3.bat`：Qwen3-ASR-0.6B（本地常驻，无需联网）

两者共用同一套 UI 和快捷键。切换通过环境变量 `VOICE_MEMO_ENGINE=qwen3` 完成，默认不设即 SenseVoice。

Qwen3 引擎是 CrispASR 编译的 Windows x64 二进制（CPU/AVX2），模型与引擎放在 `qwen3-asr/`。`qwen3_core.py` 启动 `crispasr --server`（本机 8121 端口），模型只加载一次，逐段通过本机 HTTP 转写。启动日志在 `%TEMP%\vml_qwen3_server.log`。

完整打包版见 GitHub Releases：`voice-memo-live-qwen3-win64.zip`，解压后装好 Python 依赖即可双击 `run_qwen3.bat`。

## 实测性能

| 指标 | Whisper small int8 | **SenseVoice-Small Q8** |
|------|-------------------|------------------------|
| 推理速度 | 1.9s | **0.35s** (含进程开销) |
| 端到端延迟 | 2.2s | **~0.67s** |
| 中文精度 (CER) | ~15% | **~8%** |
| 模型大小 | 461MB | **254MB** |
| 噪音幻觉 | 可能输出乱码 | **零幻觉** (自动检测为静音) |
| Python 依赖 | 6 个 | **4 个** |

## 功能

- 🎙️ **自动连麦** — 启动即监听，Energy VAD 智能语音检测
- ⏺️ **录制开关** — 顶栏 ● 录制中 / ○ 已暂停 一键切换，快捷键 Ctrl+R
- ⚡ **秒开启动** — 模型后台线程加载，窗口立即显示，状态栏显示加载进度
- ⚡ **极速推理** — SenseVoice GGUF 引擎，比 Whisper small 快 5.4 倍
- 📋 **单击复制** — 点卡片自动复制到剪贴板
- ✏️ **双击编辑** — 原地修改识别文本，失焦自动保存
- 🕐 **时间戳** — 每条记录显示识别时间
- 📤 **一键导出** — Ctrl+Shift+C 复制全部文本（带时间戳）
- ⌨️ **键盘快捷键** — Ctrl+L 清空 · Ctrl+Shift+C 导出 · Ctrl+R 录制开关
- 🎨 **精致深色 UI** — Catppuccin Mocha 主题，动态均衡器动画，PyQt6 Fusion 渲染
- 🔄 **音频断线恢复** — 蓝牙/USB 设备插拔自动重连

## 架构

```
麦克风 (48kHz)
  → sounddevice InputStream
    → Energy VAD (音量检测, 停顿 0.3s 触发)
      → 重采样 16kHz → temp WAV
        → subprocess → llama-funasr-sensevoice.exe
          → stdout → PyQt6 卡片 UI
```

## 安装

### 1. 安装 Python 依赖

```bash
pip install -r requirements.txt
```

### 2. 下载 SenseVoice GGUF 运行时

从 [SenseVoice Releases](https://github.com/FunAudioLLM/SenseVoice/releases/tag/runtime-llamacpp-v0.1.4) 下载 Windows AVX2 二进制，解压到 `funasr/` 目录。

### 3. 下载模型

```bash
# 模型 (254MB)
curl -L -o funasr/sensevoice-small-q8.gguf \
  "https://huggingface.co/FunAudioLLM/SenseVoiceSmall-GGUF/resolve/main/sensevoice-small-q8.gguf"

# VAD (1.7MB)
curl -L -o funasr/fsmn-vad.gguf \
  "https://huggingface.co/FunAudioLLM/fsmn-vad-GGUF/resolve/main/fsmn-vad.gguf"
```

### 4. 运行

```bash
python mic_gui.py
# 或双击 run.bat
```

## 技术栈

| 组件 | 方案 |
|------|------|
| 推理引擎 | SenseVoice-Small Q8 GGUF (llama-funasr-sensevoice) |
| 音频采集 | sounddevice (PortAudio) |
| 语音检测 | Energy VAD (音量阈值) |
| UI 框架 | PyQt6 Fusion 风格 |
| 配色 | Catppuccin Mocha Enhanced |
| Python | 3.11+ |

## 项目结构

```
voice-memo-live/
├── mic_gui.py          # 主程序 (AudioThread + TranscribeThread + Card + MainWindow)
├── funasr_core.py      # SenseVoice 引擎封装
├── qwen3_core.py       # Qwen3-ASR 引擎封装 (本地常驻服务)
├── qwen3-asr/          # CrispASR 引擎 + Qwen3-ASR-0.6B 模型 (Release 包内)
├── run_qwen3.bat       # Windows 双击启动 Qwen3 引擎
├── funasr/             # SenseVoice 二进制 + 模型 (需手动下载)
│   ├── llama-funasr-sensevoice.exe
│   ├── sensevoice-small-q8.gguf
│   └── fsmn-vad.gguf
├── requirements.txt    # Python 依赖 (仅 4 个)
├── run.bat             # Windows 双击启动
├── run.ps1             # PowerShell 启动脚本
└── DEV_NOTES.md        # 技术文档
```

## 快捷键

| 快捷键 | 功能 |
|--------|------|
| 单击卡片 | 复制文字 |
| 双击卡片 | 编辑文字 |
| `Ctrl+L` | 清空全部 |
| `Ctrl+Shift+C` | 导出全部文字 |
| `Ctrl+R` | 录制开关（开始/暂停） |

## License

MIT
