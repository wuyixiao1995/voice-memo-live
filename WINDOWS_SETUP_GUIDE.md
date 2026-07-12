# Windows 部署指南：whisper-mic-record

> 项目：https://github.com/dj0le/whisper
> 功能：本地实时语音转文字 → 回车开始录音 → 1.5s 静音自动转写 → 自动复制到剪贴板

---

## 一、依赖清单总览

| 依赖 | 用途 | 安装方式 |
|------|------|---------|
| **Python 3.8+** | 运行环境 | 你已有 ✅ |
| **whisper-ai** (OpenAI Whisper) | 语音识别模型 | `pip install whisper-ai` |
| **torch** | Whisper 底层框架 | 随 whisper-ai 自动安装 |
| **sounddevice** | 麦克风音频采集 | `pip install sounddevice` |
| **numpy** | 音频数据处理 | `pip install numpy` |
| **pyperclip** | 剪贴板复制 | `pip install pyperclip` |
| **ffmpeg** | 音频编解码（Whisper 内部调用） | ⚠️ 需单独安装（见下方） |
| **PortAudio** | Windows 音频驱动（sounddevice 依赖） | sounddevice 的 wheel 自带，通常无需手动安装 |

---

## 二、一步一步完整部署

### 步骤 1：进入项目目录

```powershell
cd C:\Users\fox\Desktop\whisper-mic-record
```

### 步骤 2：创建虚拟环境（强烈推荐）

```powershell
python -m venv venv
```

激活虚拟环境：

```powershell
# PowerShell
.\venv\Scripts\Activate.ps1

# 如果报错"无法加载文件"，先执行：
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned

# 或者直接用 cmd 激活：
venv\Scripts\activate.bat
```

### 步骤 3：安装 ffmpeg（⚠️ 关键步骤）

Whisper 内部用 ffmpeg 读取/转换音频，Windows 不自带。

**推荐方式 — Chocolatey（一键安装）：**

```powershell
# 如果没有 choco，先用 PowerShell（管理员）装 Chocolatey：
Set-ExecutionPolicy Bypass -Scope Process -Force; [System.Net.ServicePointManager]::SecurityProtocol = [System.Net.ServicePointManager]::SecurityProtocol -bor 3072; iex ((New-Object System.Net.WebClient).DownloadString('https://community.chocolatey.org/install.ps1'))

# 然后装 ffmpeg：
choco install ffmpeg -y
```

**备选方式 — Winget（Windows 11 自带 / Win10 可选安装）：**

```powershell
winget install ffmpeg
```

**备选方式 — conda（如果你已有 Anaconda/Miniconda）：**

```powershell
conda install -c conda-forge ffmpeg
```

**手动安装（都不行的话）：**
1. 去 https://www.gyan.dev/ffmpeg/builds/ 下载 `ffmpeg-release-essentials.zip`
2. 解压到 `C:\ffmpeg`
3. 把 `C:\ffmpeg\bin` 加入系统 PATH

**验证 ffmpeg 安装成功：**
```powershell
ffmpeg -version
```

### 步骤 4：安装 Python 依赖

```powershell
# 确保在 venv 激活状态下
pip install whisper-ai sounddevice numpy pyperclip
```

> **注意**：`requirements.txt` 里有 `xclip`（Linux 专用），Windows 上忽略不用装。手动装上面 4 个即可。

whisper-ai 会自动拉取 torch（~2GB），耐心等待。

### 步骤 5：验证依赖

```powershell
python -c "import whisper; import sounddevice; import numpy; import pyperclip; print('OK')"
```

如果输出 `OK`，全部依赖就绪。

### 步骤 6：首次运行

```powershell
python mic-record.py
```

**首次运行会自动下载 Whisper 模型**（small 约 2.4GB），之后缓存到本地。

运行后会：
1. 列出可用音频设备
2. 显示 "Using default input device..."
3. 显示 "Press Enter to start/stop recording."
4. **按回车** → 开始录音 → 说话 → 停 1.5 秒 → 自动转写 → 结果复制到剪贴板
5. **再按回车** → 暂停录音（可再按回车恢复）
6. **输入 `exit` 回车** 或 **Ctrl+C** → 退出

---

## 三、常见 Windows 坑及修复

### 坑 1：torch 版本冲突 / CUDA 报错

**现象**：
```
OSError: [WinError 126] The specified module could not be found
```
或 `torch.cuda.is_available()` 返回 False 但你有 NVIDIA 显卡。

**原因**：pip 装的 torch 可能不带 CUDA 支持，或 CUDA 版本不匹配。

**修复**：
```powershell
# 方案A：只装 CPU 版（最稳，没显卡也能跑，速度也还行）
pip uninstall torch -y
pip install torch --index-url https://download.pytorch.org/whl/cpu

# 方案B：NVIDIA 显卡 + CUDA 12.x（速度更快）
pip uninstall torch -y
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 方案C：NVIDIA 显卡 + CUDA 11.8
pip uninstall torch -y
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

### 坑 2：sounddevice 报错 PortAudio 找不到

**现象**：
```
OSError: PortAudio library not found
```
或
```
sounddevice.PortAudioError: Error opening InputStream
```

**修复**：
```powershell
# 1. 先重装 sounddevice（其 Windows wheel 自带 PortAudio DLL）
pip uninstall sounddevice -y
pip install sounddevice

# 2. 如果还是不行，用 conda 装：
conda install -c conda-forge python-sounddevice

# 3. 检查 Windows 麦克风隐私设置：
#    设置 → 隐私和安全 → 麦克风 → 确保"麦克风访问"已开启
#    → 确保"允许桌面应用访问麦克风"已开启
```

### 坑 3：剪贴板不生效（pyperclip 报错）

**现象**：转写成功但没复制到剪贴板，或报 `PyperclipException`。

**修复**：
```powershell
# 1. 确保装了 pyperclip
pip install pyperclip

# 2. Windows 上 pyperclip 不需要任何外部依赖（不像 Linux 要 xclip）
#    如果仍不生效，改用 Windows 原生剪贴板：
```

如果 pyperclip 始终不行，可以改脚本用 PowerShell 替代。找到脚本第 45-51 行的 `copy_to_clipboard` 函数，替换为：

```python
def copy_to_clipboard(text):
    """Copies the given text to the clipboard (Windows native)."""
    import subprocess
    try:
        subprocess.run(['powershell', '-command', f"Set-Clipboard -Value '{text}'"],
                       capture_output=True, timeout=5)
        print("Text copied to clipboard.")
    except Exception as e:
        print(f"Error copying to clipboard: {e}")
```

### 坑 4：麦克风没声音 / 录不到音

**现象**：程序运行正常但一直看不到 `Audio level: 0.xxx`，按回车说话也没反应。

**修复**：
- 检查 Windows 声音设置 → 输入设备是否选对了麦克风
- 程序启动时会列出所有音频设备，如果默认设备不对，改脚本第 157 行手动指定设备索引号
- 把 `SILENCE_THRESHOLD = 0.01`（第 19 行）改小，如 `0.003`（麦克风灵敏度）

### 坑 5：首次运行下载模型太慢

**现象**：卡在 `Downloading...` 很久。

**原因**：small 模型 ~2.4GB，从 HuggingFace 下载可能慢。

**修复**：
- 把第 13 行模型改成 `tiny` 先跑通（tiny ~150MB，下载快）
- 或者设置代理：`set HF_ENDPOINT=https://hf-mirror.com`（国内镜像）

---

## 四、切换模型：改哪一行

打开 `mic-record.py`，找到**第 13 行**：

```python
model = whisper.load_model("small") # choose from small, base, medium, large-v3
```

改成你想要的模型：

| 模型 | 大小 | 显存需求 | 速度 | 准确率 | 推荐场景 |
|------|------|---------|------|--------|---------|
| `tiny` | ~150MB | ~1GB | 最快 | 较低 | 快速测试、低配机器 |
| `base` | ~290MB | ~1GB | 快 | 一般 | 日常使用 |
| `small` | ~2.4GB | ~2GB | 中等 | 较好 | **默认推荐** |
| `medium` | ~6.1GB | ~5GB | 较慢 | 好 | 高要求场景 |
| `large-v3` | ~6.2GB | ~10GB | 最慢 | 最好 | 专业场景（需 GPU） |

**示例**：换成 base 模型（更快、更小）：
```python
model = whisper.load_model("base")  # 改了这里
```

---

## 五、快速验证命令汇总

```powershell
# 1. 进入目录
cd C:\Users\fox\Desktop\whisper-mic-record

# 2. 创建/激活 venv
python -m venv venv
venv\Scripts\activate.bat

# 3. 装依赖
pip install whisper-ai sounddevice numpy pyperclip

# 4. 验证
python -c "import whisper; import sounddevice; import numpy; import pyperclip; print('ALL OK')"

# 5. 跑起来
python mic-record.py
```

---

## 六、项目文件说明

```
whisper-mic-record/
├── mic-record.py          ← 主脚本（单文件，核心就是这个）
├── requirements.txt       ← pip 依赖（含 Linux 专用的 xclip）
├── README.md              ← 原项目说明
└── WINDOWS_SETUP_GUIDE.md ← 本指南
```
