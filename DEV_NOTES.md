# Whisper 实时语音转写 — 项目笔记

> 状态：✅ v2.3 | 引擎：faster-whisper | UI：PyQt6 | 平台：Windows

---

## 一、当前架构

```
麦克风 (48kHz)
  → sounddevice InputStream (后台线程)
    → Energy VAD (能量阈值检测)
      → 说话中积累音频
        → 0.3s 静音触发识别
          → 重采样 48k→16k (numpy)
            → faster-whisper base int8 CPU 推理 (~0.6s)
              → OpenCC 繁→简
                → 幻觉过滤
                  → UI 卡片展示 + 自动复制
```

### 延迟分析

| 阶段 | 耗时 | 说明 |
|------|------|------|
| 说话 | N 秒 | 用户说多久 |
| 静音等待 | 0.3s | 说完等 0.3s 触发 |
| 音频重采样 | <0.01s | numpy，可忽略 |
| 模型推理 | **0.64s** | faster-whisper base int8 |
| UI 更新 | <0.01s | Qt 信号/槽 |
| **说完→显示** | **~0.9s** | |

---

## 二、技术栈

| 组件     | 方案                               | 版本        |
| ------ | -------------------------------- | --------- |
| 推理引擎   | **faster-whisper** (CTranslate2) | 1.2.1     |
| 模型     | Whisper **small** int8 量化        | ~461MB 磁盘 |
| 音频采集   | sounddevice (PortAudio)          | 0.5.5     |
| 简繁转换   | OpenCC `t2s`                     | 0.1.7     |
| 剪贴板    | pyperclip                        | 1.11.0    |
| UI 框架  | PyQt6                            | 6.11.0    |
| Python | 3.11.5                           |           |

---

## 三、模型选型实测

3 秒中文语音，CPU int8，5 次取平均（跳过预热）：

| 模型 | 磁盘 | 推理速度 | 中文准确率 | 推荐 |
|------|------|---------|-----------|------|
| **small** | 461MB | 1.9s | **很好** ✅ | ⭐ 当前使用 |
| base | 290MB | **0.64s** | 好 | 速度优先时用 |

> tiny 在 int8 量化下有性能退化，反而不如 base 快。
> 切换模型：改 `mic_gui.py` 第 45 行 `WHISPER_MODEL = "base"` → `"small"`

---

## 四、已探索方案的演进

### v1：whisper-ai + DirectML GPU

```
推理: 0.8s (AMD RX 6600 DirectML)
问题: DirectML 兼容层开销大，部分算子回退 CPU
      首次启动需编译 shader (~13s)
      依赖 torch-directml (版本冲突频繁)
```

### v2：faster-whisper int8 CPU ← 当前

```
推理: 0.64s (纯 CPU)
优势: 比 GPU 方案快 1.2x，无兼容问题
      模型一次下载永久缓存
      代码精简（剔除 torch-directml 依赖）
```

### 🔜 v3 方向：whisper.cpp + Vulkan

```
预期: 推理 ~0.15s (4x faster)
      流式逐 token 输出
      需编译 C++ 项目
```

---

## 五、已实现功能

| 功能 | 状态 |
|------|------|
| 自动连麦 | ✅ 启动即监听 |
| 语音检测 | ✅ Energy VAD |
| 实时转写 | ✅ 0.3s 静音 + 0.6s 推理 |
| 5s 段落续写 | ✅ |
| 幻觉过滤 | ✅ 字幕by / 未经许可 / URL |
| 简繁转换 | ✅ OpenCC t2s |
| GPU 加速 | ✅ DirectML (v1) / 不再需要 (v2 CPU 更快) |
| 单击复制 | ✅ 点卡片 = 进剪贴板 |
| 双击编辑 | ✅ 原地修改文本 |
| 清空 | ✅ 换容器 O(1) 不阻塞 |
| 日志追踪 | ✅ mic_gui.log |

---

## 六、文件清单

```
whisper-mic-record/
├── mic_gui.py        ← 主程序 (GUI)
├── run.bat           ← 双击启动 (调用 ps1)
├── run.ps1           ← PowerShell 启动脚本
├── requirements.txt  ← pip 依赖
├── mic_gui.log       ← 运行日志 (自动生成)
├── DEV_NOTES.md      ← 本文件
└── .gitignore
```

---

## 七、关键配置

```python
# mic_gui.py 第 45-50 行
WHISPER_MODEL = "base"      # base=快 / small=准
WHISPER_LANG = "zh"
SILENCE_TRIGGER = 0.3       # 秒，越小越快但可能切句太碎
SEGMENT_GAP = 5.0           # 秒，超时换新段落
SILENCE_THRESHOLD = 0.01    # 音量阈值，越小越灵敏
```

---

## 八、常见问题

| 问题 | 原因 | 解决 |
|------|------|------|
| 启动慢 | faster-whisper 下载模型 (~290MB) | 只第一次，之后秒开 |
| 繁体字 | Whisper 训练数据偏繁体 | OpenCC 自动转简体 ✓ |
| 识别慢 | 可能模型编译未完成 | 启动时已预热，首次推理稍慢 |
| 清空后变慢 | deleteLater 阻塞事件队列 | v2.3 已修复 (换容器) |
| 中文乱码 (BAT) | cmd 编码问题 | 用 run.bat → 自动调 PS1 ✓ |

---

---
status: ✅ v3.1 | engine: faster-whisper | UI: PyQt6 | platform: Windows

---

## 十、性能优化要点 (v3.1)

### faster-whisper 推理优化 (精度无损)

| 参数 | 默认值 | 优化值 | 原理 | 提速 |
|------|--------|--------|------|------|
| `beam_size` | 5 | **1** | 短句口语无需 beam search，贪婪解码精度已足够 | ~30% |
| `best_of` | 5 | **1** | 不生成多候选，减少重复计算 | ~10% |
| `condition_on_previous_text` | True | **False** | 独立语句段无上下文依赖，禁用可避免误导 | ~5% |
| `no_speech_threshold` | 0.6 | **0.6** | VAD 已预筛选，此层做二次安全校验 | 质量保护 |
| `compression_ratio_threshold` | 2.4 | **2.4** | 过滤重复/乱码输出，比后处理更早拦截 | 减少无效 |
| `cpu_threads` | 自动 | **4** | 显式控制避免过度竞争，int8 模型 4 核最优 | 稳定 |
| `num_workers` | 1 | **1** | 单 worker 避免编码/解码线程切换开销 | 稳定 |

> **关键结论**: beam_size=1 是最大的性能收益来源。Whisper 默认 beam_size=5 是为长语音设计的，
> 对于 0.5-30 秒的口语片段，贪婪搜索 (beam=1) 的 WER 与 beam=5 几乎无差异。

### GPU 资源管理

- `QGraphicsOpacityEffect` 在动画完成后必须 `setGraphicsEffect(None)` 释放 GPU 纹理
- 大量卡片（>50 张）时建议考虑虚拟滚动

### 音频设备断线恢复

- sounddevice InputStream 在设备拔出/驱动重置时会抛异常
- 策略：捕获异常 → 等待 2 秒 → 重试，最多 5 次
- Windows 上尤其常见（蓝牙耳机断开、USB 麦克风插拔）

### 线程安全关闭

- `QThread.wait(timeout)` 优于 `QThread.msleep(N)`
- 超时后用 `QThread.terminate()` 兜底
- 关闭顺序：先停采集（防止新数据进入）→ 再停推理（处理完队列）

---

## 十一、PyQt6 UI 最佳实践

### 深色主题配色系统

```
背景层级: BG_DEEP < BG_BASE < BG_SURFACE < BG_HOVER < BG_ACTIVE
文字层级: TEXT_PRIMARY (主) > TEXT_SECONDARY (次) > TEXT_MUTED (弱)
边框层级: BORDER (默认) → BORDER_HOVER (悬停) → BORDER_ACCENT (强调)
```

- 使用 Catppuccin Mocha 调色板作为基础
- 背景用层级表达深度（不是纯黑）
- 功能色（成功/警告/信息/错误）语义化命名

### 动画与性能平衡

- 淡入动画 300ms + OutCubic 缓动，视觉流畅不拖沓
- 动画完成后释放 QGraphicsOpacityEffect 防止 GPU 泄漏
- 避免 CSS transitions（PyQt 不支持），用 QPropertyAnimation
- `QTimer.singleShot(50, scroll)` 延迟一帧执行滚动，避免布局抖动

### 状态指示器设计

- 彩色圆点 + 文字 + 彩色边框容器 = 三通道信息传递
- 颜色语义映射：绿=正常、黄=活跃、蓝=处理中、红=错误
- 重连状态单独处理，显示重试次数

### 卡片组件设计模式

- 悬停显示操作按钮 → 保持界面干净
- 删除用 `removeWidget + deleteLater` → 避免布局残留
- 编辑模式用 `QTextEdit` 替换 `QLabel` → 就地编辑体验

---

## 九、TODO

- [ ] whisper.cpp Vulkan：推理加速到 ~0.15s
- [ ] WebRTC VAD：替换能量检测，抗噪更好
- [ ] 系统托盘 + 全局热键
- [ ] 历史记录持久化 (SQLite/JSON)
- [ ] 打包 exe (PyInstaller)
