#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
实时语音转写 - PyQt6 GUI v8
SenseVoice GGUF 引擎 | 说完即显 | 单击复制 | 双击编辑 | 精致 UI

v8 变更 (界面整理):
  - 【修 bug】Qt 的 8 位十六进制是 #AARRGGBB(alpha 在前), 不是 CSS 的 #RRGGBBAA。
    原来所有 f"{色}{透明度}" 的"淡色描边/淡底"全部渲染成**错误的高饱和色**
    (如"监听中"的淡绿边框实际是橙色, 录制按钮的淡红实际是橄榄绿) → 新增 rgba() 统一修正
  - 顶栏减负: 导出/清空 移到底栏; 透明度改成一体化分段控件; 置顶按钮改幽灵样式
    (选中只染色+淡底, 不再整块高饱和蓝); 统一控件高度 26/28 与字号; 顶栏 52→56px
  - 底栏: 26→34px,"共 N 条记录 · 单击复制/双击编辑 · 导出/清空"
  - 卡片: "延迟 x.xs" 属内部指标, 默认收起, 悬停才显示

v7 变更 (精度专项, 依据 40s 真实口语实测):
  - 切句: 静音触发 0.3s→0.4s 出草稿, 1.8s 才算真句尾; 段长上限拉到 25s
    (实测 40s 整段一次过 CER 4.3%, 切 3s 段 17.8%, 切 1s 段 44.2% —— 越长越准)
  - 噪声自适应阈值: 原写死 0.01 + 峰值检测, 噪声下 in_speech 永不复位 → 整段吞掉不出字
  - 句首 300ms 环形 pre-roll: 原逻辑首音素被切掉
  - 整句累积 + 重复解码: 同一条音频越攒越长, 每次攒够 1s 新音频就重解码一次,
    同句结果**替换**卡片 (低延迟草稿 + 高精度定稿), 不再把句子切碎各段独立解码
  - 重采样: np.interp 线性插值 → scipy.resample_poly 抗混叠 (低信噪比 CER -2~5 点)
  - 输出过滤: 剔除纯标点幻觉 / 假名多于汉字的语种误判
  - 卡片结构: 前缀冻结 + 本句可替换段, 根治"并入上一卡"与"同句替换"互相覆盖丢字

v6 变更:
  - 启动加速: 模型改为后台线程加载, 窗口秒开, 状态栏显示"加载模型中…"
  - 新增录制开关: 顶栏 ● 录制中 / ○ 已暂停 (点击切换, 快捷键 Ctrl+R)
  - 状态区改为动态均衡器动画 (监听/说话/识别/暂停)
  - Bug 修复: 置顶按钮状态不同步 / 缺模型直接崩溃 / 关闭时属性未初始化
              底栏提示误导 / 日志无限增长 / 默认透明度过低
"""

import sys
import os
import re
import time
import queue
import math
import logging
import logging.handlers
import subprocess
import tempfile
import wave
import numpy as np
import pyperclip
from datetime import datetime
# 引擎选择：默认走 SenseVoice；设 VOICE_MEMO_ENGINE=qwen3 切到 Qwen3-ASR-0.6B
if os.environ.get("VOICE_MEMO_ENGINE", "sensevoice").strip().lower() in (
    "qwen3", "qwen3-asr", "qwen3asr"
):
    from qwen3_core import Qwen3Core as FunASRCore
else:
    from funasr_core import FunASRCore
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QVBoxLayout, QHBoxLayout,
    QScrollArea, QWidget, QLabel, QPushButton, QFrame, QTextEdit,
    QGraphicsOpacityEffect, QStackedWidget, QMessageBox,
)
from PyQt6.QtCore import (
    Qt, QThread, pyqtSignal, QTimer, QEvent,
    QPropertyAnimation, QEasingCurve, QRectF,
)
from PyQt6.QtGui import (
    QKeySequence, QShortcut, QColor, QFontMetrics,
    QPalette, QPainter, QPen, QPainterPath,
    QIcon, QPixmap, QImage, QBrush, QLinearGradient,
)

# ── 日志 (带轮转, 防止无限增长) ──
LOG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mic_gui.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.handlers.RotatingFileHandler(
            LOG_FILE, maxBytes=2 * 1024 * 1024, backupCount=2, encoding="utf-8"
        ),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("mic_gui")
log.info(f"=== mic_gui start {datetime.now()} ===")

# ── 配置 ──
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
FUNASR_DIR = os.path.join(PROJECT_DIR, "funasr")
FUNASR_BIN = os.path.join(FUNASR_DIR, "llama-funasr-sensevoice.exe")
# 模型文件名（不含路径，subprocess 以 FUNASR_DIR 为 cwd）
FUNASR_MODEL_NAME = "sensevoice-small-q8.gguf"
FUNASR_VAD_NAME = "fsmn-vad.gguf"

# ── 应用图标 ──
# 任务栏锁定项显示的是 exe 自身图标 → 由 build_onefile.bat 的
#   --windows-icon-from-ico=icon.ico 决定；
# 这里再给 QApplication/窗口设一次，运行中的窗口标题栏、Alt-Tab、
#   任务栏缩略图也会同步用同一张图，不会出现"exe 是新图、窗口是旧图"。
ICON_CANDIDATES = ("icon.ico", "icon.png")


def _fallback_icon():
    """找不到图标文件时的矢量兜底：蓝色圆角方 + 白色加粗话筒（与 icon.ico 同款设计）。
    需在 QApplication 创建之后调用（QPixmap 依赖 GUI 应用实例）。"""
    icon = QIcon()
    for s in (16, 20, 24, 32, 40, 48, 64, 128, 256):
        pm = QPixmap(s, s)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        g = QLinearGradient(0, 0, s, s)
        g.setColorAt(0.0, QColor("#8fb6fb"))
        g.setColorAt(1.0, QColor("#5c8ae6"))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(g))
        rr = s * 0.225
        p.drawRoundedRect(QRectF(0, 0, s, s), rr, rr)

        col = QColor("#ffffff")
        cx, h, cy = s * 0.5, s * 0.68, s * 0.50
        cap_w, cap_h = h * 0.34, h * 0.44
        cap_y = cy - h / 2.0
        p.setBrush(col)
        p.drawRoundedRect(QRectF(cx - cap_w / 2, cap_y, cap_w, cap_h),
                          cap_w / 2, cap_w / 2)

        br_w, br_h = cap_w * 1.80, cap_w * 1.70
        br_y = cap_y + cap_h * 0.90
        pen = QPen(col, max(1.0, h * 0.115))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawArc(QRectF(cx - br_w / 2, br_y, br_w, br_h), 180 * 16, 180 * 16)
        sy0 = br_y + br_h
        p.drawLine(int(round(cx)), int(round(sy0)),
                   int(round(cx)), int(round(sy0 + h * 0.045)))
        p.end()
        icon.addPixmap(pm)
    return icon


def app_icon():
    """优先用随程序分发的 icon.ico；缺失时矢量兜底。需在 QApplication 之后调用。"""
    for name in ICON_CANDIDATES:
        path = os.path.join(PROJECT_DIR, name)
        try:
            if os.path.exists(path):
                ic = QIcon(path)
                if not ic.isNull() and ic.availableSizes():
                    return ic
        except Exception:
            pass
    log.warning("未找到 icon.ico / icon.png，改用矢量兜底图标")
    return _fallback_icon()

# ── 音频前端 (v7 精度调优) ──
# 核心思路: 用"整句累积 + 重复解码 + 替换卡片"替代 v6 的"切碎后各段独立解码"。
#   静音 0.4s  -> 先用当前累积的整句出一版草稿(低延迟, 上屏)
#   静音 1.4s  -> 判定为真句尾, 定稿并清空, 下一句开新卡片
#   同一句内后续的每次解码都会**替换**上一版卡片, 所以越说越准。
# 实测依据: 40s 口语整段一次过 CER 4.3%, 切成 3s 段 17.8%, 1s 段 44.2%。
REQUEST_RATE = None            # None = 跟随设备原生率 (本机 WASAPI 48000 / MME 44100)
FALLBACK_RATE = 48000          # 设备查询失败时的兜底采样率
SENSEVOICE_RATE = 16000
SILENCE_TRIGGER = 0.40         # 秒, 静音多久先出一版草稿
SENTENCE_GAP = 1.80            # 秒, 静音超过此值 → 真句尾 (定稿 + 新卡片)
MIN_NEW_AUDIO = 1.00           # 秒, 距上次解码新增不足这么多就不重复解码 (省 CPU)
PRE_ROLL = 0.30                # 秒, 句首环形预读, 救回被切掉的起始辅音
MAX_SEGMENT = 25.0             # 秒, 单句软上限: 超过后**等下一个停顿**才收尾, 避免切在句子中间
HARD_SEGMENT = 29.0            # 秒, 硬上限 (SenseVoice 输入上限 30s), 防噪声下无限累积
MIN_SEGMENT = 0.5              # 秒, 短于此的句丢弃
NOISE_MARGIN = 2.0             # 自适应阈值 = 噪声底 * NOISE_MARGIN
ABSOLUTE_FLOOR = 0.0025        # RMS 绝对下限, 防极端安静时阈值塌到 0
MAX_THRESHOLD = 0.04           # RMS 阈值上限, 防噪声底被抬到"听不见人说话"
NOISE_DOWN = 0.02              # 噪声底跟随下降系数 (~0.4s)
NOISE_UP = 0.0005              # 噪声底缓慢上升系数 (~40s)
SEGMENT_GAP = 5.0              # 秒, 卡片归并 (UI 层)
BLOCK_SIZE = 1024

# ── 输出过滤 (幻觉 / 语种误判) ──
_RE_KANA = re.compile(r"[\u3040-\u30ff\u31f0-\u31ff]")
_RE_CJK = re.compile(r"[\u4e00-\u9fff]")
_RE_KEEP = re.compile(r"[\s。，、．.,!?！？:：;；\"'“”‘’…—\-~()（）\[\]【】]")


def clean_text(text):
    """剔除噪声幻觉与语种误判输出。返回 '' 表示该段应丢弃。

    实测依据: 原逻辑只要 text 非空就上卡片, 于是纯噪声段会输出 '。' / '.' / 'This.',
    短句还会因 SenseVoice 自动语种误判吐出日文假名 ('は。' / 'ああ。' / 'じゃあすの？')。
    """
    t = (text or "").strip()
    if not t:
        return ""
    # 去掉标点后不足 2 个字 → 幻觉
    if len(_RE_KEEP.sub("", t)) <= 1:
        return ""
    # 假名数量超过汉字 → 语种判成了日语, 丢弃
    if len(_RE_KANA.findall(t)) > len(_RE_CJK.findall(t)):
        return ""
    return t

# ── 配色系统 (Catppuccin Mocha Enhanced) ──
class Colors:
    # 背景层级
    BG_DEEP   = "#0a0a14"   # 最深背景
    BG_BASE   = "#0d0d19"   # 主背景
    BG_SURFACE = "#111122"  # 卡片/面板背景
    BG_HOVER  = "#181830"   # 悬停高亮
    BG_ACTIVE = "#1e1e38"   # 激活态
    # 边框
    BORDER    = "#1e1e32"   # 默认边框
    BORDER_HOVER = "#313155" # 悬停边框
    BORDER_ACCENT = "#89b4fa" # 强调边框
    # 文字
    TEXT_PRIMARY = "#cdd6f4"  # 主文字
    TEXT_SECONDARY = "#9399b2" # 次要文字
    TEXT_MUTED  = "#585b70"   # 最弱文字
    # 强调色
    ACCENT_BLUE   = "#89b4fa"
    ACCENT_GREEN  = "#a6e3a1"
    ACCENT_YELLOW = "#f9e2af"
    ACCENT_RED    = "#f38ba8"
    ACCENT_MAUVE  = "#cba6f7"
    ACCENT_TEAL   = "#94e2d5"
    ACCENT_PEACH  = "#fab387"
    # 功能色
    SUCCESS = "#a6e3a1"
    WARNING = "#f9e2af"
    INFO    = "#89b4fa"
    ERROR   = "#f38ba8"
    # 渐变
    GRADIENT_BLUE_START = "#89b4fa"
    GRADIENT_BLUE_END   = "#74c7ec"


def rgba(hex_color, alpha):
    """'#rrggbb' + alpha(0~1) → Qt 能正确解析的 'rgba(r, g, b, a)'。

    ⚠️ 坑：Qt 的 8 位十六进制是 **#AARRGGBB（alpha 在前）**，不是 CSS 的 #RRGGBBAA。
    所以 f"{Colors.SUCCESS}30" 会被当成 alpha=0xa6 的**橙色**，而不是淡绿 —— 颜色全错。
    凡是"淡色描边 / 淡色底"，一律用本函数。
    """
    h = str(hex_color).lstrip("#")
    if len(h) == 3:
        h = "".join(ch * 2 for ch in h)
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha:.3f})"

# ═══════════════════════════════════════════════════
# 音频工具
# ═══════════════════════════════════════════════════
try:
    from scipy.signal import resample_poly as _resample_poly
except Exception:                                  # scipy 缺失时退回线性插值
    _resample_poly = None


def resample_audio(audio, src_rate, dst_rate=SENSEVOICE_RATE):
    """抗混叠重采样 (带 FIR 低通的 polyphase)。

    v6 用的是 np.interp 线性插值 —— 48k→16k 直接抽点没有抗混叠，高频噪声会折叠
    进语音频带。实测低信噪比下 CER 差 2~5 个点。
    """
    audio = np.asarray(audio, dtype=np.float32)
    if src_rate == dst_rate:
        return audio
    if _resample_poly is not None:
        g = math.gcd(int(dst_rate), int(src_rate))
        return _resample_poly(audio, int(dst_rate) // g, int(src_rate) // g).astype(np.float32)
    n = len(audio)
    m = int(n * dst_rate / src_rate)
    return np.interp(np.linspace(0, n, m), np.linspace(0, n, n), audio).astype(np.float32)


# ═══════════════════════════════════════════════════
# 音频采集
# ═══════════════════════════════════════════════════
class AudioThread(QThread):
    # audio, 时长, 采集时刻, 句子编号(同编号=同一句, 后一次结果替换前一次), 采样率
    audio_ready = pyqtSignal(np.ndarray, float, float, int, int)
    status_msg = pyqtSignal(str)

    MAX_RETRIES = 5
    RETRY_DELAY = 2.0  # 秒

    def __init__(self):
        super().__init__()
        self.running = True
        self.buffer = []          # 当前整句的音频块（不是切碎的段）
        self.pre = []             # 环形 pre-roll
        self.pre_n = 1
        self.sr = FALLBACK_RATE
        self.noise_floor = 0.002  # 自适应噪声底
        self.last_speech = 0.0
        self.emitted = 0          # 本句已发出的样本数
        self.new_speech = False   # 上次发送后是否又有新语音
        self.utt_id = 0           # 句子编号
        self.in_speech = False

    def _open_stream(self, sd):
        """按设备原生采样率打开音频流（拿不到就用兜底率）。"""
        sr = REQUEST_RATE
        if sr is None:
            try:
                dev = sd.query_devices(kind="input")
                sr = int(dev.get("default_samplerate") or FALLBACK_RATE)
                host = sd.query_hostapis(dev["hostapi"])["name"]
                log.info(f"输入设备: {dev['name']} @ {sr}Hz ({host})")
            except Exception as e:
                log.warning(f"查询输入设备失败, 用兜底 {FALLBACK_RATE}Hz: {e}")
                sr = FALLBACK_RATE
        last_err = None
        for cand in (sr, FALLBACK_RATE, 44100, 16000):
            try:
                stream = sd.InputStream(
                    callback=self._cb, channels=1,
                    samplerate=cand, blocksize=BLOCK_SIZE,
                    dtype=np.float32,
                )
                self.sr = cand
                self.pre_n = max(1, int(PRE_ROLL * cand / BLOCK_SIZE))
                log.info(f"音频流已打开: {cand}Hz, pre-roll={self.pre_n} 块")
                return stream
            except Exception as e:
                last_err = e
                log.warning(f"以 {cand}Hz 打开音频流失败: {e}")
        raise RuntimeError(f"无法打开麦克风: {last_err}")

    def run(self):
        # 延迟导入 sounddevice，加快窗口首屏速度
        try:
            import sounddevice as sd
        except Exception as e:
            log.error(f"无法导入 sounddevice: {e}")
            self.status_msg.emit("error:缺少 sounddevice 依赖")
            return
        retries = 0
        while self.running:
            try:
                stream = self._open_stream(sd)
                with stream:
                    retries = 0  # 重置重试计数
                    self.status_msg.emit("listening")
                    while self.running:
                        QThread.msleep(50)
            except Exception as e:
                retries += 1
                log.error(f"音频设备异常 (第{retries}次): {e}")
                if retries <= self.MAX_RETRIES and self.running:
                    self.status_msg.emit(f"reconnect:{retries}")
                    # 等待后自动重试
                    for _ in range(int(self.RETRY_DELAY * 10)):
                        if not self.running:
                            return
                        QThread.msleep(100)
                else:
                    self.status_msg.emit("error:音频设备不可用")
                    log.error("音频设备已达最大重试次数，停止采集")
                    return

    def _cb(self, indata, frames, ti, status):
        if not self.running:
            return
        blk = indata[:, 0].copy() if indata.ndim > 1 else indata.copy()
        rms = float(np.sqrt(np.mean(blk ** 2)))     # RMS 比峰值稳（峰值检测在噪声下易击穿）
        now = time.time()

        # 噪声底：快降慢升（≈0.4s 跟随谷底 / ≈40s 缓慢抬升），再乘裕量当阈值
        a = NOISE_DOWN if rms < self.noise_floor else NOISE_UP
        self.noise_floor = max(1e-5, self.noise_floor + a * (rms - self.noise_floor))
        thr = min(MAX_THRESHOLD, max(ABSOLUTE_FLOOR, self.noise_floor * NOISE_MARGIN))

        if not self.in_speech:
            self.pre.append(blk)                     # 环形 pre-roll
            if len(self.pre) > self.pre_n:
                self.pre.pop(0)

        if rms > thr:
            if not self.in_speech:
                self.in_speech = True
                self.buffer = list(self.pre)         # ← 补回句首 0.3s
                self.pre.clear()
                self.emitted = 0
                self.utt_id += 1                     # 新的一句
                self.status_msg.emit("speaking")
            self.last_speech = now
            self.buffer.append(blk)
            self.new_speech = True
        elif self.in_speech:
            self.buffer.append(blk)                  # 尾巴继续收

        if not self.in_speech:
            return

        n = sum(len(b) for b in self.buffer)
        dur = n / self.sr
        sil = now - self.last_speech
        # 软上限到了也要等一个停顿再收尾，否则会切在句子中间（比不切更伤精度）
        final = (sil >= SENTENCE_GAP) or (dur >= MAX_SEGMENT and sil >= SILENCE_TRIGGER) \
                or (dur >= HARD_SEGMENT)

        # 把「本句到目前为止的全部音频」再送一次模型：越往后上下文越完整，越准。
        # 同一 utt_id 的结果会被 UI 用来**替换**上一条卡片，所以不会重复堆卡片。
        if (final or sil >= SILENCE_TRIGGER) and self.new_speech and n > self.emitted \
                and dur >= MIN_SEGMENT \
                and (final or (n - self.emitted) / self.sr >= MIN_NEW_AUDIO):
            self.emitted = n
            self.new_speech = False
            self.status_msg.emit("processing")
            self.audio_ready.emit(np.concatenate(self.buffer), dur, now,
                                  self.utt_id, self.sr)

        if final:
            self.buffer = []
            self.emitted = 0
            self.new_speech = False
            self.in_speech = False
            self.status_msg.emit("listening")

    def stop(self):
        # 收尾：把还没定稿的最后一句也送出去，别丢内容
        try:
            if self.in_speech:
                n = sum(len(b) for b in self.buffer)
                if n > self.emitted and n / self.sr >= MIN_SEGMENT:
                    self.audio_ready.emit(np.concatenate(self.buffer), n / self.sr,
                                          time.time(), self.utt_id, self.sr)
        except Exception as e:
            log.warning(f"收尾冲刷失败: {e}")
        self.running = False
        # 丢弃残留的半句缓冲
        self.buffer.clear()
        self.pre.clear()
        self.emitted = 0
        self.new_speech = False
        self.in_speech = False


# ═══════════════════════════════════════════════════
# 模型加载 — 后台线程 (启动加速)
# ═══════════════════════════════════════════════════
class ModelLoaderThread(QThread):
    """在后台加载 SenseVoice 引擎，避免阻塞窗口显示"""

    loaded = pyqtSignal(object, str)  # core, backend
    failed = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.running = True

    def run(self):
        try:
            core = FunASRCore(PROJECT_DIR)
            backend = core.load()
            if self.running:
                self.loaded.emit(core, backend)
        except Exception as e:
            log.exception("模型加载失败")
            if self.running:
                self.failed.emit(str(e))

    def stop(self):
        self.running = False


# ═══════════════════════════════════════════════════
# 推理引擎 — SenseVoice GGUF
# ═══════════════════════════════════════════════════
class TranscribeThread(QThread):
    # text, 时间戳, 延迟, 句子编号, 是否替换本句（而非新起一句）
    result_ready = pyqtSignal(str, float, float, int, bool)

    def __init__(self, core=None):
        super().__init__()
        self.task_queue = queue.Queue()
        self.running = True
        self.core = core
        self._dropped_count = 0
        self.last_utt_id = None     # 上一次出结果的句子编号

    def add_task(self, audio, dur, capture_time, utt_id, sr):
        """参数与 AudioThread.audio_ready 信号一一对应。"""
        # 同一句的重复解码只保留最新一条（它已包含更早的音频），避免队列堆积
        try:
            if not self.task_queue.empty() and self.task_queue.queue[-1][3] == utt_id:
                self.task_queue.queue.pop()
        except Exception:
            pass
        if self.task_queue.qsize() > 4:
            try:
                self.task_queue.get_nowait()
                self._dropped_count += 1
                if self._dropped_count % 5 == 0:
                    log.warning(f"队列堆积，已丢弃 {self._dropped_count} 个任务")
            except queue.Empty:
                pass
        self.task_queue.put((audio, dur, capture_time, utt_id, sr))

    @staticmethod
    def _write_wav(audio_float32, sample_rate, path):
        """将 float32 [-1,1] 音频写入 16-bit PCM WAV"""
        audio = audio_float32.copy()
        peak = max(abs(audio.max()), abs(audio.min()))
        if peak > 0:
            audio /= peak
        pcm = (audio * 32767).clip(-32768, 32767).astype(np.int16)
        with wave.open(path, "w") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sample_rate)
            w.writeframes(pcm.tobytes())

    def run(self):
        while self.running:
            try:
                audio, dur, cap_time, utt_id, sr = self.task_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                # 同一句的第 2、3… 次解码 → 结果替换上一条卡片（越说越准）
                replace = (self.last_utt_id == utt_id)

                x = resample_audio(audio, sr)          # 抗混叠重采样 → 16k
                t0 = time.time()
                raw = self.core.transcribe(x) if self.core else ""
                infer_dt = time.time() - t0
                text = clean_text(raw)

                if text:
                    latency = time.time() - cap_time
                    backend = self.core.backend if self.core else "none"
                    tag = f" [更新第{utt_id}句]" if replace else f" [新句{utt_id}]"
                    log.info(f"识别: {text}{tag} 音频{dur:.1f}s "
                             f"(延迟{latency:.2f}s, 推理{infer_dt:.2f}s, 后端={backend})")
                    self.result_ready.emit(text, time.time(), latency, utt_id, replace)
                    self.last_utt_id = utt_id
                elif raw.strip():
                    log.info(f"过滤噪声/语种误判: {raw.strip()!r}")
            except subprocess.TimeoutExpired:
                log.error("SenseVoice 推理超时")
            except Exception as e:
                log.error(f"转录失败: {e}")

    def stop(self):
        self.running = False
        self.pending_audio = None

# ═══════════════════════════════════════════════════
# 优化版卡片组件
# ═══════════════════════════════════════════════════
class Card(QFrame):
    """精致的识别结果卡片，支持淡入动画、悬停效果"""

    delete_requested = pyqtSignal(object)  # 请求删除自己

    def __init__(self, text, index, latency=0):
        super().__init__()
        self.text = text
        self._editing = False
        self._hovering = False
        # 前缀冻结 + 本句可替换段:
        #   卡片可能被"归并"了多句 -> _base_text 存归并进来的更早内容(冻结),
        #   _utt_text 只存**当前这一句**的最新解码, 同句重解码时只换这一段,
        #   不会把前缀一起冲掉 (v7 修: 原先直接 whole-replace 会丢上一句的字)。
        self._base_text = ""
        self._utt_id = None
        self._utt_text = text
        self.card_time = datetime.now().strftime("%H:%M:%S")

        self.setObjectName("card")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumWidth(200)

        # ── 整体布局 ──
        self._outer = QHBoxLayout(self)
        self._outer.setContentsMargins(0, 0, 0, 0)
        self._outer.setSpacing(0)

        # ── 左侧彩色指示条 ──
        self._bar = QFrame()
        self._bar.setFixedWidth(3)
        self._bar.setStyleSheet(
            f"background: qlineargradient(y1:0,y2:1, "
            f"stop:0 {Colors.ACCENT_BLUE}, stop:1 {Colors.ACCENT_MAUVE});"
            "border-radius: 2px; border: none;"
        )
        self._outer.addWidget(self._bar)
        self._outer.addSpacing(0)  # 由内部 row 控制间距

        # ── 内容区域 ──
        inner = QFrame()
        inner.setObjectName("cardInner")
        inner_layout = QVBoxLayout(inner)
        inner_layout.setContentsMargins(10, 8, 10, 8)
        inner_layout.setSpacing(4)

        # 第一行：序号 + 文本 + 时间
        self._row1 = QHBoxLayout()
        self._row1.setContentsMargins(0, 0, 0, 0)
        self._row1.setSpacing(6)

        self.idx_lbl = QLabel(f"#{index}")
        self.idx_lbl.setFixedWidth(28)
        self.idx_lbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.idx_lbl.setStyleSheet(
            f"color: {Colors.ACCENT_BLUE}; font-size: 11px; font-weight: 700;"
            "background: transparent; border: none; padding-top: 2px;"
        )
        self._row1.addWidget(self.idx_lbl)

        self.text_widget = QLabel(text)
        self.text_widget.setWordWrap(True)
        self.text_widget.setTextFormat(Qt.TextFormat.PlainText)
        self.text_widget.setStyleSheet(
            f"color: {Colors.TEXT_PRIMARY}; font-size: 13px; line-height: 1.5;"
            "background: transparent; border: none; padding: 1px 0;"
        )
        self._row1.addWidget(self.text_widget, stretch=1)

        # 时间戳
        self.time_lbl = QLabel(self.card_time)
        self.time_lbl.setFixedWidth(45)
        self.time_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
        self.time_lbl.setStyleSheet(
            f"color: {Colors.TEXT_MUTED}; font-size: 9px;"
            "background: transparent; border: none; padding-top: 3px;"
        )
        self._row1.addWidget(self.time_lbl)

        inner_layout.addLayout(self._row1)

        # 第二行：元数据 (延迟)
        row2 = QHBoxLayout()
        row2.setContentsMargins(34, 0, 0, 0)  # 对齐文本(28+6)
        row2.setSpacing(8)

        self.meta_lbl = QLabel()
        meta_parts = [f"延迟 {latency:.1f}s"] if latency > 0 else []
        self.meta_lbl.setText(" · ".join(meta_parts) if meta_parts else "")
        self.meta_lbl.setStyleSheet(
            f"color: {Colors.TEXT_MUTED}; font-size: 9px;"
            "background: transparent; border: none;"
        )
        self.meta_lbl.hide()          # 延迟是内部指标, 默认收起, 悬停才露出
        row2.addWidget(self.meta_lbl)

        row2.addStretch()

        # 操作按钮容器 (默认隐藏，悬停显示)
        self._actions = QWidget()
        self._actions.setObjectName("cardActions")
        act_layout = QHBoxLayout(self._actions)
        act_layout.setContentsMargins(0, 0, 0, 0)
        act_layout.setSpacing(4)
        self._actions.hide()

        # 复制按钮
        self._copy_btn = QPushButton("复制")
        self._copy_btn.setFixedSize(36, 18)
        self._copy_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._copy_btn.setStyleSheet(self._btn_style(Colors.ACCENT_BLUE))
        self._copy_btn.clicked.connect(self._do_copy)
        act_layout.addWidget(self._copy_btn)

        # 删除按钮
        self._del_btn = QPushButton("✕")
        self._del_btn.setFixedSize(20, 18)
        self._del_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._del_btn.setStyleSheet(self._btn_style(Colors.ERROR, hover_color=Colors.ERROR))
        self._del_btn.clicked.connect(lambda: self.delete_requested.emit(self))
        act_layout.addWidget(self._del_btn)

        row2.addWidget(self._actions)
        inner_layout.addLayout(row2)

        self._outer.addWidget(inner, stretch=1)

        # ── 动画与初始样式 ──
        self._apply_card_style(False)   # ← 必须显式设一次: 否则卡片在首次悬停前是无背景/无边框的
        self._setup_animation()

    def _apply_card_style(self, hover):
        """卡片常态 / 悬停态的底色与描边（原来只在事件里设, 导致新建卡片是"裸"的）"""
        bg = Colors.BG_HOVER if hover else Colors.BG_SURFACE
        border = Colors.BORDER_HOVER if hover else Colors.BORDER
        radius = 8
        self.setStyleSheet(
            f"Card#card {{ "
            f"  background: {bg}; "
            f"  border: 1px solid {border}; "
            f"  border-radius: {radius}px; "
            f"}}"
            f"Card#card QFrame#cardInner {{ "
            f"  background: {bg}; "
            f"  border-radius: {radius}px; "
            f"}}"
        )

    def _btn_style(self, color, hover_color=None):
        if hover_color is None:
            hover_color = color
        return (
            f"QPushButton {{"
            f"  color: {color}; "
            f"  background: {Colors.BG_ACTIVE}; "
            f"  border: 1px solid {Colors.BORDER_HOVER}; "
            f"  border-radius: 3px; "
            f"  font-size: 9px; "
            f"  padding: 0; "
            f"}}"
            f"QPushButton:hover {{"
            f"  color: {Colors.BG_DEEP}; "
            f"  background: {hover_color}; "
            f"  border-color: {hover_color}; "
            f"}}"
        )

    def _setup_animation(self):
        """淡入动画，完成后自动释放特效以节省 GPU 资源"""
        self._opacity_effect = QGraphicsOpacityEffect(self)
        self._opacity_effect.setOpacity(0.0)
        self.setGraphicsEffect(self._opacity_effect)

        self._fade_in = QPropertyAnimation(self._opacity_effect, b"opacity")
        self._fade_in.setDuration(300)
        self._fade_in.setStartValue(0.0)
        self._fade_in.setEndValue(1.0)
        self._fade_in.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._fade_in.finished.connect(self._on_fade_done)

    def _on_fade_done(self):
        """动画完成后移除透明度特效，释放 GPU 资源"""
        self.setGraphicsEffect(None)

    def play_appear(self):
        """播放卡片出现动画"""
        self._fade_in.start()

    # ── 悬停事件 ──
    def enterEvent(self, e):
        self._hovering = True
        self._actions.show()
        if self.meta_lbl.text():
            self.meta_lbl.show()
        self._apply_card_style(True)

    def leaveEvent(self, e):
        self._hovering = False
        self._actions.hide()
        self.meta_lbl.hide()
        self._apply_card_style(False)

    # ── 单击复制 ──
    def mousePressEvent(self, e):
        if self._editing:
            return
        if e.button() == Qt.MouseButton.LeftButton:
            self._do_copy()

    def _do_copy(self):
        pyperclip.copy(self.text)
        self._copy_btn.setText("✓")
        self._copy_btn.setStyleSheet(self._btn_style(Colors.SUCCESS, Colors.SUCCESS))
        QTimer.singleShot(800, lambda: (
            self._copy_btn.setText("复制"),
            self._copy_btn.setStyleSheet(self._btn_style(Colors.ACCENT_BLUE)),
        ))

    # ── 双击编辑 ──
    def mouseDoubleClickEvent(self, e):
        if self._editing:
            return
        self._editing = True
        self._actions.hide()
        self.setCursor(Qt.CursorShape.IBeamCursor)

        edit = QTextEdit(self.text)
        edit.setStyleSheet(
            f"color: {Colors.TEXT_PRIMARY}; "
            f"font-size: 13px; "
            f"background: {Colors.BG_ACTIVE}; "
            f"border: 1px solid {Colors.ACCENT_BLUE}; "
            f"border-radius: 4px; "
            f"padding: 4px 8px; "
            f"selection-background-color: {rgba(Colors.ACCENT_BLUE, 0.25)};"
        )
        edit.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        edit.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        # 计算合适的高度
        fm = QFontMetrics(edit.font())
        lines = max(1, len(self.text) // 40 + self.text.count('\n') + 1)
        edit.setFixedHeight(fm.lineSpacing() * lines + 16)

        # 替换 text_widget 为 edit
        if self._row1:
            idx = self._row1.indexOf(self.text_widget)
            if idx >= 0:
                self._row1.insertWidget(idx, edit)
                self.text_widget.hide()
                self._edit = edit

        edit.setFocus()
        cur = edit.textCursor()
        cur.movePosition(cur.MoveOperation.End)
        edit.setTextCursor(cur)
        edit.installEventFilter(self)

    def eventFilter(self, obj, e):
        if e.type() == QEvent.Type.FocusOut and self._editing:
            self._save()
        elif e.type() == QEvent.Type.KeyPress and self._editing:
            if e.key() == Qt.Key.Key_Escape:
                self._save()
                return True
        return super().eventFilter(obj, e)

    def _save(self):
        if not self._editing:
            return
        txt = self._edit.toPlainText().strip()
        if txt:
            self.text = txt
            self.text_widget.setText(txt)
        # 用户手改过 → 与自动替换脱钩, 后续同句重解码不再覆盖这段
        self._utt_id = None
        self._base_text = ""
        self._utt_text = self.text
        # Restore text_widget
        if self._row1:
            idx = self._row1.indexOf(self._edit)
            if idx >= 0:
                self._row1.insertWidget(idx, self.text_widget)
                self._edit.hide()
                self._edit.deleteLater()
                self.text_widget.show()
        self._editing = False
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        if self._hovering:
            self._actions.show()
        pyperclip.copy(self.text)

# ═══════════════════════════════════════════════════
# 空状态组件
# ═══════════════════════════════════════════════════
class EmptyState(QWidget):
    """当没有任何识别卡片时显示的引导提示"""

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        # 图标区域 (自定义绘制的麦克风)
        self.icon_holder = QFrame()
        self.icon_holder.setFixedSize(72, 72)
        icon_lay = QVBoxLayout(self.icon_holder)
        icon_lay.setContentsMargins(0, 0, 0, 0)
        icon_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.mic_icon = MicrophoneIcon(size=28, color=Colors.ACCENT_BLUE)
        icon_lay.addWidget(self.mic_icon, alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.icon_holder, alignment=Qt.AlignmentFlag.AlignCenter)
        self._style_icon_holder(True)

        self.title = QLabel("开始说话")
        self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title.setStyleSheet(
            f"color: {Colors.TEXT_SECONDARY}; font-size: 15px; font-weight: 600;"
        )
        layout.addWidget(self.title)

        self.subtitle = QLabel(
            "对着麦克风说话，说完停顿片刻\n"
            "语音将自动转为文字显示在这里"
        )
        self.subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.subtitle.setStyleSheet(
            f"color: {Colors.TEXT_MUTED}; font-size: 11px; line-height: 1.6;"
        )
        layout.addWidget(self.subtitle)

        # 快捷键提示
        shortcuts = QLabel("单击卡片复制 · 双击编辑 · Ctrl+R 录制开关")
        shortcuts.setAlignment(Qt.AlignmentFlag.AlignCenter)
        shortcuts.setStyleSheet(
            f"color: {Colors.TEXT_MUTED}; font-size: 9px;"
        )
        layout.addWidget(shortcuts)

    def _style_icon_holder(self, active):
        """图标底座: 柔和实心圆（原来是虚线框, 像"占位图"）"""
        tint = Colors.ACCENT_BLUE if active else Colors.TEXT_MUTED
        self.icon_holder.setStyleSheet(
            f"background: {rgba(tint, 0.10)}; "
            f"border: 1px solid {rgba(tint, 0.28)}; "
            f"border-radius: 36px; "
        )

    def set_paused(self, paused):
        """录制暂停时切换提示文案"""
        if paused:
            self.title.setText("已暂停录制")
            self.subtitle.setText(
                "点击顶栏「● 录制中」开关恢复录制\n"
                "或按 Ctrl+R 开始"
            )
            self.mic_icon.set_color(Colors.TEXT_MUTED)
            self._style_icon_holder(False)
        else:
            self.title.setText("开始说话")
            self.subtitle.setText(
                "对着麦克风说话，说完停顿片刻\n"
                "语音将自动转为文字显示在这里"
            )
            self.mic_icon.set_color(Colors.ACCENT_BLUE)
            self._style_icon_holder(True)


# ═══════════════════════════════════════════════════
# 麦克风图标 — 自定义绘制
# ═══════════════════════════════════════════════════
class MicrophoneIcon(QWidget):
    """使用 QPainter 绘制的精致麦克风图标"""

    def __init__(self, parent=None, size=18, color=None):
        super().__init__(parent)
        self._color = QColor(color or Colors.ACCENT_BLUE)
        self.setFixedSize(size + 8, size + 10)
        self._sz = size

    def set_color(self, color):
        """动态切换图标颜色"""
        self._color = QColor(color)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        W, H = float(self.width()), float(self.height())
        cx = W / 2.0

        pen = QPen(self._color, max(1.2, H * 0.070))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)

        # 话筒头：细长胶囊（实心）
        cap_w = W * 0.30
        cap_h = H * 0.40
        cap_y = H * 0.10
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self._color)
        p.drawRoundedRect(QRectF(cx - cap_w / 2.0, cap_y, cap_w, cap_h),
                          cap_w / 2.0, cap_w / 2.0)

        # 托架：包住话筒头下部的 U 形弧（两端向上翘起，这就是"麦克风"的关键笔画）
        # 注意 Qt 角度逆时针、0° 在 3 点方向 → start=180° 扫 180° 才是**下半弧**
        br_w = cap_w * 2.10
        br_h = cap_w * 2.00
        br_y = cap_y - cap_h * 0.10
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawArc(QRectF(cx - br_w / 2.0, br_y, br_w, br_h), 180 * 16, 180 * 16)

        # 立柱 + 底座
        stem_y0 = br_y + br_h
        stem_y1 = H * 0.92
        p.drawLine(int(cx), int(stem_y0), int(cx), int(stem_y1))
        p.drawLine(int(cx - cap_w * 0.90), int(stem_y1),
                   int(cx + cap_w * 0.90), int(stem_y1))
        p.end()


# ═══════════════════════════════════════════════════
# 动态均衡器 — 状态可视化
# ═══════════════════════════════════════════════════
class EqualizerWidget(QWidget):
    """5 根动态柱状条，随监听/说话/识别状态动画"""

    def __init__(self, parent=None, bars=5):
        super().__init__(parent)
        self._bars = bars
        self._state = "off"   # off | idle | active
        self._heights = [0.15] * bars
        self._t = 0
        self.setFixedSize(bars * 5 + 4, 16)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(70)

    def set_state(self, state):
        """state: off (暂停/加载) | idle (监听) | active (说话/识别)"""
        if state != self._state:
            self._state = state
            if state == "off":
                self._heights = [0.15] * self._bars
        self.update()

    def _color(self):
        if self._state == "active":
            return QColor(Colors.ACCENT_GREEN)
        if self._state == "idle":
            return QColor(Colors.ACCENT_BLUE)
        return QColor(Colors.TEXT_MUTED)

    def _tick(self):
        if self._state == "off":
            return
        speed = 0.12 if self._state == "idle" else 0.22
        for i in range(self._bars):
            if self._state == "idle":
                # 静息也要有 3~8px 的起伏, 否则 5 根 2.5px 的条看起来像"......"
                target = 0.22 + 0.30 * abs(math.sin(self._t * 0.13 + i * 1.7))
            else:
                target = 0.35 + 0.65 * abs(math.sin(self._t * 0.17 + i * 1.9))
            self._heights[i] += (target - self._heights[i]) * speed
        self._t += 1
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = self._color()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color)
        bar_w = 3
        gap = 2
        n = self._bars
        total = n * bar_w + (n - 1) * gap
        x0 = (self.width() - total) / 2.0
        h = self.height()
        for i in range(n):
            bh = max(2.5, h * self._heights[i])
            r = QRectF(x0 + i * (bar_w + gap), h - bh, bar_w, bh)
            p.drawRoundedRect(r, 1.5, 1.5)
        p.end()

# ═══════════════════════════════════════════════════
# 主窗口
# ═══════════════════════════════════════════════════
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("实时转写 · SenseVoice")
        self.setMinimumSize(480, 540)
        self.resize(560, 720)

        self.card_count = 0
        self.last_ts = 0
        self._pinned = True
        self._opacity = 0.92
        self._recording = False      # 音频线程是否在跑
        self._rec_armed = True       # 引擎就绪后是否自动开始录制
        self._engine_ready = False
        self._closing = False

        self.core = None
        self.transcriber = None
        self.audio = None
        self._loader = None

        # 只构建 UI，模型后台加载 → 窗口秒开
        self._setup_ui()
        self._setup_shortcuts()
        self._setup_loader()

    # ── UI 构建 ──
    def _setup_ui(self):
        """构建精致的深色主题界面 — v6：顶栏录制开关 + 动态均衡器"""
        self.setStyleSheet(
            f"QMainWindow {{ background: {Colors.BG_DEEP}; }}"
            f"QToolTip {{ "
            f"  color: {Colors.TEXT_PRIMARY}; "
            f"  background: {Colors.BG_SURFACE}; "
            f"  border: 1px solid {Colors.BORDER_HOVER}; "
            f"  border-radius: 4px; "
            f"  padding: 4px 8px; "
            f"  font-size: 11px; "
            f"}}"
        )

        c = QWidget()
        self.setCentralWidget(c)
        out = QVBoxLayout(c)
        out.setContentsMargins(0, 0, 0, 0)
        out.setSpacing(0)

        # ══ 顶栏 ══
        self._build_topbar(out)

        # ══ 分隔线 ══
        sep = QFrame()
        sep.setFixedHeight(1)
        sep.setStyleSheet(f"background: {Colors.BORDER}; border: none; margin: 0 12px;")
        out.addWidget(sep)

        # ══ 历史记录滚动区（上方，占满全部空间） ══
        self._build_history_area()
        out.addWidget(self._history_stack, stretch=1)

        # ══ 底栏 ══
        self._build_bottombar(out)

        # ── 默认置顶 + 默认透明度 92% ──
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowStaysOnTopHint)
        self.setWindowOpacity(self._opacity)
        self._opacity_lbl.setText(f"{int(self._opacity * 100)}%")

    def _build_topbar(self, parent_layout):
        """顶栏：置顶 · 透明度 · 品牌 · 状态 · 录制开关（导出/清空已移到 底栏）"""
        bar = QFrame()
        bar.setFixedHeight(56)
        bar.setStyleSheet(
            f"QFrame {{ "
            f"  background: qlineargradient(x1:0,y1:0,x2:1,y2:0, "
            f"    stop:0 {Colors.BG_SURFACE}, stop:1 {Colors.BG_BASE}); "
            f"  border: none; "
            f"  border-bottom: 1px solid {Colors.BORDER}; "
            f"}}"
        )
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(10, 0, 12, 0)
        layout.setSpacing(8)

        # ── 置顶开关 (幽灵按钮: 选中只染色 + 淡底, 不做整块高饱和填充) ──
        self._pin_btn = QPushButton("📌")
        self._pin_btn.setFixedSize(26, 26)
        self._pin_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._pin_btn.setToolTip("切换窗口置顶（保持在所有窗口最前面）")
        self._pin_btn.setCheckable(True)
        self._pin_btn.setChecked(self._pinned)
        self._pin_btn.setStyleSheet(
            f"QPushButton {{ "
            f"  color: {Colors.TEXT_MUTED}; "
            f"  background: transparent; "
            f"  border: 1px solid {Colors.BORDER}; "
            f"  border-radius: 7px; "
            f"  font-size: 13px; "
            f"  padding: 0; "
            f"}}"
            f"QPushButton:hover {{ "
            f"  color: {Colors.TEXT_PRIMARY}; "
            f"  background: {Colors.BG_HOVER}; "
            f"  border-color: {Colors.BORDER_HOVER}; "
            f"}}"
            f"QPushButton:checked {{ "
            f"  color: {Colors.ACCENT_BLUE}; "
            f"  background: {rgba(Colors.ACCENT_BLUE, 0.14)}; "
            f"  border-color: {rgba(Colors.ACCENT_BLUE, 0.45)}; "
            f"}}"
        )
        self._pin_btn.clicked.connect(self._toggle_pin)
        layout.addWidget(self._pin_btn)

        # ── 透明度: 一体化分段控件 (− 92% + 同处一个容器, 比三个独立描边框整齐) ──
        op_box = QFrame()
        op_box.setFixedHeight(26)
        op_box.setStyleSheet(
            f"QFrame {{ background: {Colors.BG_BASE}; "
            f"  border: 1px solid {Colors.BORDER}; border-radius: 7px; }}"
        )
        op_l = QHBoxLayout(op_box)
        op_l.setContentsMargins(0, 0, 0, 0)
        op_l.setSpacing(0)

        _op_btn_css = (
            f"QPushButton {{ color: {Colors.TEXT_SECONDARY}; background: transparent;"
            f"  border: none; border-radius: 6px; font-size: 13px;"
            f"  font-weight: 700; padding: 0; }}"
            f"QPushButton:hover {{ color: {Colors.TEXT_PRIMARY};"
            f"  background: {Colors.BG_HOVER}; }}"
        )
        self._opacity_minus = QPushButton("−")
        self._opacity_minus.setFixedSize(22, 24)
        self._opacity_minus.setCursor(Qt.CursorShape.PointingHandCursor)
        self._opacity_minus.setToolTip("降低不透明度（更透明）")
        self._opacity_minus.setStyleSheet(_op_btn_css)
        self._opacity_minus.clicked.connect(lambda: self._change_opacity(-0.1))
        op_l.addWidget(self._opacity_minus)

        self._opacity_lbl = QLabel("100%")
        self._opacity_lbl.setFixedWidth(32)
        self._opacity_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._opacity_lbl.setStyleSheet(
            f"color: {Colors.TEXT_SECONDARY}; font-size: 10px; font-weight: 600;"
            "background: transparent; border: none;"
        )
        op_l.addWidget(self._opacity_lbl)

        self._opacity_plus = QPushButton("+")
        self._opacity_plus.setFixedSize(22, 24)
        self._opacity_plus.setCursor(Qt.CursorShape.PointingHandCursor)
        self._opacity_plus.setToolTip("提高不透明度（更不透明）")
        self._opacity_plus.setStyleSheet(_op_btn_css)
        self._opacity_plus.clicked.connect(lambda: self._change_opacity(+0.1))
        op_l.addWidget(self._opacity_plus)
        layout.addWidget(op_box)

        layout.addWidget(self._vdivider())

        # ── 麦克风 Logo ──
        self._mic_icon = MicrophoneIcon(size=18, color=Colors.ACCENT_BLUE)
        layout.addWidget(self._mic_icon)

        # ── 标题 ──
        title = QLabel("实时转写")
        title.setStyleSheet(
            f"color: {Colors.TEXT_PRIMARY}; font-size: 13px; font-weight: 600; "
            "background: transparent; border: none; letter-spacing: 1px;"
        )
        layout.addWidget(title)

        layout.addStretch(1)

        # ── 状态指示器 (均衡器 + 徽标) ──
        self._status_container = QFrame()
        self._status_container.setFixedHeight(28)
        self._status_container.setStyleSheet(
            f"QFrame {{ background: {Colors.BG_BASE}; border-radius: 14px; "
            f"border: 1px solid {Colors.BORDER}; }}"
        )
        status_layout = QHBoxLayout(self._status_container)
        status_layout.setContentsMargins(9, 0, 12, 0)
        status_layout.setSpacing(7)

        # 动态均衡器
        self._eq = EqualizerWidget(bars=5)
        self._eq.set_state("off")
        status_layout.addWidget(self._eq)

        self.badge = QLabel("加载模型中…")
        self.badge.setStyleSheet(
            f"color: {Colors.WARNING}; font-size: 11px; font-weight: 500; "
            "background: transparent; border: none;"
        )
        status_layout.addWidget(self.badge)

        layout.addWidget(self._status_container)

        layout.addWidget(self._vdivider())

        # ── 录制开关 (顶栏唯一主操作) ──
        self._rec_btn = QPushButton("● 录制中")
        self._rec_btn.setCheckable(True)
        self._rec_btn.setChecked(False)
        self._rec_btn.setFixedHeight(28)
        self._rec_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._rec_btn.setEnabled(False)  # 引擎就绪后启用
        self._rec_btn.setStyleSheet(self._rec_btn_style(False))
        self._rec_btn.clicked.connect(self._toggle_recording)
        layout.addWidget(self._rec_btn)

        parent_layout.addWidget(bar)

    def _vdivider(self):
        """顶栏/底栏里的竖向细分隔线"""
        d = QFrame()
        d.setFixedSize(1, 18)
        d.setStyleSheet(f"background: {Colors.BORDER_HOVER}; border: none;")
        return d

    @staticmethod
    def _rec_btn_style(recording):
        """录制开关两种状态样式"""
        if recording:
            # 柔和的"开启"态: 同色系淡底 + 亮色文字与描边, 避免整块高饱和填充压过整个界面
            return (
                f"QPushButton {{"
                f"  color: {Colors.ACCENT_GREEN};"
                f"  background: {rgba(Colors.ACCENT_GREEN, 0.20)};"
                f"  border: 1px solid {rgba(Colors.ACCENT_GREEN, 0.60)};"
                f"  border-radius: 14px;"
                f"  font-size: 11px; font-weight: 600;"
                f"  padding: 0 14px;"
                f"}}"
                f"QPushButton:hover {{"
                f"  background: {rgba(Colors.ACCENT_GREEN, 0.30)};"
                f"  border-color: {Colors.ACCENT_GREEN};"
                f"}}"
                f"QPushButton:disabled {{"
                f"  color: {Colors.TEXT_MUTED};"
                f"  background: transparent;"
                f"  border-color: {Colors.BORDER};"
                f"}}"
            )
        return (
            f"QPushButton {{"
            f"  color: {Colors.TEXT_SECONDARY};"
            f"  background: transparent;"
            f"  border: 1px solid {Colors.BORDER_HOVER};"
            f"  border-radius: 14px;"
            f"  font-size: 11px; font-weight: 500;"
            f"  padding: 0 14px;"
            f"}}"
            f"QPushButton:hover {{"
            f"  color: {Colors.ACCENT_GREEN};"
            f"  border-color: {rgba(Colors.ACCENT_GREEN, 0.55)};"
            f"}}"
            f"QPushButton:disabled {{"
            f"  color: {Colors.TEXT_MUTED};"
            f"  border-color: {Colors.BORDER};"
            f"}}"
        )

    def _update_rec_btn(self):
        """刷新录制开关的文案/选中/样式"""
        if self._recording:
            self._rec_btn.setText("● 录制中")
            self._rec_btn.setChecked(True)
            self._rec_btn.setToolTip("正在录制，点击暂停 (Ctrl+R)")
        else:
            self._rec_btn.setText("○ 已暂停")
            self._rec_btn.setChecked(False)
            self._rec_btn.setToolTip("已暂停，点击开始录制 (Ctrl+R)")
        self._rec_btn.setStyleSheet(self._rec_btn_style(self._recording))

    def _build_history_area(self):
        """构建历史记录滚动区域（上方），含空状态叠加"""
        self._history_stack = QStackedWidget()
        self._history_stack.setStyleSheet(
            f"QStackedWidget {{ background: {Colors.BG_DEEP}; }}"
        )

        # 页面 0：空状态
        self.empty_state = EmptyState()
        self._history_stack.addWidget(self.empty_state)

        # 页面 1：滚动卡片区
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet(
            f"QScrollArea {{ border: none; background: {Colors.BG_DEEP}; }}"
            f"QScrollBar:vertical {{ "
            f"  background: {Colors.BG_DEEP}; width: 6px; margin: 4px 2px; "
            f"}}"
            f"QScrollBar::handle:vertical {{ "
            f"  background: {Colors.BORDER_HOVER}; "
            f"  border-radius: 3px; min-height: 30px; "
            f"}}"
            f"QScrollBar::handle:vertical:hover {{ "
            f"  background: {Colors.TEXT_MUTED}; "
            f"}}"
            f"QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ "
            f"  height: 0px; "
            f"}}"
            f"QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ "
            f"  background: none; "
            f"}}"
        )

        self.cards_w = QWidget()
        self.cards_w.setObjectName("cardsContainer")
        self.cards_w.setStyleSheet(
            f"QWidget#cardsContainer {{ background: {Colors.BG_DEEP}; }}"
        )

        self.cards = QVBoxLayout(self.cards_w)
        self.cards.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.cards.setContentsMargins(14, 10, 14, 10)
        self.cards.setSpacing(6)
        self.cards.addStretch()

        scroll.setWidget(self.cards_w)
        self._history_stack.addWidget(scroll)

        # 初始显示空状态
        self._history_stack.setCurrentIndex(0)

    def _build_bottombar(self, parent_layout):
        """底栏：记录数 · 操作提示 · 导出 / 清空"""
        bar = QFrame()
        bar.setFixedHeight(34)
        bar.setStyleSheet(
            f"background: {Colors.BG_SURFACE}; border: none; "
            f"border-top: 1px solid {Colors.BORDER};"
        )
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(14, 0, 12, 0)
        layout.setSpacing(8)

        self._card_count_lbl = QLabel("")
        self._card_count_lbl.setStyleSheet(
            f"color: {Colors.TEXT_MUTED}; font-size: 10px; "
            "background: transparent; border: none;"
        )
        layout.addWidget(self._card_count_lbl)

        layout.addStretch(1)

        # 操作提示 (修正：原"右键更多"并无右键菜单，属误导文案)
        hint = QLabel("单击复制 · 双击编辑")
        hint.setStyleSheet(
            f"color: {Colors.TEXT_MUTED}; font-size: 10px; "
            "background: transparent; border: none;"
        )
        layout.addWidget(hint)

        layout.addWidget(self._vdivider())

        # ── 导出（复制全部文本）──
        self._export_btn = QPushButton("导出")
        self._export_btn.setFixedHeight(24)
        self._export_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._export_btn.setToolTip("复制全部识别文本 (Ctrl+Shift+C)")
        self._export_btn.setStyleSheet(self._export_btn_style("idle"))
        self._export_btn.clicked.connect(self._export_all)
        layout.addWidget(self._export_btn)

        # ── 清空（直接清空，无需确认） ──
        self._clear_btn = QPushButton("清空")
        self._clear_btn.setFixedHeight(24)
        self._clear_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._clear_btn.setToolTip("清空所有识别记录 (Ctrl+L)")
        self._clear_btn.setStyleSheet(
            f"QPushButton {{ "
            f"  color: {Colors.TEXT_MUTED}; "
            f"  background: transparent; "
            f"  border: 1px solid {Colors.BORDER}; "
            f"  border-radius: 6px; "
            f"  font-size: 10px; "
            f"  padding: 0 12px; "
            f"}}"
            f"QPushButton:hover {{ "
            f"  color: {Colors.ERROR}; "
            f"  background: {rgba(Colors.ERROR, 0.10)}; "
            f"  border-color: {rgba(Colors.ERROR, 0.40)}; "
            f"}}"
        )
        self._clear_btn.clicked.connect(self._clear)
        layout.addWidget(self._clear_btn)

        parent_layout.addWidget(bar)

    def _setup_shortcuts(self):
        """全局键盘快捷键"""
        # Ctrl+L: 清空（直接清空，无需确认）
        sc_clear = QShortcut(QKeySequence("Ctrl+L"), self)
        sc_clear.activated.connect(self._clear)

        # Ctrl+Shift+C: 导出全部
        sc_export = QShortcut(QKeySequence("Ctrl+Shift+C"), self)
        sc_export.activated.connect(self._export_all)

        # Ctrl+R: 录制开关
        sc_rec = QShortcut(QKeySequence("Ctrl+R"), self)
        sc_rec.activated.connect(self._toggle_recording)

    # ── 引擎加载 (后台线程, 窗口秒开) ──
    def _setup_loader(self):
        log.info("后台加载引擎: %s", FunASRCore.__name__)
        self._set_status("loading")
        if os.environ.get("MIC_GUI_NO_ENGINE"):
            log.info("MIC_GUI_NO_ENGINE=1，跳过引擎加载 (UI 调试模式)")
            self._rec_btn.setEnabled(False)
            self.badge.setText("UI 调试模式")
            return
        self._loader = ModelLoaderThread()
        self._loader.loaded.connect(self._on_engine_loaded)
        self._loader.failed.connect(self._on_engine_failed)
        self._loader.start()

    def _on_engine_loaded(self, core, backend):
        """模型加载完成 → 创建转录线程并开始录制"""
        if self._loader is None or self._closing:
            try:
                core.free()
            except Exception:
                pass
            return
        self.core = core
        log.info(f"推理后端: {backend}")

        self.transcriber = TranscribeThread(core=self.core)
        self.transcriber.result_ready.connect(self._on_result)
        self.transcriber.start()

        self._engine_ready = True
        self._rec_btn.setEnabled(True)

        if self._rec_armed:
            self._start_audio()
            self._recording = True
        self._update_rec_btn()

        if self._recording:
            self._set_status("listening")
        else:
            self._set_status("paused")
        log.info("SenseVoice 引擎就绪")

    def _on_engine_failed(self, msg):
        """模型加载失败 → 友好提示, 界面保持可操作"""
        log.error(f"引擎加载失败: {msg}")
        self._rec_btn.setEnabled(False)
        self.badge.setText("引擎不可用")
        self._status_container.setStyleSheet(
            f"background: {Colors.BG_SURFACE}; border-radius: 12px; "
            f"border: 1px solid {rgba(Colors.ERROR, 0.31)}; padding: 0;"
        )
        self.badge.setStyleSheet(
            f"color: {Colors.ERROR}; font-size: 11px; font-weight: 500; "
            "background: transparent; border: none;"
        )
        self._eq.set_state("off")
        QMessageBox.critical(
            self,
            "引擎加载失败",
            "语音引擎初始化失败，无法开始录制。\n\n"
            f"{msg}\n\n"
            f"请确认 funasr/ 目录下存在模型文件：\n"
            f"{os.path.join(FUNASR_DIR, FUNASR_MODEL_NAME)}\n"
            f"{os.path.join(FUNASR_DIR, FUNASR_VAD_NAME)}",
        )

    # ── 音频采集控制 ──
    def _start_audio(self):
        if self.audio is not None:
            return
        if self.transcriber is None:
            return
        log.info("启动音频采集")
        self.audio = AudioThread()
        self.audio.audio_ready.connect(self.transcriber.add_task)
        self.audio.status_msg.connect(self._on_status)
        self.audio.start()

    def _stop_audio(self):
        if self.audio is None:
            return
        log.info("停止音频采集")
        self.audio.stop()
        if not self.audio.wait(2000):
            log.warning("音频线程未及时退出")
        self.audio = None

    # ── 录制开关 ──
    def _toggle_recording(self):
        if not self._engine_ready:
            return
        if self._recording:
            self._recording = False
            self._rec_armed = False
            self._stop_audio()
            self._update_rec_btn()
            self._set_status("paused")
            if self.card_count == 0:
                self.empty_state.set_paused(True)
            log.info("录制已暂停")
        else:
            self._recording = True
            self._rec_armed = True
            self._start_audio()
            self._update_rec_btn()
            self._set_status("listening")
            self.empty_state.set_paused(False)
            log.info("录制已开始")

    # ── 状态更新 ──
    def _set_status(self, msg):
        """统一状态: 徽标文字 / 颜色 / 均衡器动画"""
        if msg == "listening":
            self.badge.setText("监听中")
            self._apply_status_style(Colors.SUCCESS)
            self._eq.set_state("idle")
        elif msg == "speaking":
            self.badge.setText("说话中")
            self._apply_status_style(Colors.WARNING)
            self._eq.set_state("active")
        elif msg == "processing":
            self.badge.setText("识别中")
            self._apply_status_style(Colors.INFO)
            self._eq.set_state("active")
        elif msg == "paused":
            self.badge.setText("已暂停")
            self._apply_status_style(Colors.TEXT_MUTED)
            self._eq.set_state("off")
        elif msg == "loading":
            self.badge.setText("加载模型中…")
            self._apply_status_style(Colors.WARNING)
            self._eq.set_state("off")
        elif msg.startswith("error:"):
            self.badge.setText("错误: " + msg.split(":", 1)[1])
            self._apply_status_style(Colors.ERROR)
            self._eq.set_state("off")
        elif msg.startswith("reconnect:"):
            self.badge.setText("重连中 (" + msg.split(":", 1)[1] + ")")
            self._apply_status_style(Colors.WARNING)
            self._eq.set_state("off")

    def _apply_status_style(self, color):
        self._status_container.setStyleSheet(
            f"QFrame {{ background: {Colors.BG_BASE}; border-radius: 14px; "
            f"border: 1px solid {rgba(color, 0.35)}; }}"
        )
        self.badge.setStyleSheet(
            f"color: {color}; font-size: 11px; font-weight: 500; "
            "background: transparent; border: none;"
        )

    def _on_status(self, msg):
        if self._closing:
            return
        self._set_status(msg)

    # ── 识别结果回调 ──
    def _on_result(self, text, ts, latency, utt_id=0, replace_last=False):
        if self._closing:
            return
        gap = ts - self.last_ts

        top_item = self.cards.itemAt(0) if self.card_count > 0 else None
        top_card = top_item.widget() if top_item else None
        editable = top_card is not None and not getattr(top_card, "_editing", False)
        owned = top_card is not None and getattr(top_card, "_utt_id", None) == utt_id

        # 同句的重解码, 但卡片正在被编辑 / 已被用户接管(脱钩) → 忽略, 别打扰用户
        if replace_last and not (editable and owned):
            log.info(f"忽略已接管的重解码 (utt={utt_id})")
            if self._recording:
                self._on_status("listening")
            else:
                self._set_status("paused")
            return

        if replace_last:
            # 同一句攒到更长音频后的**定稿**: 只替换本句那一段, 前缀(更早归并进来的句子)保持不动
            base = getattr(top_card, "_base_text", "") or ""
            merged = (base + " " + text).strip() if base else text
            top_card._utt_text = text
            if top_card.text != merged:
                top_card.text = merged
                top_card.text_widget.setText(merged)
            top_card.meta_lbl.setText(f"延迟 {latency:.1f}s")
        elif gap < SEGMENT_GAP and editable and getattr(top_card, "_utt_id", None) is not None:
            # 5秒内连续说话 → 归并到上一张卡片: 把它的完整内容冻结为前缀, 本句作为可替换段
            # (顶部卡片若已被用户编辑接管, _utt_id 为 None → 不并入, 另开新卡)
            top_card._base_text = top_card.text
            top_card._utt_id = utt_id
            top_card._utt_text = text
            top_card.text = (top_card.text + " " + text).strip()
            top_card.text_widget.setText(top_card.text)
            top_card.meta_lbl.setText(f"延迟 {latency:.1f}s")
        else:
            # 创建新卡片，插入到最顶部（最新优先）
            self.card_count += 1
            card = Card(text, self.card_count, latency)
            card._utt_id = utt_id
            card._utt_text = text
            card._base_text = ""
            card.delete_requested.connect(self._delete_card)
            self.cards.insertWidget(0, card)
            card.play_appear()
            # 重新编号：最新=#1 在最上面
            self._renumber_cards()

            # 显示卡片区（隐藏空状态）
            if self.card_count == 1:
                self._history_stack.setCurrentIndex(1)

        self.last_ts = ts

        # 恢复监听状态（若录制仍在进行）
        if self._recording:
            self._on_status("listening")
        else:
            self._set_status("paused")

        # 滚动到顶部（最新内容在最上面）
        QTimer.singleShot(50, self._scroll_history_to_top)

        # 更新底栏计数
        self._update_card_count()

    # ── 卡片操作 ──
    def _delete_card(self, card):
        """删除单张卡片"""
        self.card_count -= 1
        # 先从布局移除，再延迟销毁
        self.cards.removeWidget(card)
        card.hide()
        card.deleteLater()

        # 重新编号
        self._renumber_cards()

        # 如果全部删完，显示空状态
        if self.card_count == 0:
            self._history_stack.setCurrentIndex(0)
            self.empty_state.set_paused(not self._recording)

        self._update_card_count()
        log.info("删除卡片")

    def _renumber_cards(self):
        """重新给卡片编号"""
        idx = 0
        for i in range(self.cards.count()):
            item = self.cards.itemAt(i)
            if item and item.widget() and isinstance(item.widget(), Card):
                idx += 1
                item.widget().idx_lbl.setText(f"#{idx}")
        self.card_count = idx

    def _update_card_count(self):
        """更新底栏卡片计数"""
        if self.card_count > 0:
            self._card_count_lbl.setText(f"共 {self.card_count} 条记录")
        else:
            self._card_count_lbl.setText("")

    def _scroll_history_to_top(self):
        """滚动历史区到最顶部（最新卡片在最上面）"""
        scroll = self._history_stack.widget(1)  # index 1 = scroll area
        if isinstance(scroll, QScrollArea):
            sb = scroll.verticalScrollBar()
            sb.setValue(0)

    # ── 导出全部 ──
    def _export_all(self):
        """复制所有卡片文本到剪贴板"""
        texts = []
        for i in range(self.cards.count()):
            item = self.cards.itemAt(i)
            if item and item.widget() and isinstance(item.widget(), Card):
                card = item.widget()
                texts.append(f"[{card.card_time}] {card.text}")

        if not texts:
            self._export_btn.setText("无记录")
            self._export_btn.setStyleSheet(self._export_btn_style("muted"))
            QTimer.singleShot(1200, lambda: (
                self._export_btn.setText("导出"),
                self._export_btn.setStyleSheet(self._export_btn_style("idle")),
            ))
            return

        full = "\n\n".join(texts)
        pyperclip.copy(full)
        log.info(f"导出 {len(texts)} 条记录")

        # 按钮反馈
        self._export_btn.setText("✓ 已复制")
        self._export_btn.setStyleSheet(self._export_btn_style("done"))
        QTimer.singleShot(1500, lambda: (
            self._export_btn.setText("导出"),
            self._export_btn.setStyleSheet(self._export_btn_style("idle")),
        ))

    @staticmethod
    def _export_btn_style(kind="idle"):
        """导出按钮的三种外观（底栏控件统一的 6px 圆角 / 10px 字号）"""
        base = "border-radius: 6px; font-size: 10px; padding: 0 12px;"
        if kind == "done":
            return (
                f"QPushButton {{ color: {Colors.SUCCESS};"
                f"  background: {rgba(Colors.SUCCESS, 0.12)};"
                f"  border: 1px solid {rgba(Colors.SUCCESS, 0.40)}; {base} }}"
            )
        if kind == "muted":
            return (
                f"QPushButton {{ color: {Colors.TEXT_MUTED};"
                f"  background: transparent;"
                f"  border: 1px solid {Colors.BORDER}; {base} }}"
            )
        return (
            f"QPushButton {{ color: {Colors.ACCENT_TEAL};"
            f"  background: {rgba(Colors.ACCENT_TEAL, 0.08)};"
            f"  border: 1px solid {rgba(Colors.ACCENT_TEAL, 0.30)}; {base} }}"
            f"QPushButton:hover {{ background: {rgba(Colors.ACCENT_TEAL, 0.16)};"
            f"  border-color: {rgba(Colors.ACCENT_TEAL, 0.60)}; }}"
        )

    # ── 透明度调节 ──
    def _change_opacity(self, delta):
        """调整窗口透明度，范围 0.2 ~ 1.0"""
        self._opacity = max(0.2, min(1.0, self._opacity + delta))
        self.setWindowOpacity(self._opacity)
        pct = int(self._opacity * 100)
        self._opacity_lbl.setText(f"{pct}%")
        log.info(f"透明度: {pct}%")

    # ── 窗口置顶切换 ──
    def _toggle_pin(self):
        """切换窗口置顶状态"""
        self._pinned = not self._pinned
        if self._pinned:
            self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowStaysOnTopHint)
        else:
            self.setWindowFlags(self.windowFlags() & ~Qt.WindowType.WindowStaysOnTopHint)
        self._pin_btn.setChecked(self._pinned)
        self.show()  # 重新显示以应用窗口标志变更
        log.info(f"窗口置顶: {'ON' if self._pinned else 'OFF'}")

    def _clear(self):
        """清空所有卡片"""
        for i in range(self.cards.count() - 1, -1, -1):
            item = self.cards.itemAt(i)
            if item and item.widget() and isinstance(item.widget(), Card):
                w = item.widget()
                self.cards.removeWidget(w)
                w.deleteLater()
        self.card_count = 0
        self.last_ts = 0
        self.cards.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._history_stack.setCurrentIndex(0)
        self.empty_state.set_paused(not self._recording)
        self._card_count_lbl.setText("")
        log.info("清空全部记录")

    # ── 窗口事件 ──
    def resizeEvent(self, event):
        """窗口大小变化时调整卡片宽度"""
        super().resizeEvent(event)
        new_width = self.width() - 60  # 留出边距
        for i in range(self.cards.count()):
            item = self.cards.itemAt(i)
            if item and item.widget() and isinstance(item.widget(), Card):
                w = item.widget()
                if w.minimumWidth() != max(200, new_width):
                    w.setMinimumWidth(max(200, new_width))

    def closeEvent(self, e):
        """优雅关闭：停止线程 → 等待完成 → 释放资源"""
        if self._closing:
            e.accept()
            return
        self._closing = True
        log.info("正在关闭...")

        # 0. 停止后台模型加载
        loader = self._loader
        self._loader = None
        if loader is not None:
            try:
                loader.loaded.disconnect(self._on_engine_loaded)
                loader.failed.disconnect(self._on_engine_failed)
            except Exception:
                pass
            loader.stop()
            if not loader.wait(1500):
                log.warning("模型加载线程超时，强制终止")
                loader.terminate()

        # 1. 停止音频采集
        if self.audio is not None:
            self.audio.stop()
            if not self.audio.wait(3000):
                log.warning("音频线程超时，强制终止")
                self.audio.terminate()
            self.audio = None

        # 2. 停止转录引擎
        if self.transcriber is not None:
            self.transcriber.stop()
            if not self.transcriber.wait(5000):
                log.warning("转录线程超时，强制终止")
                self.transcriber.terminate()
            self.transcriber = None

        # 释放常驻推理核心
        if self.core is not None:
            try:
                self.core.free()
            except Exception:
                pass
            self.core = None

        log.info("已关闭")
        e.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    # 全局深色调色板
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(Colors.BG_DEEP))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(Colors.TEXT_PRIMARY))
    palette.setColor(QPalette.ColorRole.Base, QColor(Colors.BG_SURFACE))
    palette.setColor(QPalette.ColorRole.Text, QColor(Colors.TEXT_PRIMARY))
    palette.setColor(QPalette.ColorRole.Button, QColor(Colors.BG_SURFACE))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(Colors.TEXT_PRIMARY))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(Colors.ACCENT_BLUE))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor(Colors.TEXT_PRIMARY))
    app.setPalette(palette)

    _icon = app_icon()
    app.setWindowIcon(_icon)

    w = MainWindow()
    w.setWindowIcon(_icon)
    w.show()
    sys.exit(app.exec())
