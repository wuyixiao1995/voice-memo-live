#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
实时语音转写 - PyQt6 GUI v4
SenseVoice GGUF 引擎 | 说完即显 | 单击复制 | 双击编辑 | 精致 UI
"""

import sys
import os
import time
import queue
import logging
import subprocess
import tempfile
import wave
import numpy as np
import sounddevice as sd
import pyperclip
from datetime import datetime
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QVBoxLayout, QHBoxLayout,
    QScrollArea, QWidget, QLabel, QPushButton, QFrame, QTextEdit,
    QMessageBox, QGraphicsOpacityEffect, QSizePolicy, QMenu,
)
from PyQt6.QtCore import (
    Qt, QThread, pyqtSignal, QTimer, QEvent,
    QPropertyAnimation, QEasingCurve, QPoint, QRect, QSize,
    QParallelAnimationGroup, QSequentialAnimationGroup,
)
from PyQt6.QtGui import (
    QFont, QKeySequence, QShortcut, QColor, QFontMetrics,
    QAction, QPalette, QLinearGradient, QBrush,
)

# ── 日志 ──
LOG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mic_gui.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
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

SAMPLE_RATE = 48000
SENSEVOICE_RATE = 16000
SILENCE_THRESHOLD = 0.01
SILENCE_TRIGGER = 0.3
SEGMENT_GAP = 5.0
BLOCK_SIZE = 1024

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

# ── 简繁转换 (SenseVoice 原生输出简体中文，保留后处理以防万一) ──


# ═══════════════════════════════════════════════════
# 音频采集 — 稳定性增强版
# ═══════════════════════════════════════════════════
class AudioThread(QThread):
    audio_ready = pyqtSignal(np.ndarray, float, float)
    status_msg = pyqtSignal(str)

    MAX_RETRIES = 5
    RETRY_DELAY = 2.0  # 秒

    def __init__(self):
        super().__init__()
        self.running = True
        self.buffer = []
        self.last_speech = 0
        self.in_speech = False

    def run(self):
        retries = 0
        while self.running:
            try:
                stream = sd.InputStream(
                    callback=self._cb, channels=1,
                    samplerate=SAMPLE_RATE, blocksize=BLOCK_SIZE,
                    dtype=np.float32
                )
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
        vol = float(np.max(np.abs(indata)))
        if vol > SILENCE_THRESHOLD:
            self.last_speech = time.time()
            if not self.in_speech:
                self.in_speech = True
                self.status_msg.emit("speaking")
            self.buffer.append(indata.copy())
        elif self.in_speech:
            self.buffer.append(indata.copy())
            if time.time() - self.last_speech >= SILENCE_TRIGGER and self.buffer:
                audio = np.concatenate(self.buffer).flatten()
                dur = len(audio) / SAMPLE_RATE
                self.buffer.clear()
                self.in_speech = False
                if dur >= 0.5:
                    self.status_msg.emit("processing")
                    self.audio_ready.emit(audio, dur, time.time())
                else:
                    self.status_msg.emit("listening")

    def stop(self):
        self.running = False


# ═══════════════════════════════════════════════════
# 推理引擎 — SenseVoice GGUF subprocess
# ═══════════════════════════════════════════════════
class TranscribeThread(QThread):
    result_ready = pyqtSignal(str, float, float)

    def __init__(self):
        super().__init__()
        self.task_queue = queue.Queue()
        self.running = True
        self._dropped_count = 0  # 丢弃任务计数

    def add_task(self, audio, capture_time):
        if self.task_queue.qsize() > 3:
            try:
                self.task_queue.get_nowait()
                self._dropped_count += 1
                if self._dropped_count % 5 == 0:
                    log.warning(f"队列堆积，已丢弃 {self._dropped_count} 个任务")
            except queue.Empty:
                pass
        self.task_queue.put((audio, capture_time))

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
                audio, cap_time = self.task_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                # 重采样 48k→16k
                n = len(audio)
                m = int(n * SENSEVOICE_RATE / SAMPLE_RATE)
                x = np.interp(
                    np.linspace(0, n, m),
                    np.linspace(0, n, n), audio
                ).astype(np.float32)

                # 写入临时 WAV (放在 funasr 目录避免中文路径问题)
                fd, tmp_path = tempfile.mkstemp(suffix=".wav", prefix="sv_", dir=FUNASR_DIR)
                os.close(fd)
                self._write_wav(x, SENSEVOICE_RATE, tmp_path)
                tmp_name = os.path.basename(tmp_path)

                # 调用 SenseVoice GGUF 二进制 (cwd=funasr 目录, 用相对路径避开中文路径不兼容)
                proc = subprocess.run(
                    [FUNASR_BIN, "-m", FUNASR_MODEL_NAME, "--vad", FUNASR_VAD_NAME, "-a", tmp_name],
                    capture_output=True, text=True, encoding="utf-8", errors="replace",
                    timeout=30, cwd=FUNASR_DIR,
                )

                # 清理临时文件
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

                if proc.returncode != 0:
                    err = proc.stderr.strip() if proc.stderr else "未知错误"
                    log.error(f"SenseVoice 错误: {err}")
                    continue

                text = (proc.stdout or "").strip()
                # SenseVoice 输出已经是简体中文，只需做基本清洗
                text = text.strip()
                # 移除可能的 [sensevoice] 等调试前缀
                if "\n" in text:
                    text = text.split("\n")[-1].strip()

                if text:
                    latency = time.time() - cap_time
                    log.info(f"识别: {text} (延迟{latency:.1f}s)")
                    self.result_ready.emit(text, time.time(), latency)
            except subprocess.TimeoutExpired:
                log.error("SenseVoice 推理超时")
            except Exception as e:
                log.error(f"转录失败: {e}")

    def stop(self):
        self.running = False


# ═══════════════════════════════════════════════════
# 优化版卡片组件
# ═══════════════════════════════════════════════════
class Card(QFrame):
    """精致的识别结果卡片，支持淡入动画、悬停效果、右键菜单"""

    delete_requested = pyqtSignal(object)  # 请求删除自己

    def __init__(self, text, index, latency=0):
        super().__init__()
        self.text = text
        self._editing = False
        self._hovering = False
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

        # 第二行：元数据 (延迟 + 操纵提示)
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
        self._setup_animation()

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
        self.setStyleSheet(
            f"Card#card {{ "
            f"  background: {Colors.BG_HOVER}; "
            f"  border: 1px solid {Colors.BORDER_HOVER}; "
            f"  border-radius: 6px; "
            f"}}"
            f"Card#card QFrame#cardInner {{ "
            f"  background: {Colors.BG_HOVER}; "
            f"  border-radius: 6px; "
            f"}}"
        )

    def leaveEvent(self, e):
        self._hovering = False
        self._actions.hide()
        self.setStyleSheet(
            f"Card#card {{ "
            f"  background: {Colors.BG_SURFACE}; "
            f"  border: 1px solid {Colors.BORDER}; "
            f"  border-radius: 6px; "
            f"}}"
            f"Card#card QFrame#cardInner {{ "
            f"  background: {Colors.BG_SURFACE}; "
            f"  border-radius: 6px; "
            f"}}"
        )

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
            f"selection-background-color: {Colors.ACCENT_BLUE}40;"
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

        # 图标区域
        icon_area = QLabel()
        icon_area.setFixedSize(64, 64)
        icon_area.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon_area.setStyleSheet(
            f"background: {Colors.BG_SURFACE}; "
            f"border: 2px dashed {Colors.BORDER}; "
            f"border-radius: 32px; "
            f"font-size: 24px;"
        )
        icon_area.setText("🎤")
        layout.addWidget(icon_area, alignment=Qt.AlignmentFlag.AlignCenter)

        title = QLabel("开始说话")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet(
            f"color: {Colors.TEXT_SECONDARY}; font-size: 15px; font-weight: 600;"
        )
        layout.addWidget(title)

        subtitle = QLabel(
            "对着麦克风说话，说完停顿片刻\n"
            "语音将自动转为文字显示在这里"
        )
        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        subtitle.setStyleSheet(
            f"color: {Colors.TEXT_MUTED}; font-size: 11px; line-height: 1.6;"
        )
        layout.addWidget(subtitle)

        # 快捷键提示
        shortcuts = QLabel(
            "单击卡片 = 复制文字  ·  双击卡片 = 编辑  ·  Ctrl+L = 清空"
        )
        shortcuts.setAlignment(Qt.AlignmentFlag.AlignCenter)
        shortcuts.setStyleSheet(
            f"color: {Colors.BORDER_HOVER}; font-size: 9px;"
        )
        layout.addWidget(shortcuts)


# ═══════════════════════════════════════════════════
# 脉冲动画辅助类
# ═══════════════════════════════════════════════════
class PulseAnimation(QPropertyAnimation):
    """无限循环的脉冲动画"""
    def __init__(self, target, prop, min_val, max_val, duration=1200):
        super().__init__(target, prop)
        self.setDuration(duration)
        self.setStartValue(min_val)
        self.setEndValue(max_val)
        self.setEasingCurve(QEasingCurve.Type.InOutSine)
        self.setLoopCount(-1)  # 无限循环


# ═══════════════════════════════════════════════════
# 主窗口 - 全面重设计
# ═══════════════════════════════════════════════════
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("实时转写 · SenseVoice")
        self.setMinimumSize(480, 540)
        self.resize(520, 680)
        self.card_count = 0
        self.last_ts = 0
        self._setup_ui()
        self._setup_shortcuts()
        self._setup_model()
        self._start_audio()

    # ── UI 构建 ──
    def _setup_ui(self):
        """构建精致的深色主题界面"""
        # 全局基础样式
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

        # ══ 内容区 (scroll + empty state 叠放) ══
        self._stack = QVBoxLayout()
        self._stack.setContentsMargins(0, 0, 0, 0)
        self._stack.setSpacing(0)

        # 空状态
        self.empty_state = EmptyState()
        self._stack.addWidget(self.empty_state)

        # 滚动卡片区 (初始隐藏)
        self._build_card_area()
        self.scroll.hide()
        self._stack.addWidget(self.scroll)

        out.addLayout(self._stack, stretch=1)

        # ══ 底栏 ══
        self._build_bottombar(out)

    def _build_topbar(self, parent_layout):
        """构建精致的顶部导航栏"""
        bar = QFrame()
        bar.setFixedHeight(48)
        bar.setStyleSheet(
            f"QFrame {{ "
            f"  background: qlineargradient(x1:0,y1:0,x2:1,y2:0, "
            f"    stop:0 {Colors.BG_SURFACE}, stop:1 {Colors.BG_BASE}); "
            f"  border: none; "
            f"  border-bottom: 1px solid {Colors.BORDER}; "
            f"}}"
        )
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(16, 0, 12, 0)
        layout.setSpacing(10)

        # Logo / 标题
        logo_area = QHBoxLayout()
        logo_area.setSpacing(8)

        # 小图标
        icon_lbl = QLabel("◈")
        icon_lbl.setStyleSheet(
            f"color: {Colors.ACCENT_BLUE}; font-size: 16px; "
            "background: transparent; border: none;"
        )
        logo_area.addWidget(icon_lbl)

        title = QLabel("实时转写")
        title.setStyleSheet(
            f"color: {Colors.TEXT_PRIMARY}; font-size: 15px; font-weight: 700; "
            "background: transparent; border: none; letter-spacing: 1px;"
        )
        logo_area.addWidget(title)

        layout.addLayout(logo_area)

        # 状态指示器
        self._status_container = QFrame()
        self._status_container.setStyleSheet(
            f"background: {Colors.BG_SURFACE}; border-radius: 12px; "
            f"border: 1px solid {Colors.BORDER}; padding: 0;"
        )
        status_layout = QHBoxLayout(self._status_container)
        status_layout.setContentsMargins(10, 2, 10, 2)
        status_layout.setSpacing(6)

        # 脉冲圆点
        self._pulse_dot = QLabel("●")
        self._pulse_dot.setStyleSheet(
            f"color: {Colors.SUCCESS}; font-size: 9px; "
            "background: transparent; border: none;"
        )
        status_layout.addWidget(self._pulse_dot)

        self.badge = QLabel("监听中")
        self.badge.setStyleSheet(
            f"color: {Colors.SUCCESS}; font-size: 11px; font-weight: 500; "
            "background: transparent; border: none;"
        )
        status_layout.addWidget(self.badge)

        layout.addWidget(self._status_container)
        layout.addStretch()

        # 模型标签
        model_badge = QFrame()
        model_badge.setStyleSheet(
            f"background: {Colors.BG_ACTIVE}; border-radius: 4px; "
            f"border: 1px solid {Colors.BORDER};"
        )
        mb_layout = QHBoxLayout(model_badge)
        mb_layout.setContentsMargins(8, 1, 8, 1)
        mb_layout.setSpacing(4)

        dot = QLabel("◆")
        dot.setStyleSheet(
            f"color: {Colors.ACCENT_MAUVE}; font-size: 7px; "
            "background: transparent; border: none;"
        )
        mb_layout.addWidget(dot)

        self.model_lbl = QLabel("SenseVoice · Q8")
        self.model_lbl.setStyleSheet(
            f"color: {Colors.TEXT_SECONDARY}; font-size: 10px; "
            "background: transparent; border: none;"
        )
        mb_layout.addWidget(self.model_lbl)
        layout.addWidget(model_badge)

        layout.addSpacing(6)

        # 导出按钮
        self._export_btn = QPushButton("导出")
        self._export_btn.setFixedHeight(24)
        self._export_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._export_btn.setToolTip("复制全部识别文本 (Ctrl+Shift+C)")
        self._export_btn.setStyleSheet(
            f"QPushButton {{ "
            f"  color: {Colors.ACCENT_TEAL}; "
            f"  background: transparent; "
            f"  border: 1px solid {Colors.ACCENT_TEAL}40; "
            f"  border-radius: 4px; "
            f"  font-size: 10px; "
            f"  padding: 0 10px; "
            f"}}"
            f"QPushButton:hover {{ "
            f"  background: {Colors.ACCENT_TEAL}20; "
            f"  border-color: {Colors.ACCENT_TEAL}; "
            f"}}"
        )
        self._export_btn.clicked.connect(self._export_all)
        layout.addWidget(self._export_btn)

        # 清空按钮
        self._clear_btn = QPushButton("清空")
        self._clear_btn.setFixedHeight(24)
        self._clear_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._clear_btn.setToolTip("清空所有识别记录 (Ctrl+L)")
        self._clear_btn.setStyleSheet(
            f"QPushButton {{ "
            f"  color: {Colors.TEXT_MUTED}; "
            f"  background: transparent; "
            f"  border: 1px solid {Colors.BORDER}; "
            f"  border-radius: 4px; "
            f"  font-size: 10px; "
            f"  padding: 0 10px; "
            f"}}"
            f"QPushButton:hover {{ "
            f"  color: {Colors.ERROR}; "
            f"  background: {Colors.ERROR}15; "
            f"  border-color: {Colors.ERROR}50; "
            f"}}"
        )
        self._clear_btn.clicked.connect(self._confirm_clear)
        layout.addWidget(self._clear_btn)

        parent_layout.addWidget(bar)

    def _build_card_area(self):
        """构建可滚动的卡片列表区域"""
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setStyleSheet(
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

        self.scroll.setWidget(self.cards_w)

    def _build_bottombar(self, parent_layout):
        """构建底部状态栏"""
        bar = QFrame()
        bar.setFixedHeight(26)
        bar.setStyleSheet(
            f"background: {Colors.BG_SURFACE}; border: none; "
            f"border-top: 1px solid {Colors.BORDER};"
        )
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(16, 0, 16, 0)
        layout.setSpacing(8)

        self._card_count_lbl = QLabel("")
        self._card_count_lbl.setStyleSheet(
            f"color: {Colors.TEXT_MUTED}; font-size: 9px; "
            "background: transparent; border: none;"
        )
        layout.addWidget(self._card_count_lbl)

        layout.addStretch()

        # 窗口尺寸信息
        hint = QLabel("单击复制 · 双击编辑 · 右键更多")
        hint.setStyleSheet(
            f"color: {Colors.TEXT_MUTED}; font-size: 9px; "
            "background: transparent; border: none;"
        )
        layout.addWidget(hint)

        parent_layout.addWidget(bar)

    def _setup_shortcuts(self):
        """全局键盘快捷键"""
        # Ctrl+L: 清空
        sc_clear = QShortcut(QKeySequence("Ctrl+L"), self)
        sc_clear.activated.connect(self._confirm_clear)

        # Ctrl+Shift+C: 导出全部
        sc_export = QShortcut(QKeySequence("Ctrl+Shift+C"), self)
        sc_export.activated.connect(self._export_all)

        # Ctrl+F: 聚焦搜索 (预留)
        # sc_search = QShortcut(QKeySequence("Ctrl+F"), self)
        # sc_search.activated.connect(self._focus_search)

    # ── 模型加载 ──
    def _setup_model(self):
        log.info("初始化 SenseVoice GGUF 引擎")
        # 验证二进制和模型文件存在
        if not os.path.isfile(FUNASR_BIN):
            raise FileNotFoundError(f"SenseVoice 二进制不存在: {FUNASR_BIN}")
        model_path = os.path.join(FUNASR_DIR, FUNASR_MODEL_NAME)
        vad_path = os.path.join(FUNASR_DIR, FUNASR_VAD_NAME)
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"SenseVoice 模型不存在: {model_path}")
        if not os.path.isfile(vad_path):
            raise FileNotFoundError(f"VAD 模型不存在: {vad_path}")

        self.transcriber = TranscribeThread()
        self.transcriber.result_ready.connect(self._on_result)
        self.transcriber.start()
        log.info("SenseVoice 引擎就绪")

    def _start_audio(self):
        log.info("启动音频采集")
        self.audio = AudioThread()
        self.audio.audio_ready.connect(lambda a, d, ct: self.transcriber.add_task(a, ct))
        self.audio.status_msg.connect(self._on_status)
        self.audio.start()

    # ── 状态更新 (动画增强) ──
    def _on_status(self, msg):
        """更新状态指示器"""
        status_map = {
            "listening":  ("监听中", Colors.SUCCESS),
            "speaking":   ("说话中", Colors.WARNING),
            "processing": ("识别中", Colors.INFO),
        }

        # 处理错误/重连状态
        if msg and msg.startswith("error:"):
            err_text = msg.split(":", 1)[1]
            self.badge.setText(f"错误: {err_text}")
            self._status_container.setStyleSheet(
                f"background: {Colors.BG_SURFACE}; border-radius: 12px; "
                f"border: 1px solid {Colors.ERROR}50; padding: 0;"
            )
            self.badge.setStyleSheet(
                f"color: {Colors.ERROR}; font-size: 10px; font-weight: 500; "
                "background: transparent; border: none;"
            )
            self._pulse_dot.setStyleSheet(
                f"color: {Colors.ERROR}; font-size: 9px; "
                "background: transparent; border: none;"
            )
            return

        if msg and msg.startswith("reconnect:"):
            retry_num = msg.split(":", 1)[1]
            self.badge.setText(f"重连中 ({retry_num})")
            self._status_container.setStyleSheet(
                f"background: {Colors.BG_SURFACE}; border-radius: 12px; "
                f"border: 1px solid {Colors.WARNING}50; padding: 0;"
            )
            self.badge.setStyleSheet(
                f"color: {Colors.WARNING}; font-size: 10px; font-weight: 500; "
                "background: transparent; border: none;"
            )
            self._pulse_dot.setStyleSheet(
                f"color: {Colors.WARNING}; font-size: 9px; "
                "background: transparent; border: none;"
            )
            return

        if msg not in status_map:
            return

        text, color = status_map[msg]
        self.badge.setText(text)

        # 更新状态容器样式
        accent = color + "25"  # 半透明
        self._status_container.setStyleSheet(
            f"background: {Colors.BG_SURFACE}; border-radius: 12px; "
            f"border: 1px solid {accent}; padding: 0;"
        )
        self.badge.setStyleSheet(
            f"color: {color}; font-size: 11px; font-weight: 500; "
            "background: transparent; border: none;"
        )
        self._pulse_dot.setStyleSheet(
            f"color: {color}; font-size: 9px; "
            "background: transparent; border: none;"
        )

    # ── 识别结果回调 ──
    def _on_result(self, text, ts, latency):
        gap = ts - self.last_ts

        if gap < SEGMENT_GAP and self.card_count > 0:
            # 追加到上一张卡片
            item = self.cards.itemAt(self.card_count - 1)
            if item and item.widget():
                card = item.widget()
                card.text = card.text + " " + text
                card.text_widget.setText(card.text)
                card.meta_lbl.setText(f"延迟 {latency:.1f}s")
        else:
            # 新建卡片
            self.card_count += 1
            card = Card(text, self.card_count, latency)

            # 连接删除信号
            card.delete_requested.connect(self._delete_card)

            # 插入卡片 (在 stretch 之前)
            self.cards.insertWidget(self.cards.count() - 1, card)

            # 播放淡入动画
            card.play_appear()

            # 隐藏空状态，显示卡片区
            self.empty_state.hide()
            self.scroll.show()

        self.last_ts = ts

        # 恢复监听状态
        self._on_status("listening")

        # 自动滚到底部
        QTimer.singleShot(50, self._scroll_to_bottom)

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
            self.last_ts = 0
            self.empty_state.show()
            self.scroll.hide()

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

    def _scroll_to_bottom(self):
        """滚动到最底部"""
        sb = self.scroll.verticalScrollBar()
        sb.setValue(sb.maximum())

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
            return

        full = "\n\n".join(texts)
        pyperclip.copy(full)
        log.info(f"导出 {len(texts)} 条记录")

        # 按钮反馈
        self._export_btn.setText("✓ 已复制")
        self._export_btn.setStyleSheet(
            f"QPushButton {{ "
            f"  color: {Colors.SUCCESS}; "
            f"  background: {Colors.SUCCESS}15; "
            f"  border: 1px solid {Colors.SUCCESS}40; "
            f"  border-radius: 4px; "
            f"  font-size: 10px; "
            f"  padding: 0 10px; "
            f"}}"
        )
        QTimer.singleShot(1500, lambda: (
            self._export_btn.setText("导出"),
            self._export_btn.setStyleSheet(
                f"QPushButton {{ "
                f"  color: {Colors.ACCENT_TEAL}; "
                f"  background: transparent; "
                f"  border: 1px solid {Colors.ACCENT_TEAL}40; "
                f"  border-radius: 4px; "
                f"  font-size: 10px; "
                f"  padding: 0 10px; "
                f"}}"
                f"QPushButton:hover {{ "
                f"  background: {Colors.ACCENT_TEAL}20; "
                f"  border-color: {Colors.ACCENT_TEAL}; "
                f"}}"
            ),
        ))

    # ── 清空 (带确认) ──
    def _confirm_clear(self):
        if self.card_count == 0:
            return
        reply = QMessageBox.question(
            self, "确认清空",
            f"确定要清空全部 {self.card_count} 条记录吗？\n\n"
            "建议先「导出」保存文字内容。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._clear()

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
        self.empty_state.show()
        self.scroll.hide()
        self._card_count_lbl.setText("")
        log.info("清空卡片")

    # ── 窗口事件 ──
    def resizeEvent(self, event):
        """窗口大小变化时调整卡片宽度"""
        super().resizeEvent(event)
        new_width = self.width() - 60  # 留出边距
        for i in range(self.cards.count()):
            item = self.cards.itemAt(i)
            if item and item.widget() and isinstance(item.widget(), Card):
                item.widget().setMinimumWidth(max(200, new_width))

    def closeEvent(self, e):
        """优雅关闭：停止线程 → 等待完成 → 释放资源"""
        log.info("正在关闭...")

        # 1. 停止音频采集
        self.audio.stop()
        if not self.audio.wait(3000):
            log.warning("音频线程超时，强制终止")
            self.audio.terminate()

        # 2. 停止转录引擎
        self.transcriber.stop()
        if not self.transcriber.wait(5000):
            log.warning("转录线程超时，强制终止")
            self.transcriber.terminate()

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

    w = MainWindow()
    w.show()
    sys.exit(app.exec())
