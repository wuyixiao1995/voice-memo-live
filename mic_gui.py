#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Whisper 实时语音转文字 - PyQt6 GUI
自动连接麦克风 | GPU加速 | 5s停顿分句 | 点击复制
"""

import sys
import time
import queue
import numpy as np
import sounddevice as sd
import whisper
import pyperclip
from datetime import datetime
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QVBoxLayout, QHBoxLayout,
    QScrollArea, QWidget, QLabel, QPushButton, QFrame,
    QSizePolicy, QTextEdit, QLineEdit
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QTimer, QEvent
from PyQt6.QtGui import QFont, QColor, QPalette, QIcon

# ── 配置 ──
WHISPER_MODEL = "small"
WHISPER_LANG = "zh"
SAMPLE_RATE = 48000
WHISPER_RATE = 16000
SILENCE_THRESHOLD = 0.01
SILENCE_TRIGGER = 0.7      # 静音多久触发识别（秒）
SEGMENT_GAP = 5.0          # 超过此间隔换新段落
BLOCK_SIZE = 1024

# ── Whisper 幻觉过滤 ──
HALLUCINATION_PATTERNS = [
    "字幕by", "字幕由", "字幕:", "Subtitles by", "字幕By",
    "未经许可,不得翻唱", "未经许可，不得翻唱",
    "请勿用于商业用途", "仅供学习交流",
    "YouTube", "youtube", "www.", "http",
]

# ── GPU ──
GPU = None
try:
    import torch_directml
    if torch_directml.is_available():
        GPU = torch_directml.device()
except Exception:
    pass

# ═══════════════════════════════════════════════════════════
# 音频采集线程
# ═══════════════════════════════════════════════════════════
class AudioThread(QThread):
    audio_ready = pyqtSignal(np.ndarray, float)  # audio_data, duration
    status_msg = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.running = True
        self.buffer = []
        self.last_speech = 0
        self.in_speech = False
        self.stream = None

    def run(self):
        try:
            self.stream = sd.InputStream(
                callback=self._callback, channels=1,
                samplerate=SAMPLE_RATE, blocksize=BLOCK_SIZE,
                dtype=np.float32
            )
            with self.stream:
                self.status_msg.emit("listening")
                while self.running:
                    QThread.msleep(50)
        except Exception as e:
            self.status_msg.emit(f"麦克风错误: {e}")

    def _callback(self, indata, frames, time_info, status):
        if not self.running:
            return
        volume = float(np.max(np.abs(indata)))
        if volume > SILENCE_THRESHOLD:
            self.last_speech = time.time()
            if not self.in_speech:
                self.in_speech = True
                self.status_msg.emit("speaking")
            self.buffer.append(indata.copy())
        elif self.in_speech:
            self.buffer.append(indata.copy())
            if time.time() - self.last_speech >= SILENCE_TRIGGER and self.buffer:
                audio = np.concatenate(self.buffer).flatten()
                duration = len(audio) / SAMPLE_RATE
                self.buffer.clear()
                self.in_speech = False
                self.status_msg.emit("processing")
                self.audio_ready.emit(audio, duration)

    def stop(self):
        self.running = False


# ═══════════════════════════════════════════════════════════
# 幻觉过滤
# ═══════════════════════════════════════════════════════════
def clean_text(text):
    """去掉 Whisper 常见的幻觉输出"""
    for pat in HALLUCINATION_PATTERNS:
        idx = text.lower().find(pat.lower())
        if idx >= 0:
            text = text[:idx].strip()
    # 去掉纯噪音/无意义单字
    if len(text) <= 1 and not text.strip():
        return ""
    return text

# ═══════════════════════════════════════════════════════════
# Whisper 推理线程
# ═══════════════════════════════════════════════════════════
class TranscribeThread(QThread):
    result_ready = pyqtSignal(str, float)  # text, timestamp

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.task_queue = queue.Queue()
        self.running = True

    def add_task(self, audio):
        self.task_queue.put(audio)

    def run(self):
        while self.running:
            try:
                audio = self.task_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                # 重采样
                in_len = len(audio)
                out_len = int(in_len * WHISPER_RATE / SAMPLE_RATE)
                resampled = np.interp(
                    np.linspace(0, in_len, out_len),
                    np.linspace(0, in_len, in_len), audio
                ).astype(np.float32)
                # 归一化
                peak = max(abs(resampled.max()), abs(resampled.min()))
                if peak > 1.0:
                    resampled /= peak
                # 推理
                result = self.model.transcribe(resampled, language=WHISPER_LANG)
                text = clean_text(result["text"])
                if text:
                    self.result_ready.emit(text, time.time())
            except Exception:
                pass

    def stop(self):
        self.running = False


# ═══════════════════════════════════════════════════════════
# 转录卡片 — 单击复制 / 双击编辑
# ═══════════════════════════════════════════════════════════
class Card(QFrame):
    def __init__(self, text, index):
        super().__init__()
        self.text = text
        self._idx = index
        self._editing = False
        self.setObjectName("card")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedWidth(440)

        # 水平布局：色条 | 序号 | 文字 | 复制图标
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 2, 4, 2)
        row.setSpacing(0)

        # 左侧色条
        bar = QFrame()
        bar.setFixedWidth(3)
        bar.setStyleSheet("background: #89b4fa; border-radius: 1px; border: none;")
        row.addWidget(bar)

        row.addSpacing(8)

        # 序号
        idx = QLabel(f"{index}")
        idx.setFixedWidth(22)
        idx.setAlignment(Qt.AlignmentFlag.AlignCenter)
        idx.setStyleSheet("color: #6c7086; font-size: 10px; font-weight: bold;")
        row.addWidget(idx)

        row.addSpacing(6)

        # 文字内容
        self.text_widget = QLabel(text)
        self.text_widget.setWordWrap(True)
        self.text_widget.setStyleSheet(
            "color: #cdd6f4; font-size: 13px; padding: 2px 0;"
            "background: transparent; border: none;"
        )
        row.addWidget(self.text_widget, stretch=1)

        # 复制提示（hover 显示）
        self.copy_hint = QLabel("")
        self.copy_hint.setFixedWidth(36)
        self.copy_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.copy_hint.setStyleSheet("color: #585b70; font-size: 9px;")
        row.addWidget(self.copy_hint)

    def enterEvent(self, event):
        self.setStyleSheet(
            "Card#card { background: #1c1c2a; border: 1px solid #45475a; "
            "border-radius: 4px; }"
        )
        self.copy_hint.setText("复制")

    def leaveEvent(self, event):
        self.setStyleSheet(
            "Card#card { background: #151522; border: 1px solid #2a2a3c; "
            "border-radius: 4px; }"
        )
        self.copy_hint.setText("")

    def mousePressEvent(self, event):
        if self._editing:
            return
        pyperclip.copy(self.text)
        self.copy_hint.setText("✓")
        self.copy_hint.setStyleSheet("color: #a6e3a1; font-size: 9px;")
        QTimer.singleShot(1000, lambda: (
            self.copy_hint.setText(""),
            self.copy_hint.setStyleSheet("color: #585b70; font-size: 9px;")
        ))

    def mouseDoubleClickEvent(self, event):
        if self._editing:
            return
        self._editing = True
        self.copy_hint.setText("编辑")
        self.setCursor(Qt.CursorShape.IBeamCursor)

        # 替换 QLabel 为 QTextEdit
        edit = QTextEdit(self.text)
        edit.setStyleSheet(
            "color: #cdd6f4; font-size: 13px; background: #252540; "
            "border: 1px solid #89b4fa; border-radius: 3px; padding: 2px;"
        )
        edit.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        edit.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        layout = self.layout()
        # layout: bar(0) | space(1) | idx(2) | space(3) | text_widget(4) | hint(5)
        old = layout.itemAt(4).widget()
        layout.replaceWidget(old, edit)
        old.hide()
        self._edit_widget = edit
        self._old_widget = old

        # 自适应高度
        edit.document().documentLayout().documentSizeChanged.connect(
            lambda: edit.setFixedHeight(
                int(edit.document().size().height()) + 6
            )
        )
        edit.setFocus()
        edit.moveCursor(edit.textCursor().End)

        # 失焦保存
        edit.installEventFilter(self)

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.FocusOut and self._editing:
            self._save_edit()
        return super().eventFilter(obj, event)

    def _save_edit(self):
        if not self._editing:
            return
        new_text = self._edit_widget.toPlainText().strip()
        if new_text:
            self.text = new_text
            self._old_widget.setText(new_text)

        layout = self.layout()
        layout.replaceWidget(self._edit_widget, self._old_widget)
        self._edit_widget.deleteLater()
        self._old_widget.show()

        self._editing = False
        self._edit_widget = None
        self._old_widget = None
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.copy_hint.setText("")
        pyperclip.copy(self.text)


# ═══════════════════════════════════════════════════════════
# 主窗口
# ═══════════════════════════════════════════════════════════
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Whisper 实时转写")
        self.setMinimumSize(460, 500)
        self.resize(480, 600)
        self._setup_ui()
        self._setup_model()
        self._start_audio()

    def _setup_ui(self):
        self.setStyleSheet("QMainWindow { background: #0d0d15; }")

        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(8, 6, 8, 4)
        outer.setSpacing(0)

        # ── 顶栏：标题 + 状态 ──
        top = QHBoxLayout()
        top.setContentsMargins(4, 2, 4, 2)
        title = QLabel("Whisper")
        title.setStyleSheet(
            "color: #cdd6f4; font-size: 15px; font-weight: bold;"
        )
        top.addWidget(title)

        self.status_badge = QLabel("● 监听中")
        self.status_badge.setStyleSheet(
            "color: #a6e3a1; font-size: 11px; padding: 1px 8px; "
            "background: #1a1a2e; border-radius: 8px;"
        )
        top.addWidget(self.status_badge)
        top.addStretch()

        self.model_badge = QLabel("")
        self.model_badge.setStyleSheet(
            "color: #585b70; font-size: 10px; padding: 1px 6px;"
        )
        top.addWidget(self.model_badge)

        clear_btn = QPushButton("清空")
        clear_btn.setFixedHeight(22)
        clear_btn.setStyleSheet(
            "QPushButton { color: #585b70; background: #1a1a2e; "
            "border: 1px solid #2a2a3c; border-radius: 4px; "
            "font-size: 10px; padding: 0 10px; }"
            "QPushButton:hover { color: #cdd6f4; border-color: #6c7086; }"
        )
        clear_btn.clicked.connect(self._clear_cards)
        top.addWidget(clear_btn)
        outer.addLayout(top)

        # 分割线
        sep = QFrame()
        sep.setFixedHeight(1)
        sep.setStyleSheet("background: #1e1e2e; border: none;")
        outer.addWidget(sep)
        outer.addSpacing(4)

        # ── 转录列表 ──
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setStyleSheet(
            "QScrollArea { border: none; background: #0d0d15; }"
            "QScrollBar:vertical { background: #0d0d15; width: 5px; }"
            "QScrollBar::handle:vertical { background: #2a2a3c; "
            "border-radius: 2px; min-height: 20px; }"
            "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height:0; }"
        )
        self.card_container = QWidget()
        self.card_container.setStyleSheet("background: #0d0d15;")
        self.card_layout = QVBoxLayout(self.card_container)
        self.card_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.card_layout.setContentsMargins(0, 0, 0, 0)
        self.card_layout.setSpacing(3)
        self.card_layout.addStretch()
        self.scroll.setWidget(self.card_container)
        outer.addWidget(self.scroll, stretch=1)

        self.card_count = 0
        self.last_result_time = 0
        self.current_group_idx = 0

    def _setup_model(self):
        self.model_badge.setText("加载中...")
        QApplication.processEvents()

        self.model = whisper.load_model(WHISPER_MODEL)
        if GPU is not None:
            self.model.encoder.to(GPU)
            self.model.decoder.to(GPU)
            self.model_badge.setText(f"{WHISPER_MODEL} · GPU")
        else:
            self.model_badge.setText(f"{WHISPER_MODEL} · CPU")

        self.transcriber = TranscribeThread(self.model)
        self.transcriber.result_ready.connect(self._on_result)
        self.transcriber.start()

    def _start_audio(self):
        self.audio = AudioThread()
        self.audio.audio_ready.connect(self._on_audio)
        self.audio.status_msg.connect(self._on_status)
        self.audio.start()

    def _on_status(self, msg):
        styles = {
            "listening": ("● 监听中", "#a6e3a1"),
            "speaking": ("● 说话中", "#f9e2af"),
            "processing": ("● 识别中", "#89b4fa"),
        }
        if msg in styles:
            text, color = styles[msg]
            self.status_badge.setText(text)
            self.status_badge.setStyleSheet(
                f"color: {color}; font-size: 11px; padding: 1px 8px; "
                "background: #1a1a2e; border-radius: 8px;"
            )

    def _on_audio(self, audio_data, duration):
        self.transcriber.add_task(audio_data)

    def _on_result(self, text, timestamp):
        gap = timestamp - self.last_result_time
        if gap < SEGMENT_GAP and self.card_count > 0:
            # 追加到当前卡片
            item = self.card_layout.itemAt(self.card_count - 1)
            if item and item.widget():
                card = item.widget()
                card.text = card.text + " " + text
                card.text_widget.setText(card.text)
        else:
            # 新建卡片
            self.card_count += 1
            card = Card(text, self.card_count)
            self.card_layout.insertWidget(self.card_layout.count() - 1, card)

        self.last_result_time = timestamp
        self.status_badge.setText("● 监听中")
        self.status_badge.setStyleSheet(
            "color: #a6e3a1; font-size: 11px; padding: 1px 8px; "
            "background: #1a1a2e; border-radius: 8px;"
        )

    def _clear_cards(self):
        while self.card_layout.count() > 1:
            item = self.card_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.card_count = 0

    def closeEvent(self, event):
        self.audio.stop()
        self.transcriber.stop()
        QThread.msleep(200)
        event.accept()


# ═══════════════════════════════════════════════════════════
# 入口
# ═══════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
