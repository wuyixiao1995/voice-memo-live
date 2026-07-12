#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Whisper 实时语音转写 - PyQt6 GUI v2
faster-whisper 引擎 | 说完即显 | 单击复制 | 双击编辑
"""

import sys
import os
import time
import queue
import logging
import numpy as np
import sounddevice as sd
import pyperclip
from datetime import datetime
from faster_whisper import WhisperModel
from opencc import OpenCC
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QVBoxLayout, QHBoxLayout,
    QScrollArea, QWidget, QLabel, QPushButton, QFrame, QTextEdit,
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QTimer, QEvent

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
WHISPER_MODEL = "small"      # small=中文更准 / base=更快但精度差
WHISPER_LANG = "zh"
SAMPLE_RATE = 48000
WHISPER_RATE = 16000
SILENCE_THRESHOLD = 0.01
SILENCE_TRIGGER = 0.3       # 停 0.3s 即触发
SEGMENT_GAP = 5.0
BLOCK_SIZE = 1024

# ── 简繁转换 ──
cc = OpenCC("t2s")  # 繁体→简体

# Whisper 幻觉过滤
HALLUCINATION = [
    "字幕by", "字幕由", "字幕:", "Subtitles by",
    "未经许可,不得翻唱", "未经许可，不得翻唱",
    "请勿用于商业用途", "YouTube", "youtube", "www.", "http",
]

def clean_text(text):
    # 繁体→简体
    text = cc.convert(text)
    # 幻觉过滤
    for pat in HALLUCINATION:
        idx = text.lower().find(pat.lower())
        if idx >= 0:
            text = text[:idx].strip()
    return text.strip()


# ═══════════════════════════════════════════════════
# 音频采集
# ═══════════════════════════════════════════════════
class AudioThread(QThread):
    audio_ready = pyqtSignal(np.ndarray, float, float)  # audio, duration, capture_time
    status_msg = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.running = True
        self.buffer = []
        self.last_speech = 0
        self.in_speech = False

    def run(self):
        try:
            stream = sd.InputStream(
                callback=self._cb, channels=1,
                samplerate=SAMPLE_RATE, blocksize=BLOCK_SIZE,
                dtype=np.float32
            )
            with stream:
                self.status_msg.emit("listening")
                while self.running:
                    QThread.msleep(50)
        except Exception as e:
            log.error(f"Audio init failed: {e}")
            self.status_msg.emit(f"error:{e}")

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
                # 跳过太短的噪音片段（<0.5秒大概率是误触发）
                if dur >= 0.5:
                    self.status_msg.emit("processing")
                    self.audio_ready.emit(audio, dur, time.time())
                else:
                    self.status_msg.emit("listening")

    def stop(self):
        self.running = False


# ═══════════════════════════════════════════════════
# 推理引擎：faster-whisper base int8 (~0.5s)
# ═══════════════════════════════════════════════════
class TranscribeThread(QThread):
    result_ready = pyqtSignal(str, float, float)  # text, timestamp, latency

    def __init__(self):
        super().__init__()
        self.task_queue = queue.Queue()
        self.running = True
        self.model = None

    def load_model(self):
        self.model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")

    def add_task(self, audio, capture_time):
        # 队列堆积时丢弃旧任务，防止延迟滚雪球
        if self.task_queue.qsize() > 3:
            try:
                self.task_queue.get_nowait()  # 丢最旧的
            except queue.Empty:
                pass
        self.task_queue.put((audio, capture_time))

    def run(self):
        while self.running:
            try:
                audio, cap_time = self.task_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                # 重采样 48k→16k
                n = len(audio)
                m = int(n * WHISPER_RATE / SAMPLE_RATE)
                x = np.interp(
                    np.linspace(0, n, m),
                    np.linspace(0, n, n), audio
                ).astype(np.float32)
                peak = max(abs(x.max()), abs(x.min()))
                if peak > 1.0:
                    x /= peak

                segments, _ = self.model.transcribe(
                    x, language=WHISPER_LANG,
                    vad_filter=True,
                    vad_parameters=dict(
                        threshold=0.5,
                        min_speech_duration_ms=250,
                        min_silence_duration_ms=100,
                    ),
                )
                text = " ".join(s.text.strip() for s in segments)
                text = clean_text(text)
                if text:
                    latency = time.time() - cap_time
                    log.info(f"识别: {text} (延迟{latency:.1f}s)")
                    self.result_ready.emit(text, time.time(), latency)
            except Exception as e:
                log.error(f"转录失败: {e}")

    def stop(self):
        self.running = False


# ═══════════════════════════════════════════════════
# 卡片：单击复制 / 双击编辑
# ═══════════════════════════════════════════════════
class Card(QFrame):
    def __init__(self, text, index, latency=0):
        super().__init__()
        self.text = text
        self.latency = latency
        self._editing = False
        self.setObjectName("card")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedWidth(440)

        row = QHBoxLayout(self)
        row.setContentsMargins(0, 1, 4, 1)
        row.setSpacing(0)

        bar = QFrame()
        bar.setFixedWidth(3)
        bar.setStyleSheet("background: #89b4fa; border-radius: 1px; border: none;")
        row.addWidget(bar)
        row.addSpacing(8)

        idx = QLabel(f"{index}")
        idx.setFixedWidth(22)
        idx.setAlignment(Qt.AlignmentFlag.AlignCenter)
        idx.setStyleSheet("color: #6c7086; font-size: 10px; font-weight: bold;")
        row.addWidget(idx)
        row.addSpacing(6)

        # 文字 + 延迟
        self._text_col = QVBoxLayout()
        self._text_col.setContentsMargins(0, 0, 0, 0)
        self._text_col.setSpacing(1)

        self.text_widget = QLabel(text)
        self.text_widget.setWordWrap(True)
        self.text_widget.setStyleSheet(
            "color: #cdd6f4; font-size: 13px; padding: 1px 0;"
            "background: transparent; border: none;"
        )
        self._text_col.addWidget(self.text_widget)

        self.latency_lbl = QLabel(f"{latency:.1f}s" if latency > 0 else "")
        self.latency_lbl.setStyleSheet("color: #585b70; font-size: 9px;")
        self._text_col.addWidget(self.latency_lbl)

        row.addLayout(self._text_col, stretch=1)

        self.hint = QLabel("")
        self.hint.setFixedWidth(28)
        self.hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.hint.setStyleSheet("color: #585b70; font-size: 9px;")
        row.addWidget(self.hint)

    def enterEvent(self, e):
        self.setStyleSheet(
            "Card#card { background: #1c1c2a; border: 1px solid #45475a; border-radius: 4px; }")
        self.hint.setText("复制")

    def leaveEvent(self, e):
        self.setStyleSheet(
            "Card#card { background: #151522; border: 1px solid #2a2a3c; border-radius: 4px; }")
        self.hint.setText("")

    def mousePressEvent(self, e):
        if self._editing:
            return
        pyperclip.copy(self.text)
        self.hint.setText("✓")
        self.hint.setStyleSheet("color: #a6e3a1; font-size: 9px;")
        QTimer.singleShot(800, lambda: (
            self.hint.setText(""), self.hint.setStyleSheet("color: #585b70; font-size: 9px;")))

    def mouseDoubleClickEvent(self, e):
        if self._editing:
            return
        self._editing = True
        self.hint.setText("编辑")
        self.setCursor(Qt.CursorShape.IBeamCursor)

        edit = QTextEdit(self.text)
        edit.setStyleSheet(
            "color: #cdd6f4; font-size: 13px; background: #252540;"
            "border: 1px solid #89b4fa; border-radius: 3px; padding: 2px;")
        edit.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        edit.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        # 替换 text_widget 为 edit
        self._text_col.replaceWidget(self.text_widget, edit)
        self.text_widget.hide()
        self._edit = edit

        edit.document().documentLayout().documentSizeChanged.connect(
            lambda: edit.setFixedHeight(int(edit.document().size().height()) + 6))
        edit.setFocus()
        cur = edit.textCursor()
        cur.movePosition(cur.MoveOperation.End)
        edit.setTextCursor(cur)
        edit.installEventFilter(self)

    def eventFilter(self, obj, e):
        if e.type() == QEvent.Type.FocusOut and self._editing:
            self._save()
        return super().eventFilter(obj, e)

    def _save(self):
        if not self._editing:
            return
        txt = self._edit.toPlainText().strip()
        if txt:
            self.text = txt
            self.text_widget.setText(txt)
        self._text_col.replaceWidget(self._edit, self.text_widget)
        self._edit.deleteLater()
        self.text_widget.show()
        self._editing = False
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.hint.setText("")
        pyperclip.copy(self.text)


# ═══════════════════════════════════════════════════
# 主窗口
# ═══════════════════════════════════════════════════
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("实时转写")
        self.setMinimumSize(460, 500)
        self.resize(480, 600)
        self.card_count = 0
        self.last_ts = 0
        self._setup_ui()
        self._setup_model()
        self._start_audio()

    def _setup_ui(self):
        self.setStyleSheet("QMainWindow { background: #0d0d15; }")
        c = QWidget()
        self.setCentralWidget(c)
        out = QVBoxLayout(c)
        out.setContentsMargins(8, 6, 8, 4)
        out.setSpacing(0)

        # 顶栏
        top = QHBoxLayout(); top.setContentsMargins(4, 2, 4, 2)
        t = QLabel("实时转写")
        t.setStyleSheet("color: #cdd6f4; font-size: 15px; font-weight: bold;")
        top.addWidget(t)

        self.badge = QLabel("● 监听中")
        self.badge.setStyleSheet(
            "color: #a6e3a1; font-size: 11px; padding: 1px 8px;"
            "background: #1a1a2e; border-radius: 8px;")
        top.addWidget(self.badge)
        top.addStretch()

        self.model_lbl = QLabel(f"{WHISPER_MODEL} · int8")
        self.model_lbl.setStyleSheet("color: #585b70; font-size: 10px; padding: 1px 6px;")
        top.addWidget(self.model_lbl)

        clr = QPushButton("清空")
        clr.setFixedHeight(22)
        clr.setStyleSheet(
            "QPushButton { color: #585b70; background: #1a1a2e;"
            "border: 1px solid #2a2a3c; border-radius: 4px; font-size: 10px; padding: 0 10px; }"
            "QPushButton:hover { color: #cdd6f4; border-color: #6c7086; }")
        clr.clicked.connect(self._clear)
        top.addWidget(clr)
        out.addLayout(top)

        s = QFrame(); s.setFixedHeight(1)
        s.setStyleSheet("background: #1e1e2e; border: none;")
        out.addWidget(s); out.addSpacing(4)

        # 列表
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setStyleSheet(
            "QScrollArea { border: none; background: #0d0d15; }"
            "QScrollBar:vertical { background: #0d0d15; width: 5px; }"
            "QScrollBar::handle:vertical { background: #2a2a3c; border-radius: 2px; min-height: 20px; }"
            "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height:0; }")
        self.cards_w = QWidget()
        self.cards_w.setStyleSheet("background: #0d0d15;")
        self.cards = QVBoxLayout(self.cards_w)
        self.cards.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.cards.setContentsMargins(0, 0, 0, 0)
        self.cards.setSpacing(2)
        self.cards.addStretch()
        self.scroll.setWidget(self.cards_w)
        out.addWidget(self.scroll, stretch=1)

    def _setup_model(self):
        self.model_lbl.setText("加载中...")
        QApplication.processEvents()
        log.info(f"加载模型: {WHISPER_MODEL} int8 (中文优化)")
        self.transcriber = TranscribeThread()
        self.transcriber.load_model()
        self.transcriber.result_ready.connect(self._on_result)
        self.transcriber.start()
        self.model_lbl.setText(f"{WHISPER_MODEL} · int8")

        # 预热
        log.info("预热模型...")
        dummy = np.zeros(16000, dtype=np.float32)
        list(self.transcriber.model.transcribe(dummy, language="zh")[0])
        log.info("模型就绪")

    def _start_audio(self):
        log.info("启动音频采集")
        self.audio = AudioThread()
        self.audio.audio_ready.connect(lambda a, d, ct: self.transcriber.add_task(a, ct))
        self.audio.status_msg.connect(self._on_status)
        self.audio.start()

    def _on_status(self, msg):
        m = {
            "listening": ("● 监听中", "#a6e3a1"),
            "speaking": ("● 说话中", "#f9e2af"),
            "processing": ("● 识别中", "#89b4fa"),
        }
        if msg in m:
            txt, clr = m[msg]
            self.badge.setText(txt)
            self.badge.setStyleSheet(
                f"color: {clr}; font-size: 11px; padding: 1px 8px;"
                "background: #1a1a2e; border-radius: 8px;")

    def _on_result(self, text, ts, latency):
        gap = ts - self.last_ts
        if gap < SEGMENT_GAP and self.card_count > 0:
            item = self.cards.itemAt(self.card_count - 1)
            if item and item.widget():
                card = item.widget()
                card.text = card.text + " " + text
                card.text_widget.setText(card.text)
                card.latency_lbl.setText(f"{latency:.1f}s")
        else:
            self.card_count += 1
            card = Card(text, self.card_count, latency)
            self.cards.insertWidget(self.cards.count() - 1, card)

        self.last_ts = ts
        self.badge.setText("● 监听中")
        self.badge.setStyleSheet(
            "color: #a6e3a1; font-size: 11px; padding: 1px 8px;"
            "background: #1a1a2e; border-radius: 8px;")

    def _clear(self):
        # 只删卡片 widget，stretch 不动，对齐重置
        for i in range(self.cards.count() - 1, -1, -1):
            item = self.cards.itemAt(i)
            if item and item.widget():
                item.widget().deleteLater()
        self.card_count = 0
        self.last_ts = 0
        self.cards.setAlignment(Qt.AlignmentFlag.AlignTop)
        log.info("清空卡片")

    def closeEvent(self, e):
        self.audio.stop()
        self.transcriber.stop()
        QThread.msleep(200)
        e.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    w = MainWindow()
    w.show()
    sys.exit(app.exec())
