#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Whisper 实时语音转文字 - Windows 优化版
回车开始录音，1.5秒静音自动转写，结果复制到剪贴板
"""

import sys
import os
import time
from datetime import datetime

# ── 最早日志（在 import 之前写入，确保任何崩溃都能追溯）──
LOG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mic-record.log')
def early_log(msg):
    try:
        with open(LOG_FILE, 'a', encoding='utf-8') as f:
            f.write(f"{datetime.now()} [EARLY] {msg}\n")
    except:
        pass

early_log(f"Script start, Python {sys.version}")

# ── 依赖导入 ──
try:
    import sounddevice as sd
    early_log(f"sounddevice {sd.__version__} imported")
except Exception as e:
    early_log(f"sounddevice import FAILED: {e}")
    print(f"ERROR: sounddevice import failed: {e}")
    print("Install: pip install sounddevice")
    input("Press Enter to exit...")
    sys.exit(1)

try:
    import numpy as np
    early_log(f"numpy {np.__version__} imported")
except Exception as e:
    early_log(f"numpy import FAILED: {e}")
    print(f"ERROR: numpy import failed: {e}")
    input("Press Enter to exit...")
    sys.exit(1)

try:
    import whisper
    early_log("whisper imported")
except Exception as e:
    early_log(f"whisper import FAILED: {e}")
    print(f"ERROR: whisper import failed: {e}")
    print("Install: pip install whisper-ai")
    input("Press Enter to exit...")
    sys.exit(1)

import queue
import threading
import signal
import atexit
import pyperclip

# ── GPU 加速（DirectML：AMD / Intel / NVIDIA 通用）──
GPU_DEVICE = None
try:
    import torch_directml
    if torch_directml.is_available():
        GPU_DEVICE = torch_directml.device()
        early_log(f"DirectML GPU: {torch_directml.device_name(0)}")
    else:
        early_log("DirectML not available, using CPU")
except Exception as e:
    early_log(f"DirectML init failed: {e}, using CPU")

early_log(f"All imports OK, GPU={GPU_DEVICE}")

# ── 配置 ──
WHISPER_MODEL = "small"       # tiny / base / small / medium / large-v3
WHISPER_LANG = "zh"           # 识别语言
INPUT_SAMPLE_RATE = 48000
WHISPER_SAMPLE_RATE = 16000
SILENCE_THRESHOLD = 0.01
SILENCE_DURATION = 1.5
BUFFER_SIZE = 1024

# ── 全局状态 ──
audio_queue = queue.Queue()
stop_flag = threading.Event()
recording_flag = threading.Event()
stream = None
transcript_history = []

def cleanup():
    global stream
    try:
        if stream is not None:
            stream.close()
    except:
        pass
    try:
        sd.stop()
    except:
        pass

atexit.register(cleanup)

# ── 剪贴板 ──
def copy_to_clipboard(text):
    try:
        pyperclip.copy(text)
        print(">> Copied to clipboard")
    except Exception as e:
        early_log(f"Clipboard error: {e}")
        print(f">> Clipboard failed: {e}")

# ── 显示 ──
def show_transcript(text, index):
    print()
    print("+" + "-" * 58 + "+")
    print(f"|  Result #{index}".ljust(60) + "|")
    print("+" + "-" * 58 + "+")
    line_width = 56
    for i in range(0, len(text), line_width):
        chunk = text[i:i+line_width]
        print(f"|  {chunk}".ljust(60) + "|")
    print("+" + "-" * 58 + "+")
    print()

def show_history():
    if not transcript_history:
        print("(no transcriptions yet)")
        return
    print()
    print("=" * 60)
    print("  Transcript History")
    print("=" * 60)
    for i, t in enumerate(transcript_history, 1):
        print(f"  [{i}] {t}")
    print("=" * 60)

# ── 音频回调 ──
def audio_callback(indata, frames, time_info, status):
    if status:
        print(f"[Audio status] {status}")
    if recording_flag.is_set():
        max_val = np.max(np.abs(indata))
        if max_val > SILENCE_THRESHOLD:
            print(f"Audio level: {max_val:.3f}", end="\r")
        audio_queue.put(indata.copy())

# ── 转录线程 ──
def transcribe_audio():
    audio_buffer = []
    last_speech_time = time.time()

    while not stop_flag.is_set():
        try:
            audio_data = audio_queue.get(timeout=0.1)
            audio_buffer.append(audio_data)
            max_val = np.max(np.abs(audio_data))
            if max_val > SILENCE_THRESHOLD:
                last_speech_time = time.time()

            if time.time() - last_speech_time >= SILENCE_DURATION and len(audio_buffer) > 0:
                concatenated_audio = np.concatenate(audio_buffer, axis=0)
                audio_data_flat = concatenated_audio.flatten()
                max_volume = max(abs(audio_data_flat.max()), abs(audio_data_flat.min()))
                duration = len(audio_data_flat) / INPUT_SAMPLE_RATE
                print(f"\nProcessing... ({duration:.1f}s, volume: {max_volume:.3f})")
                early_log(f"Processing audio: {duration:.1f}s, volume={max_volume:.3f}")

                try:
                    # Resample 48kHz -> 16kHz
                    audio_length = len(audio_data_flat)
                    resampled_length = int(audio_length * WHISPER_SAMPLE_RATE / INPUT_SAMPLE_RATE)
                    resampled_audio = np.interp(
                        np.linspace(0, audio_length, resampled_length),
                        np.linspace(0, audio_length, audio_length),
                        audio_data_flat
                    )
                    resampled_audio = resampled_audio.astype(np.float32)
                    if resampled_audio.max() > 1.0 or resampled_audio.min() < -1.0:
                        resampled_audio = resampled_audio / max(
                            abs(resampled_audio.max()), abs(resampled_audio.min())
                        )

                    result = model.transcribe(resampled_audio, language=WHISPER_LANG)
                    text = result['text'].strip()
                    early_log(f"Transcription result: {text}")

                    if text:
                        transcript_history.append(text)
                        show_transcript(text, len(transcript_history))
                        copy_to_clipboard(text)
                    else:
                        print("\n(no speech detected)")

                except Exception as e:
                    early_log(f"Transcription error: {e}")
                    print(f"\nTranscription error: {e}")

                audio_buffer = []
                last_speech_time = time.time()

        except queue.Empty:
            continue
        except Exception as e:
            early_log(f"Transcription thread error: {e}")
            print(f"Thread error: {e}")
            break

# ── 音频输入线程 ──
def audio_input_thread(device_idx):
    global stream
    try:
        stream = sd.InputStream(
            callback=audio_callback,
            channels=1,
            samplerate=INPUT_SAMPLE_RATE,
            blocksize=BUFFER_SIZE,
            device=device_idx,
            dtype=np.float32,
        )
        with stream:
            print(f"Mic ready (device {device_idx}, {INPUT_SAMPLE_RATE}Hz)")
            while not stop_flag.is_set():
                time.sleep(0.1)
    except Exception as e:
        early_log(f"Audio input error: {e}")
        print(f"\nAudio input error: {e}")
        print("Check: Is the microphone plugged in and accessible?")
        stop_flag.set()

# ── 信号处理 ──
def signal_handler(sig, frame):
    print("\n\nStopping...")
    show_history()
    stop_flag.set()
    cleanup()
    sys.exit(0)

# ── 录音开关 ──
def toggle_recording():
    if recording_flag.is_set():
        recording_flag.clear()
        print("\n===== Recording PAUSED =====")
        show_history()
    else:
        recording_flag.set()
        print("\n===== Recording STARTED (speak now...) =====")

# ── 主入口 ──
if __name__ == "__main__":
    early_log("Entering main")

    try:
        # 加载模型
        print("Loading Whisper model...")
        early_log(f"Loading model: {WHISPER_MODEL}")
        model = whisper.load_model(WHISPER_MODEL)
        if GPU_DEVICE is not None:
            model.encoder.to(GPU_DEVICE)
            model.decoder.to(GPU_DEVICE)
            early_log(f"Model moved to GPU: {GPU_DEVICE}")
        print(f"Model '{WHISPER_MODEL}' loaded. (GPU: {GPU_DEVICE is not None})")
        early_log("Model loaded OK")

        # 列出设备
        print("\nAudio devices:")
        devices = sd.query_devices()
        print(devices)

        # 选择默认输入设备
        default_input = sd.default.device[0]
        if default_input is None:
            print("WARNING: No default input device set, using device 0")
            default_input = 0

        device_info = sd.query_devices(default_input)
        early_log(f"Default input device [{default_input}]: {device_info['name']}, inputs={device_info['max_input_channels']}")

        if device_info['max_input_channels'] == 0:
            # 默认设备没有输入通道，找一个有输入通道的
            print(f"\nWARNING: Default device [{default_input}] has no input channels!")
            print("Searching for a device with microphone input...")
            found = False
            for i, d in enumerate(devices):
                if d['max_input_channels'] > 0:
                    default_input = i
                    device_info = d
                    found = True
                    early_log(f"Fallback to device [{i}]: {d['name']}")
                    break
            if not found:
                print("ERROR: No microphone found!")
                input("Press Enter to exit...")
                sys.exit(1)

        print(f"\nUsing input device [{default_input}]: {device_info['name']}")

        signal.signal(signal.SIGINT, signal_handler)

        print("\n" + "=" * 60)
        print("  COMMANDS:")
        print("    Enter  = start/stop recording")
        print("    exit   = quit")
        print("    hist   = show transcript history")
        print("    model  = show current model info")
        print("=" * 60)
        print()

        # 启动线程
        trans_thread = threading.Thread(target=transcribe_audio, daemon=True)
        trans_thread.start()

        input_thread = threading.Thread(
            target=audio_input_thread, args=(default_input,), daemon=True
        )
        input_thread.start()

        # 主循环
        while not stop_flag.is_set():
            try:
                user_input = input()
            except EOFError:
                early_log("EOF on input, exiting")
                break

            if user_input == "":
                toggle_recording()
            elif user_input.lower() == "exit":
                break
            elif user_input.lower() == "hist":
                show_history()
            elif user_input.lower() == "model":
                print(f"Model: {WHISPER_MODEL}, Language: {WHISPER_LANG}")
                print(f"Silence threshold: {SILENCE_THRESHOLD}, Duration: {SILENCE_DURATION}s")
            else:
                print(f"Unknown: '{user_input}' (Enter=record, exit=quit, hist=history)")

    except Exception as e:
        early_log(f"FATAL: {e}")
        import traceback
        early_log(traceback.format_exc())
        print(f"\nFATAL ERROR: {e}")
        print("Check mic-record.log for details.")
    finally:
        early_log("Shutting down")
        stop_flag.set()
        cleanup()
        try:
            trans_thread.join(timeout=1)
            input_thread.join(timeout=1)
        except:
            pass
        print("Stopped.")
        early_log("=== End ===")
