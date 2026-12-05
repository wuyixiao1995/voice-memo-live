#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
qwen3_core — Qwen3-ASR-0.6B 本地常驻封装，接口与 funasr_core.FunASRCore 一致。

crispasr.exe 以 --server 模式常驻，模型只加载一次；每段音频写成临时 wav 后
走本机 HTTP 转写。失败时不会自动回退 SenseVoice——回退由 mic_gui.py 的
引擎选择逻辑负责（不设 VOICE_MEMO_ENGINE 就还是原版）。

对外接口：
    core = Qwen3Core(project_dir)
    backend = core.load()
    text = core.transcribe(pcm16k)   # numpy float32, 16k, [-1,1]
    core.free()
"""

import os
import wave
import uuid
import time
import socket
import logging
import tempfile
import subprocess
import threading
import urllib.request

import numpy as np

log = logging.getLogger("qwen3_core")

PORT = int(os.environ.get("VOICE_MEMO_QWEN3_PORT", "8121"))
HOST = "127.0.0.1"
ENGINE_DIR = os.environ.get(
    "VOICE_MEMO_QWEN3_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "qwen3-asr"),
)
MODEL_HINT = "qwen3-asr-0.6b-q4_k-imatrix.gguf"
THREADS = os.environ.get("VOICE_MEMO_QWEN3_THREADS", "4")
REQUEST_TIMEOUT = int(os.environ.get("VOICE_MEMO_QWEN3_TIMEOUT", "120"))


class Qwen3Core:
    def __init__(self, project_dir):
        self.project_dir = project_dir
        self.engine_dir = ENGINE_DIR
        self.proc = None
        self.backend = "qwen3-server"
        self.model_path = ""
        self.exe_path = ""
        self._lock = threading.Lock()
        self._log_handle = None

    # ---------- 资产定位 ----------
    def _find_exe(self):
        for rel in ("crispasr.exe", "bin/crispasr.exe",
                    "build/bin/crispasr.exe", "build/bin/Release/crispasr.exe"):
            p = os.path.join(self.engine_dir, rel)
            if os.path.isfile(p):
                return p
        return ""

    def _find_model(self):
        direct = os.path.join(self.engine_dir, MODEL_HINT)
        if os.path.isfile(direct):
            return direct
        if os.path.isdir(self.engine_dir):
            for name in sorted(os.listdir(self.engine_dir)):
                if name.lower().endswith(".gguf") and "qwen3" in name.lower():
                    return os.path.join(self.engine_dir, name)
        return ""

    # ---------- 服务生命周期 ----------
    @staticmethod
    def _port_open(port, timeout=0.4):
        try:
            with socket.create_connection((HOST, port), timeout=timeout):
                return True
        except OSError:
            return False

    def load(self):
        self.exe_path = self._find_exe()
        self.model_path = self._find_model()
        if not self.exe_path:
            raise RuntimeError("找不到 crispasr.exe，目录：%s" % self.engine_dir)
        if not self.model_path:
            raise RuntimeError("找不到 Qwen3-ASR gguf 模型，目录：%s" % self.engine_dir)

        if self._port_open(PORT):
            log.info("qwen3_core: 复用已运行的本地服务 127.0.0.1:%d", PORT)
            self.backend = "qwen3-server(existing)"
            return self.backend

        cmd = [
            self.exe_path, "--server",
            # 关键：crispasr 是 C/C++ 程序，收到含中文的绝对路径会按 ANSI
            # 解析而误判模型不存在。用相对文件名 + cwd=engine_dir 规避。
            "-m", os.path.basename(self.model_path),
            "--backend", "qwen3",
            "--host", HOST,
            "--port", str(PORT),
            "-l", "zh",
            "-t", THREADS,
        ]
        log_path = os.path.join(tempfile.gettempdir(), "vml_qwen3_server.log")
        self._log_handle = open(log_path, "ab", buffering=0)
        flags = 0
        if os.name == "nt":
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.proc = subprocess.Popen(
            cmd, cwd=self.engine_dir, stdout=self._log_handle,
            stderr=subprocess.STDOUT, creationflags=flags,
        )
        log.info("qwen3_core: 启动本地引擎 pid=%d，日志 %s", self.proc.pid, log_path)

        deadline = time.time() + 180
        while time.time() < deadline:
            if self._port_open(PORT):
                log.info("qwen3_core: 服务就绪 127.0.0.1:%d", PORT)
                return self.backend
            if self.proc.poll() is not None:
                raise RuntimeError(
                    "crispasr 服务退出 rc=%s，看日志 %s" % (self.proc.returncode, log_path)
                )
            time.sleep(0.5)
        raise RuntimeError("等待 crispasr 服务超时（180s），看日志 %s" % log_path)

    # ---------- 转写 ----------
    def transcribe(self, pcm16k):
        arr = np.ascontiguousarray(pcm16k, dtype=np.float32)
        if arr.size == 0:
            return ""
        tmp_fd, tmp_path = tempfile.mkstemp(
            suffix=".wav", prefix="q3_", dir=self.engine_dir)
        os.close(tmp_fd)
        try:
            self._write_wav(arr, 16000, tmp_path)
            with open(tmp_path, "rb") as f:
                wav_bytes = f.read()
            text = self._post(wav_bytes)
            # crispasr 偶尔把 SRT 时间戳带出来，这里只留正文
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            if lines and lines[0].replace(":", "").replace(",", "").isdigit():
                lines = lines[1:]
            return "".join(lines).strip()
        except Exception as e:
            log.error("qwen3 转写失败: %s", e)
            return ""
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    def _post(self, wav_bytes):
        boundary = "----VoiceMemo" + uuid.uuid4().hex
        parts = []
        parts.append(
            ("--%s\r\n"
             "Content-Disposition: form-data; name=\"file\"; filename=\"seg.wav\"\r\n"
             "Content-Type: audio/wav\r\n\r\n" % boundary).encode("ascii")
        )
        parts.append(wav_bytes)
        parts.append(
            ("\r\n--%s\r\n"
             "Content-Disposition: form-data; name=\"language\"\r\n\r\nzh\r\n" % boundary).encode("ascii")
        )
        parts.append(
            ("--%s\r\n"
             "Content-Disposition: form-data; name=\"response_format\"\r\n\r\ntext\r\n" % boundary).encode("ascii")
        )
        parts.append(("--%s--\r\n" % boundary).encode("ascii"))
        body = b"".join(parts)
        req = urllib.request.Request(
            "http://%s:%d/v1/audio/transcriptions" % (HOST, PORT),
            data=body,
            headers={"Content-Type": "multipart/form-data; boundary=%s" % boundary},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as r:
            return r.read().decode("utf-8", "replace").strip()

    @staticmethod
    def _write_wav(audio_float32, sample_rate, path):
        audio = audio_float32.copy()
        peak = max(abs(float(audio.max())), abs(float(audio.min())))
        if peak > 0:
            audio /= peak
        pcm = (audio * 32767).clip(-32768, 32767).astype(np.int16)
        with wave.open(path, "w") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sample_rate)
            w.writeframes(pcm.tobytes())

    def free(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=5)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
        self.proc = None
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            except Exception:
                pass
            self._log_handle = None
