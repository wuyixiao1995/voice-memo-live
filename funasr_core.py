#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
funasr_core — SenseVoice 推理封装（模型常驻）。

优先加载 funasr_core.dll（C++ 常驻核心：模型只加载一次，每条音频直接推理，
不再每句重启进程/重载 254MB 模型）。DLL 不可用时自动回退到原来的
subprocess 调用 llama-funasr-sensevoice.exe，行为不变。

对外接口：
    core = FunASRCore(project_dir)
    core.load()                 # 加载 DLL 或标记回退
    text = core.transcribe(pcm16k)   # pcm16k: numpy float32, 16k, [-1,1]
    core.free()
"""

import os
import sys
import ctypes
import logging
import tempfile
import wave
import numpy as np

log = logging.getLogger("funasr_core")

FUNASR_MODEL_NAME = "sensevoice-small-q8.gguf"
FUNASR_VAD_NAME = "fsmn-vad.gguf"


class FunASRCore:
    def __init__(self, project_dir):
        self.project_dir = project_dir
        self.funasr_dir = os.path.join(project_dir, "funasr")
        self.model_path = os.path.join(self.funasr_dir, FUNASR_MODEL_NAME)
        self.vad_path = os.path.join(self.funasr_dir, FUNASR_VAD_NAME)
        self.funasr_bin = os.path.join(self.funasr_dir, "llama-funasr-sensevoice.exe")
        self.dll = None
        self.backend = "subprocess"   # 运行期被 load() 改写
        self._lock = __import__("threading").Lock()

    # ---- DLL 候选路径（开发期 + 打包后都覆盖） ----
    def _candidate_dlls(self):
        here = os.path.dirname(os.path.abspath(__file__))
        funasr = self.funasr_dir
        cands = [
            os.path.join(here, "funasr_core.dll"),
            os.path.join(funasr, "funasr_core.dll"),
            os.path.join(funasr, "build", "bin", "funasr_core.dll"),
            os.path.join(funasr, "build", "bin", "Release", "funasr_core.dll"),
            os.path.join(funasr, "build", "funasr-core", "funasr_core.dll"),
            r"C:\Users\fox\AppData\Local\Temp\funasr_src\SenseVoice-main\runtime\llama.cpp\build\bin\funasr_core.dll",
        ]
        # 也接受 .so（非 Windows 环境）
        cands += [c[:-4] + ".so" if c.endswith(".dll") else c for c in cands]
        seen = set()
        for c in cands:
            if c and c not in seen:
                seen.add(c)
                yield c

    def load(self):
        """尝试加载 DLL 并初始化；失败则回退 subprocess。"""
        for p in self._candidate_dlls():
            if not os.path.isfile(p):
                continue
            try:
                dll = ctypes.CDLL(p)
                dll.funasr_init.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
                dll.funasr_init.restype = ctypes.c_int
                dll.funasr_transcribe.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int]
                dll.funasr_transcribe.restype = ctypes.c_char_p
                dll.funasr_free.argtypes = []
                dll.funasr_free.restype = None
                rc = dll.funasr_init(
                    self.model_path.encode("utf-8"),
                    self.vad_path.encode("utf-8"),
                )
                if rc != 0:
                    log.warning(f"funasr_core: funasr_init 失败 rc={rc} ({p})")
                    continue
                self.dll = dll
                self.backend = "dll"
                log.info(f"funasr_core: DLL 常驻核心已加载 ({p})")
                return "dll"
            except Exception as e:
                log.warning(f"funasr_core: 加载 DLL 失败 {p}: {e}")
        self.backend = "subprocess"
        log.info("funasr_core: 回退到 subprocess 模式 (llama-funasr-sensevoice.exe)")
        return "subprocess"

    def transcribe(self, pcm16k):
        """pcm16k: numpy float32, 16k, [-1,1]。返回识别文本(str)。"""
        arr = np.ascontiguousarray(pcm16k, dtype=np.float32)
        if self.backend == "dll" and self.dll is not None:
            with self._lock:
                ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                res = self.dll.funasr_transcribe(ptr, ctypes.c_int(arr.size))
                if res is None:
                    return ""
                return res.decode("utf-8", "replace").strip()
        # ---- 回退：与原 TranscribeThread 行为一致 ----
        return self._transcribe_subprocess(arr)

    def _transcribe_subprocess(self, arr16k):
        try:
            n = arr16k.size
            m = n  # 已经是 16k
            tmp_fd, tmp_path = tempfile.mkstemp(suffix=".wav", prefix="sv_", dir=self.funasr_dir)
            os.close(tmp_fd)
            self._write_wav(arr16k, 16000, tmp_path)
            proc = __import__("subprocess").run(
                [self.funasr_bin, "-m", FUNASR_MODEL_NAME, "--vad", FUNASR_VAD_NAME, "-a", os.path.basename(tmp_path)],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=30, cwd=self.funasr_dir,
            )
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            if proc.returncode != 0:
                log.error(f"SenseVoice 错误: {proc.stderr.strip()}")
                return ""
            text = (proc.stdout or "").strip()
            if "\n" in text:
                text = text.split("\n")[-1].strip()
            return text
        except Exception as e:
            log.error(f"转录失败: {e}")
            return ""

    @staticmethod
    def _write_wav(audio_float32, sample_rate, path):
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

    def free(self):
        if self.dll is not None:
            try:
                self.dll.funasr_free()
            except Exception:
                pass
            self.dll = None
