"""Windows winmm (waveOut) を使った依存ゼロ・低遅延オーディオ再生エンジン。"""
from __future__ import annotations

import ctypes
import sys
import threading
import time

import numpy as np

from ..core.audio import mix_audio_buffer

_IS_WIN = sys.platform == "win32"

if _IS_WIN:
    _winmm = ctypes.windll.winmm
    _WAVE_MAPPER = 0xFFFFFFFF
    _WAVE_FORMAT_PCM = 1
    _WHDR_DONE = 0x00000001

    class _WAVEFORMATEX(ctypes.Structure):
        _fields_ = [
            ("wFormatTag", ctypes.c_uint16),
            ("nChannels", ctypes.c_uint16),
            ("nSamplesPerSec", ctypes.c_uint32),
            ("nAvgBytesPerSec", ctypes.c_uint32),
            ("nBlockAlign", ctypes.c_uint16),
            ("wBitsPerSample", ctypes.c_uint16),
            ("cbSize", ctypes.c_uint16),
        ]

    class _WAVEHDR(ctypes.Structure):
        _fields_ = [
            ("lpData", ctypes.c_char_p),
            ("dwBufferLength", ctypes.c_uint32),
            ("dwBytesRecorded", ctypes.c_uint32),
            ("dwUser", ctypes.c_void_p),
            ("dwFlags", ctypes.c_uint32),
            ("dwLoops", ctypes.c_uint32),
            ("lpNext", ctypes.c_void_p),
            ("reserved", ctypes.c_void_p),
        ]


class AudioPlayer:
    """タイムライン同期用の非ブロッキング音声プレイヤー(Windows winmm)。"""

    def __init__(self, sample_rate: int = 44100):
        self.sample_rate = int(sample_rate)
        self.muted = False
        self.volume = 1.0
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._hwo = ctypes.c_void_p(0) if _IS_WIN else None

    def stop(self) -> None:
        self._stop_evt.set()
        with self._lock:
            if _IS_WIN and self._hwo and self._hwo.value:
                try:
                    _winmm.waveOutReset(self._hwo)
                except Exception:
                    pass
            th = self._thread
            self._thread = None
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=0.15)

    def play_from(
        self,
        start_sec: float,
        duration_sec: float,
        clips: list[tuple],
        fps: float,
        *,
        rate: float = 1.0,
    ) -> None:
        """指定時刻から非同期に再生を開始する。前の再生は即座に停止する。"""
        self.stop()
        if not _IS_WIN or self.muted or self.volume <= 0.0 or rate <= 0.0 or not clips or duration_sec <= 0.0:
            return
        # 最大 120 秒ずつミックスして安全にストリーミング
        dur = min(float(duration_sec), 120.0)
        pcm = mix_audio_buffer(
            clips,
            start_sec=start_sec,
            duration_sec=dur,
            fps=fps,
            sample_rate=self.sample_rate,
            rate=rate,
            master_volume=self.volume,
        )
        if pcm.size == 0 or int(np.abs(pcm).max()) == 0:
            return
        raw = pcm.tobytes()
        evt = threading.Event()
        self._stop_evt = evt
        th = threading.Thread(target=self._run_winmm, args=(raw, evt), daemon=True)
        with self._lock:
            self._thread = th
        th.start()

    def _run_winmm(self, raw: bytes, stop_evt: threading.Event) -> None:
        sr = self.sample_rate
        ch = 2
        bits = 16
        block_align = ch * (bits // 8)
        wfx = _WAVEFORMATEX(
            wFormatTag=_WAVE_FORMAT_PCM,
            nChannels=ch,
            nSamplesPerSec=sr,
            nAvgBytesPerSec=sr * block_align,
            nBlockAlign=block_align,
            wBitsPerSample=bits,
            cbSize=0,
        )
        hwo = ctypes.c_void_p(0)
        rc = _winmm.waveOutOpen(ctypes.byref(hwo), _WAVE_MAPPER, ctypes.byref(wfx), 0, 0, 0)
        if rc != 0:
            return
        with self._lock:
            self._hwo = hwo
        buf = ctypes.create_string_buffer(raw, len(raw))
        hdr = _WAVEHDR(lpData=ctypes.cast(buf, ctypes.c_char_p), dwBufferLength=len(raw))
        try:
            if _winmm.waveOutPrepareHeader(hwo, ctypes.byref(hdr), ctypes.sizeof(hdr)) != 0:
                return
            if _winmm.waveOutWrite(hwo, ctypes.byref(hdr), ctypes.sizeof(hdr)) != 0:
                return
            while not stop_evt.is_set() and not (hdr.dwFlags & _WHDR_DONE):
                time.sleep(0.015)
            _winmm.waveOutReset(hwo)
            _winmm.waveOutUnprepareHeader(hwo, ctypes.byref(hdr), ctypes.sizeof(hdr))
        finally:
            _winmm.waveOutClose(hwo)
            with self._lock:
                if self._hwo is hwo:
                    self._hwo = ctypes.c_void_p(0)
