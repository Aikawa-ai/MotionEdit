"""オーディオ読み込み(WAV ネイティブ / ffmpeg 経由で MP3 等)・波形ピーク計算・ミキシング。Qt に依存しない。"""
from __future__ import annotations

import io
import os
import shutil
import struct
import subprocess
import wave
from dataclasses import dataclass

import numpy as np

AUDIO_EXTS = (".wav", ".mp3", ".m4a", ".ogg", ".flac")


class AudioError(Exception):
    pass


def is_audio_path(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in AUDIO_EXTS


@dataclass
class AudioData:
    path: str
    sample_rate: int
    channels: int
    pcm_i16: np.ndarray      # shape [N, ch], dtype int16
    mono_f32: np.ndarray     # shape [N], dtype float32 in [-1, 1]

    @property
    def n_samples(self) -> int:
        return int(self.mono_f32.shape[0])

    @property
    def duration_sec(self) -> float:
        return self.n_samples / float(self.sample_rate) if self.sample_rate > 0 else 0.0

    def peaks(self, t0: float, t1: float, n_bins: int) -> np.ndarray:
        """区間 [t0, t1] 秒を n_bins 分割した振幅ピーク配列 [n_bins] (0..1) を返す。"""
        n_bins = max(1, int(n_bins))
        out = np.zeros(n_bins, dtype=np.float32)
        if self.n_samples == 0 or t1 <= t0 or self.sample_rate <= 0:
            return out
        sr = float(self.sample_rate)
        i0 = int(round(t0 * sr))
        i1 = int(round(t1 * sr))
        if i1 <= 0 or i0 >= self.n_samples:
            return out
        edges = np.linspace(i0, i1, n_bins + 1)
        m = self.mono_f32
        n = self.n_samples
        for b in range(n_bins):
            a = max(0, int(edges[b]))
            c = min(n, max(a + 1, int(edges[b + 1])))
            if a < n and c > a:
                # 非常に長い区間でも高速にするためストライド間引き
                step = max(1, (c - a) // 128)
                out[b] = float(np.abs(m[a:c:step]).max())
        return np.clip(out, 0.0, 1.0)


def _decode_wav_bytes(data: bytes, path: str) -> AudioData:
    """標準 wave (PCM 8/16/24/32bit) および IEEE float 32bit WAV をデコードする。"""
    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            nf = wf.getnframes()
            raw = wf.readframes(nf)
        if ch <= 0 or sr <= 0:
            raise AudioError("WAV ヘッダが不正です")
        if sw == 1:
            u8 = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
            f32 = (u8 - 128.0) / 128.0
        elif sw == 2:
            i16 = np.frombuffer(raw, dtype="<i2")
            f32 = i16.astype(np.float32) / 32768.0
        elif sw == 3:
            b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
            # 24-bit signed little-endian -> int32
            v = (b[:, 0].astype(np.int32)
                 | (b[:, 1].astype(np.int32) << 8)
                 | (b[:, 2].astype(np.int32) << 16))
            v = np.where(v & 0x800000, v - 0x1000000, v)
            f32 = v.astype(np.float32) / 8388608.0
        elif sw == 4:
            i32 = np.frombuffer(raw, dtype="<i4")
            f32 = i32.astype(np.float32) / 2147483648.0
        else:
            raise AudioError(f"未対応のサンプル幅です: {sw * 8} bit")
        f32 = f32[: (f32.size // ch) * ch].reshape(-1, ch)
        pcm_i16 = np.clip(np.round(f32 * 32767.0), -32768, 32767).astype(np.int16)
        mono = f32.mean(axis=1).astype(np.float32)
        return AudioData(path=os.path.abspath(path), sample_rate=sr, channels=ch, pcm_i16=pcm_i16, mono_f32=mono)
    except wave.Error:
        # IEEE float WAV (format tag == 3) にフォールバック
        return _decode_float_wav(data, path)


def _decode_float_wav(data: bytes, path: str) -> AudioData:
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise AudioError("WAV ファイルとして読み込めませんでした")
    pos = 12
    fmt_tag = ch = sr = bits = 0
    pcm_bytes = b""
    while pos + 8 <= len(data):
        cid = data[pos:pos + 4]
        csz = struct.unpack_from("<I", data, pos + 4)[0]
        body = data[pos + 8: pos + 8 + csz]
        if cid == b"fmt " and len(body) >= 16:
            fmt_tag, ch, sr, _br, _ba, bits = struct.unpack_from("<HHIIHH", body, 0)
        elif cid == b"data":
            pcm_bytes = body
            break
        pos += 8 + csz + (csz & 1)
    if fmt_tag == 3 and bits == 32 and ch > 0 and sr > 0 and pcm_bytes:
        f32 = np.frombuffer(pcm_bytes, dtype="<f4")
        f32 = f32[: (f32.size // ch) * ch].reshape(-1, ch)
        f32 = np.clip(f32, -1.0, 1.0)
        pcm_i16 = np.clip(np.round(f32 * 32767.0), -32768, 32767).astype(np.int16)
        mono = f32.mean(axis=1).astype(np.float32)
        return AudioData(path=os.path.abspath(path), sample_rate=sr, channels=ch, pcm_i16=pcm_i16, mono_f32=mono)
    raise AudioError("未対応の WAV 形式です (PCM 8/16/24/32-bit または 32-bit float に対応)")


def load_audio(path: str) -> AudioData:
    """音声ファイルを読み込んで AudioData を返す。WAV はネイティブ、MP3/M4A 等は ffmpeg を使用。"""
    ap = os.path.abspath(path)
    if not os.path.isfile(ap):
        raise AudioError(f"音声ファイルが見つかりません: {ap}")
    ext = os.path.splitext(ap)[1].lower()
    if ext == ".wav":
        with open(ap, "rb") as f:
            return _decode_wav_bytes(f.read(), ap)
    ff = shutil.which("ffmpeg")
    if not ff:
        raise AudioError(
            f"{ext} の読み込みには ffmpeg が必要です(WAV 形式は追加ツールなしでそのまま読み込めます)。"
        )
    proc = subprocess.run(
        [ff, "-v", "error", "-i", ap, "-f", "wav", "-acodec", "pcm_s16le", "pipe:1"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise AudioError(f"ffmpeg での音声変換に失敗しました: {err or proc.returncode}")
    return _decode_wav_bytes(proc.stdout, ap)


def mix_audio_buffer(
    clips: list[tuple],
    start_sec: float,
    duration_sec: float,
    fps: float,
    *,
    sample_rate: int = 44100,
    rate: float = 1.0,
    master_volume: float = 1.0,
) -> np.ndarray:
    """複数 AudioClipSpec を指定時刻 start_sec から duration_sec 秒ぶんステレオ int16 にミックスする。

    clips: [(AudioClipSpec, AudioData), ...]
    戻り値: shape [N_out, 2], dtype int16。
    """
    n_out = max(0, int(round(duration_sec * sample_rate)))
    if n_out == 0 or rate <= 0.0 or master_volume <= 0.0 or not clips:
        return np.zeros((n_out, 2), dtype=np.int16)

    mix = np.zeros((n_out, 2), dtype=np.float32)
    fps = max(1.0, float(fps))
    # 出力サンプル idx に対応するタイムライン時刻 (秒)
    t_tl = start_sec + (np.arange(n_out, dtype=np.float64) / float(sample_rate)) * float(rate)

    for spec, data in clips:
        if spec.muted or spec.volume <= 0.0 or data.n_samples == 0:
            continue
        clip_start = float(spec.offset_frame) / fps
        trim_in = max(0.0, float(spec.trim_in))
        clip_dur = data.duration_sec - trim_in
        if spec.trim_out is not None:
            clip_dur = min(clip_dur, max(0.0, float(spec.trim_out) - trim_in))
        if clip_dur <= 0.0:
            continue
        t_local = t_tl - clip_start
        mask = (t_local >= 0.0) & (t_local < clip_dur)
        if not mask.any():
            continue
        idx_out = np.nonzero(mask)[0]
        src_pos = (t_local[idx_out] + trim_in) * float(data.sample_rate)
        i0 = np.clip(np.floor(src_pos).astype(np.int64), 0, data.n_samples - 1)
        i1 = np.minimum(i0 + 1, data.n_samples - 1)
        frac = (src_pos - i0).astype(np.float32)[:, None]

        pcm = data.pcm_i16
        if data.channels == 1:
            s0 = pcm[i0, 0:1].astype(np.float32)
            s1 = pcm[i1, 0:1].astype(np.float32)
            val = (1.0 - frac) * s0 + frac * s1
            stereo = np.repeat(val, 2, axis=1)
        else:
            s0 = pcm[i0, :2].astype(np.float32)
            s1 = pcm[i1, :2].astype(np.float32)
            stereo = (1.0 - frac) * s0 + frac * s1

        gain = float(spec.volume) * float(master_volume)
        mix[idx_out] += stereo * gain

    return np.clip(np.round(mix), -32768, 32767).astype(np.int16)
