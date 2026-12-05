"""キーフレーム補間(3D トランスフォーム / タイムリマップ)。Qt に依存しない。"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

KF_EASINGS = ("linear", "ease_in_out", "ease_in", "ease_out", "step")


def ease_scalar(u: float, mode: str) -> float:
    u = max(0.0, min(1.0, float(u)))
    if mode == "ease_in_out":
        return u * u * (3.0 - 2.0 * u)
    if mode == "ease_in":
        return u * u
    if mode == "ease_out":
        return 1.0 - (1.0 - u) * (1.0 - u)
    if mode == "step":
        return 0.0 if u < 1.0 else 1.0
    return u


def ease_array(u: np.ndarray, mode: str) -> np.ndarray:
    u = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    if mode == "ease_in_out":
        return u * u * (3.0 - 2.0 * u)
    if mode == "ease_in":
        return u * u
    if mode == "ease_out":
        return 1.0 - (1.0 - u) * (1.0 - u)
    if mode == "step":
        return np.where(u < 1.0, 0.0, 1.0)
    return u


@dataclass(frozen=True)
class TransformKey:
    """クリップ内ローカル出力フレームにおける 3D トランスフォームキーフレーム。"""
    frame: int
    tx: float = 0.0
    ty: float = 0.0
    tz: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    rz: float = 0.0
    easing: str = "linear"

    def values(self) -> tuple[float, float, float, float, float, float]:
        return (float(self.tx), float(self.ty), float(self.tz),
                float(self.rx), float(self.ry), float(self.rz))


@dataclass(frozen=True)
class TimeKey:
    """タイムリマップのキーフレーム: 出力ローカルフレーム → 素材ローカルフレーム(seg.start 基準)。"""
    out_frame: int
    src_frame: float
    easing: str = "linear"


def normalize_xf_keys(keys: tuple[TransformKey, ...] | list[TransformKey]) -> tuple[TransformKey, ...]:
    """frame 昇順・重複 frame は後ろ優先で正規化する。"""
    by_f: dict[int, TransformKey] = {}
    for k in keys:
        f = max(0, int(k.frame))
        e = k.easing if k.easing in KF_EASINGS else "linear"
        by_f[f] = TransformKey(
            frame=f,
            tx=round(float(k.tx), 6),
            ty=round(float(k.ty), 6),
            tz=round(float(k.tz), 6),
            rx=round(float(k.rx), 6),
            ry=round(float(k.ry), 6),
            rz=round(float(k.rz), 6),
            easing=e,
        )
    return tuple(by_f[f] for f in sorted(by_f))


def normalize_time_keys(keys: tuple[TimeKey, ...] | list[TimeKey], max_src: float | None = None) -> tuple[TimeKey, ...]:
    """out_frame 昇順・重複 out_frame は後ろ優先で正規化する。"""
    by_f: dict[int, TimeKey] = {}
    for k in keys:
        f = max(0, int(k.out_frame))
        sf = float(k.src_frame)
        if not math.isfinite(sf):
            sf = 0.0
        sf = max(0.0, sf)
        if max_src is not None:
            sf = min(float(max_src), sf)
        e = k.easing if k.easing in KF_EASINGS else "linear"
        by_f[f] = TimeKey(out_frame=f, src_frame=round(sf, 4), easing=e)
    return tuple(by_f[f] for f in sorted(by_f))


def eval_transform_curve(
    keys: tuple[TransformKey, ...],
    fallback: tuple[float, float, float, float, float, float],
    n_frames: int,
) -> np.ndarray:
    """n_frames 分の [n_frames, 6] (tx, ty, tz, rx, ry, rz) 配列を評価する。"""
    n = max(1, int(n_frames))
    out = np.empty((n, 6), dtype=np.float64)
    if not keys:
        out[:] = fallback
        return out
    ks = normalize_xf_keys(keys)
    vals = np.array([k.values() for k in ks], dtype=np.float64)
    if len(ks) == 1:
        out[:] = vals[0]
        return out

    f_first = ks[0].frame
    if f_first > 0:
        out[:min(n, f_first)] = vals[0]
    for i in range(len(ks) - 1):
        k0, k1 = ks[i], ks[i + 1]
        f0, f1 = k0.frame, k1.frame
        if f0 >= n:
            break
        lo = max(0, f0)
        hi = min(n, f1 + 1)
        if hi <= lo:
            continue
        span = max(1, f1 - f0)
        u = (np.arange(lo, hi, dtype=np.float64) - f0) / float(span)
        w = ease_array(u, k0.easing)[:, None]
        out[lo:hi] = (1.0 - w) * vals[i] + w * vals[i + 1]
    f_last = ks[-1].frame
    if f_last + 1 < n:
        out[max(0, f_last + 1):] = vals[-1]
    return out


def eval_transform_at(
    keys: tuple[TransformKey, ...],
    fallback: tuple[float, float, float, float, float, float],
    frame: int,
) -> tuple[float, float, float, float, float, float]:
    """単一ローカルフレームでの 3D トランスフォームを評価する。"""
    if not keys:
        return tuple(float(v) for v in fallback)
    ks = normalize_xf_keys(keys)
    f = int(frame)
    if f <= ks[0].frame:
        return ks[0].values()
    if f >= ks[-1].frame:
        return ks[-1].values()
    for i in range(len(ks) - 1):
        k0, k1 = ks[i], ks[i + 1]
        if k0.frame <= f <= k1.frame:
            span = max(1, k1.frame - k0.frame)
            w = ease_scalar((f - k0.frame) / float(span), k0.easing)
            v0, v1 = k0.values(), k1.values()
            return tuple((1.0 - w) * a + w * b for a, b in zip(v0, v1))
    return ks[-1].values()


def time_remap_out_len(time_keys: tuple[TimeKey, ...], speed: float, raw_len: int) -> int:
    """タイムリマップ / 速度倍率を適用した後の出力フレーム数を返す(1 以上)。"""
    raw = max(1, int(raw_len))
    if time_keys:
        return max(1, int(max(k.out_frame for k in time_keys)) + 1)
    sp = float(speed)
    if abs(sp - 1.0) > 1e-6 and sp > 0.0:
        return max(1, int(round(raw / sp)))
    return raw


def eval_time_curve(time_keys: tuple[TimeKey, ...], speed: float, raw_len: int) -> np.ndarray:
    """出力フレームごとの素材ローカルフレーム番号 [out_len] (0..raw_len-1) を返す。"""
    raw = max(1, int(raw_len))
    out_len = time_remap_out_len(time_keys, speed, raw)
    max_src = float(raw - 1)
    if raw == 1:
        return np.zeros(out_len, dtype=np.float64)
    if not time_keys:
        if out_len == 1:
            return np.array([0.0], dtype=np.float64)
        return np.linspace(0.0, max_src, out_len, dtype=np.float64)

    ks = normalize_time_keys(time_keys, max_src=max_src)
    out = np.empty(out_len, dtype=np.float64)
    if len(ks) == 1:
        out[:] = ks[0].src_frame
        return out
    if ks[0].out_frame > 0:
        out[:min(out_len, ks[0].out_frame)] = ks[0].src_frame
    for i in range(len(ks) - 1):
        k0, k1 = ks[i], ks[i + 1]
        f0, f1 = k0.out_frame, k1.out_frame
        if f0 >= out_len:
            break
        lo = max(0, f0)
        hi = min(out_len, f1 + 1)
        if hi <= lo:
            continue
        span = max(1, f1 - f0)
        u = (np.arange(lo, hi, dtype=np.float64) - f0) / float(span)
        w = ease_array(u, k0.easing)
        out[lo:hi] = (1.0 - w) * k0.src_frame + w * k1.src_frame
    if ks[-1].out_frame + 1 < out_len:
        out[max(0, ks[-1].out_frame + 1):] = ks[-1].src_frame
    return np.clip(out, 0.0, max_src)
