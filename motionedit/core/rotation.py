"""回転の計算(設計書 §4.3)。

クォータニオンは (w, x, y, z)、単位長、float64。配列の最後の軸が成分。
オイラー角は度で、成分の並びは常に (X, Y, Z)。回転順 'XYZ' は
「X → Y → Z の順に適用」= Rz·Ry·Rx(列ベクトル規約)。
"""
from __future__ import annotations

import numpy as np

ORDERS = ("XYZ", "XZY", "YZX", "YXZ", "ZXY", "ZYX")  # FBX の RotationOrder 0..5
_EVEN = {"XYZ", "YZX", "ZXY"}
_AXIS = {"X": 0, "Y": 1, "Z": 2}


def _axis_quat(angle_rad: np.ndarray, axis: int) -> np.ndarray:
    h = 0.5 * angle_rad
    q = np.zeros(angle_rad.shape + (4,))
    q[..., 0] = np.cos(h)
    q[..., 1 + axis] = np.sin(h)
    return q


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], axis=-1)


def quat_conj(q: np.ndarray) -> np.ndarray:
    q = np.array(q, float, copy=True)
    q[..., 1:] *= -1.0
    return q


def quat_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, float)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def euler_to_quat(deg: np.ndarray, order: str = "XYZ") -> np.ndarray:
    r = np.radians(np.asarray(deg, float))
    q = None
    for ch in order:  # 最初の軸が最初に適用される → 左から掛け足す
        ax = _AXIS[ch]
        qa = _axis_quat(r[..., ax], ax)
        q = qa if q is None else quat_mul(qa, q)
    return q


def euler_to_mat(deg: np.ndarray, order: str = "XYZ") -> np.ndarray:
    return quat_to_mat(euler_to_quat(deg, order))


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, float)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    m = np.empty(q.shape[:-1] + (3, 3))
    m[..., 0, 0] = 1 - 2 * (yy + zz)
    m[..., 0, 1] = 2 * (xy - wz)
    m[..., 0, 2] = 2 * (xz + wy)
    m[..., 1, 0] = 2 * (xy + wz)
    m[..., 1, 1] = 1 - 2 * (xx + zz)
    m[..., 1, 2] = 2 * (yz - wx)
    m[..., 2, 0] = 2 * (xz - wy)
    m[..., 2, 1] = 2 * (yz + wx)
    m[..., 2, 2] = 1 - 2 * (xx + yy)
    return m


def mat_to_quat(m: np.ndarray) -> np.ndarray:
    """回転行列 → クォータニオン(w ≥ 0 に揃える)。"""
    m = np.asarray(m, float)
    shp = m.shape[:-2]
    m = m.reshape(-1, 3, 3)
    q = np.empty((m.shape[0], 4))
    tr = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    # Shepperd 法: 一番大きい成分から求める
    cand = np.stack([tr, m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]], axis=-1)
    k = cand.argmax(axis=-1)
    for case in range(4):
        sel = k == case
        if not sel.any():
            continue
        a = m[sel]
        if case == 0:
            s = np.sqrt(1.0 + a[:, 0, 0] + a[:, 1, 1] + a[:, 2, 2]) * 2
            q[sel] = np.stack([0.25 * s, (a[:, 2, 1] - a[:, 1, 2]) / s,
                               (a[:, 0, 2] - a[:, 2, 0]) / s, (a[:, 1, 0] - a[:, 0, 1]) / s], -1)
        elif case == 1:
            s = np.sqrt(1.0 + a[:, 0, 0] - a[:, 1, 1] - a[:, 2, 2]) * 2
            q[sel] = np.stack([(a[:, 2, 1] - a[:, 1, 2]) / s, 0.25 * s,
                               (a[:, 0, 1] + a[:, 1, 0]) / s, (a[:, 0, 2] + a[:, 2, 0]) / s], -1)
        elif case == 2:
            s = np.sqrt(1.0 + a[:, 1, 1] - a[:, 0, 0] - a[:, 2, 2]) * 2
            q[sel] = np.stack([(a[:, 0, 2] - a[:, 2, 0]) / s, (a[:, 0, 1] + a[:, 1, 0]) / s,
                               0.25 * s, (a[:, 1, 2] + a[:, 2, 1]) / s], -1)
        else:
            s = np.sqrt(1.0 + a[:, 2, 2] - a[:, 0, 0] - a[:, 1, 1]) * 2
            q[sel] = np.stack([(a[:, 1, 0] - a[:, 0, 1]) / s, (a[:, 0, 2] + a[:, 2, 0]) / s,
                               (a[:, 1, 2] + a[:, 2, 1]) / s, 0.25 * s], -1)
    q = quat_normalize(q)
    q[q[:, 0] < 0] *= -1.0
    return q.reshape(shp + (4,))


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.einsum("...ij,...j->...i", quat_to_mat(q), np.asarray(v, float))


def _order_indices(order: str) -> tuple[int, int, int, float]:
    i, j, k = (_AXIS[c] for c in order)
    s = 1.0 if order in _EVEN else -1.0
    return i, j, k, s


def mat_to_euler(m: np.ndarray, order: str = "XYZ") -> np.ndarray:
    """回転行列 → オイラー(度、主値)。成分の並びは (X, Y, Z)。"""
    m = np.asarray(m, float)
    i, j, k, s = _order_indices(order)
    out = np.empty(m.shape[:-2] + (3,))
    rki = m[..., k, i]
    out[..., j] = np.arcsin(np.clip(-s * rki, -1.0, 1.0))
    out[..., i] = np.arctan2(s * m[..., k, j], m[..., k, k])
    out[..., k] = np.arctan2(s * m[..., j, i], m[..., i, i])
    lock = np.abs(rki) > 1.0 - 1e-9
    if np.any(lock):
        out[..., k] = np.where(lock, 0.0, out[..., k])
        out[..., i] = np.where(lock, np.arctan2(-s * m[..., j, k], m[..., j, j]), out[..., i])
    return np.degrees(out)


def quat_to_euler(q: np.ndarray, order: str = "XYZ") -> np.ndarray:
    return mat_to_euler(quat_to_mat(quat_normalize(q)), order)


def unroll_euler(e: np.ndarray, order: str, prev: np.ndarray | None) -> np.ndarray:
    """オイラーの列 e[F, ..., 3](主値)を、前のフレームに最も近い等価表現に直す。

    prev は先頭フレームの基準([..., 3])。None なら先頭は主値のまま。
    """
    e = np.asarray(e, float)
    i, j, k, _ = _order_indices(order)
    out = np.empty_like(e)
    p = None if prev is None else np.asarray(prev, float)
    for f in range(e.shape[0]):
        c1 = e[f]
        if p is None:
            out[f] = c1
            p = c1
            continue
        c2 = c1.copy()
        c2[..., i] = c1[..., i] + 180.0
        c2[..., j] = 180.0 - c1[..., j]
        c2[..., k] = c1[..., k] + 180.0
        c1 = c1 + 360.0 * np.rint((p - c1) / 360.0)
        c2 = c2 + 360.0 * np.rint((p - c2) / 360.0)
        d1 = np.abs(c1 - p).max(axis=-1)
        d2 = np.abs(c2 - p).max(axis=-1)
        pick2 = (d2 < d1)[..., None]
        out[f] = np.where(pick2, c2, c1)
        p = out[f]
    return out


def quat_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """2 つの回転の間の角度(ラジアン、0..π)。

    arccos(|a·b|) は 0 付近で条件が悪い(同じ回転でも 1e-8 rad 程度を返す)ので、
    θ = 4·atan2(‖a − s·b‖, ‖a + s·b‖)(s は a·b の符号。‖a∓b‖ は sin・cos(θ/4) に比例)で求める。
    """
    a = quat_normalize(a)
    b = quat_normalize(b)
    sgn = np.where(np.sum(a * b, axis=-1) < 0, -1.0, 1.0)[..., None]
    return 4.0 * np.arctan2(np.linalg.norm(a - sgn * b, axis=-1), np.linalg.norm(a + sgn * b, axis=-1))


def slerp(a: np.ndarray, b: np.ndarray, w) -> np.ndarray:
    """最短経路の球面線形補間。w は a と同じ形(最後の軸を除く)にブロードキャストできる値。"""
    a = quat_normalize(a)
    b = quat_normalize(b)
    w = np.asarray(w, float)
    dot = np.sum(a * b, axis=-1)
    b = np.where((dot < 0)[..., None], -b, b)
    dot = np.abs(dot)
    w = np.broadcast_to(w, dot.shape)
    near = dot > 0.9995
    theta = np.arccos(np.clip(dot, -1.0, 1.0))
    sin_t = np.sin(theta)
    safe = np.where(near, 1.0, sin_t)
    wa = np.where(near, 1.0 - w, np.sin((1.0 - w) * theta) / safe)
    wb = np.where(near, w, np.sin(w * theta) / safe)
    return quat_normalize(wa[..., None] * a + wb[..., None] * b)


def twist_angle(q: np.ndarray, axis: np.ndarray) -> tuple[float, bool]:
    """q の axis まわりのひねり角(ラジアン、(-π, π])と、判定が不安定だったかどうか。"""
    q = quat_normalize(np.asarray(q, float))
    u = np.asarray(axis, float)
    u = u / np.linalg.norm(u)
    pw = float(q[0])
    pu = float(np.dot(q[1:], u))
    if abs(pw) < 1e-6 and abs(pu) < 1e-6:
        return 0.0, True
    th = 2.0 * np.arctan2(pu, pw)
    th = (th + np.pi) % (2 * np.pi) - np.pi
    if th <= -np.pi:
        th += 2 * np.pi
    return float(th), False


def axis_angle_quat(axis: np.ndarray, angle: float) -> np.ndarray:
    u = np.asarray(axis, float)
    u = u / np.linalg.norm(u)
    h = 0.5 * angle
    return np.concatenate([[np.cos(h)], np.sin(h) * u])
