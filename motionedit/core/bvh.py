"""BVH ファイルの読み込みと書き出し(純 Python + NumPy)。

HIERARCHY (ROOT / JOINT / OFFSET / CHANNELS / End Site) と MOTION を解析して MotionClip を構築する。
BVH の回転チャンネル順 (例: Zrotation Yrotation Xrotation -> Rz·Ry·Rx) は
MotionEdit の Skeleton.rot_order (逆順 'XYZ' = Rz·Ry·Rx) へ正確に対応させる。
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from .errors import NoAnimationError, OutputPathError, UnsupportedAnimationError
from .motion import MotionClip
from .rotation import euler_to_quat, quat_to_euler
from .skeleton import Skeleton

_POS_MAP = {"Xposition": 0, "Yposition": 1, "Zposition": 2}
_ROT_MAP = {"Xrotation": ("X", 0), "Yrotation": ("Y", 1), "Zrotation": ("Z", 2)}
_STD_FPS = (24.0, 25.0, 30.0, 48.0, 50.0, 60.0, 90.0, 100.0, 120.0)


@dataclass
class _BvhJoint:
    name: str
    parent: int
    offset: np.ndarray
    channels: list[str]
    end_offset: np.ndarray | None = None


def _snap_fps(frame_time: float) -> float:
    if frame_time <= 0.0:
        return 30.0
    raw = 1.0 / frame_time
    for s in _STD_FPS:
        if abs(raw - s) <= 0.15:
            return s
    return round(raw, 3)


def _detect_unit_scale(offsets: np.ndarray, t0: np.ndarray | None) -> float:
    """BVH には単位ヘッダがないため、骨格スケールから cm(1.0) か m(100.0) かを推定する。"""
    vals = [float(np.abs(offsets).max())] if offsets.size else [0.0]
    if t0 is not None and t0.size:
        vals.append(float(np.abs(t0).max()))
    peak = max(vals)
    # 通常の人間骨格: cm なら Hips Y ≈ 80–110 (> 10)、m なら ≈ 0.8–1.1 (<= 10)
    return 1.0 if peak > 10.0 else 100.0


def load_bvh(path: str | os.PathLike) -> MotionClip:
    """BVH ファイルを読み込んで MotionClip を返す。"""
    ap = os.path.abspath(os.fspath(path))
    fname = os.path.basename(ap)
    with open(ap, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    joints: list[_BvhJoint] = []
    stack: list[int] = []
    in_end_site = False
    motion_idx = -1

    for idx, raw in enumerate(lines):
        s = raw.strip()
        if not s:
            continue
        toks = s.split()
        head = toks[0]
        if head == "MOTION":
            motion_idx = idx + 1
            break
        if head in ("ROOT", "JOINT"):
            name = " ".join(toks[1:]) if len(toks) > 1 else f"Joint_{len(joints)}"
            parent = stack[-1] if stack else -1
            j_idx = len(joints)
            joints.append(_BvhJoint(name=name, parent=parent, offset=np.zeros(3, dtype=np.float64), channels=[]))
            stack.append(j_idx)
            in_end_site = False
        elif head == "End" and len(toks) >= 2 and toks[1] == "Site":
            in_end_site = True
            stack.append(-2)
        elif head == "OFFSET" and len(toks) >= 4:
            vec = np.array([float(toks[1]), float(toks[2]), float(toks[3])], dtype=np.float64)
            if in_end_site:
                # 親ジョイントへ End Site オフセットを記録
                for p_idx in reversed(stack):
                    if p_idx >= 0:
                        joints[p_idx].end_offset = vec
                        break
            elif stack and stack[-1] >= 0:
                joints[stack[-1]].offset = vec
        elif head == "CHANNELS" and len(toks) >= 2:
            if stack and stack[-1] >= 0:
                n_ch = int(toks[1])
                joints[stack[-1]].channels = toks[2: 2 + n_ch]
        elif head == "}":
            if stack:
                popped = stack.pop()
                if popped == -2:
                    in_end_site = False

    if not joints:
        raise NoAnimationError(f"{fname}: BVH にジョイントが見つかりません")
    if motion_idx < 0:
        raise NoAnimationError(f"{fname}: BVH に MOTION セクションがありません")

    n_frames_hdr = 0
    frame_time = 1.0 / 30.0
    data_start = motion_idx
    for idx in range(motion_idx, len(lines)):
        s = lines[idx].strip()
        if not s:
            continue
        if s.startswith("Frames:"):
            n_frames_hdr = int(s.split(":", 1)[1].strip())
        elif s.startswith("Frame Time:"):
            frame_time = float(s.split(":", 1)[1].strip())
            data_start = idx + 1
            break

    total_ch = sum(len(j.channels) for j in joints)
    if total_ch == 0:
        raise NoAnimationError(f"{fname}: BVH にアニメーションチャンネルがありません")

    # 高速にフレーム数値を一括パース
    raw_nums = " ".join(lines[data_start:])
    arr = np.fromstring(raw_nums, sep=" ", dtype=np.float64)
    n_avail = arr.size // total_ch
    if n_avail == 0:
        raise NoAnimationError(f"{fname}: BVH にフレームデータがありません")
    F = min(n_frames_hdr, n_avail) if n_frames_hdr > 0 else n_avail
    arr = arr[: F * total_ch].reshape(F, total_ch)

    B = len(joints)
    rest_t = np.stack([j.offset for j in joints], axis=0)
    rest_r = np.zeros((B, 3), dtype=np.float64)
    rest_s = np.ones((B, 3), dtype=np.float64)
    t = np.repeat(rest_t[None], F, axis=0)
    r = np.zeros((F, B, 3), dtype=np.float64)
    s = np.ones((F, B, 3), dtype=np.float64)
    animated = np.zeros((B, 3, 3), dtype=bool)
    curve_ids = np.zeros((B, 3, 3), dtype=np.int64)
    rot_orders: list[str] = []

    col = 0
    for bi, j in enumerate(joints):
        rot_axes: list[str] = []
        for ch in j.channels:
            if ch in _POS_MAP:
                ax = _POS_MAP[ch]
                t[:, bi, ax] = arr[:, col]
                animated[bi, 0, ax] = True
            elif ch in _ROT_MAP:
                ax_ch, ax_i = _ROT_MAP[ch]
                rot_axes.append(ax_ch)
                r[:, bi, ax_i] = arr[:, col]
                animated[bi, 1, ax_i] = True
            col += 1
        if len(rot_axes) == 3 and len(set(rot_axes)) == 3:
            # BVH の (A, B, C) は Ra·Rb·Rc なので MotionEdit の rot_order は逆順 CBA
            rot_orders.append("".join(reversed(rot_axes)))
        else:
            rot_orders.append("XYZ")

    unit_scale = _detect_unit_scale(rest_t, t[0])
    # 先頭ジョイントが静止コンテナ(例: Root -> Hips)なら Null 扱いにして Hips をルートボーンにできるようにする
    kinds = ["LimbNode" for _ in joints]
    pos_bones = [i for i in range(B) if animated[i, 0].any()]
    hips = next((i for i in pos_bones if joints[i].name.lower() == "hips"), None)
    if hips is not None and hips > 0 and joints[hips].parent == 0 and float(np.ptp(t[:, 0])) < 1e-6 and float(np.ptp(r[:, 0])) < 1e-6:
        kinds[0] = "Null"

    sk = Skeleton(
        names=tuple(j.name for j in joints),
        kinds=tuple(kinds),
        model_ids=tuple(range(1, B + 1)),
        parents=np.array([j.parent for j in joints], dtype=np.int32),
        rest_t=rest_t,
        rest_r=rest_r,
        rest_s=rest_s,
        rot_order=tuple(rot_orders),
        pre_q=np.tile([1.0, 0.0, 0.0, 0.0], (B, 1)),
        post_q=np.tile([1.0, 0.0, 0.0, 0.0], (B, 1)),
        has_pivot=np.zeros(B, dtype=bool),
        inherit_type=tuple(1 for _ in joints),
        up_axis=1,
        up_sign=1,
        front_axis=2,
        front_sign=1,
        coord_axis=0,
        coord_sign=1,
        unit_scale=unit_scale,
    )

    # ルートボーン推定: 位置がアニメーションしているボーンのうち Hips 優先
    root_idx = 0
    pos_bones = [i for i in range(B) if animated[i, 0].any()]
    hips = next((i for i in pos_bones if joints[i].name.lower() == "hips"), None)
    if hips is not None:
        root_idx = hips
    elif pos_bones:
        # 値が実際に動いているボーンを優先 (Root が 0 固定で Hips が動く SOMA BVH 対応)
        moving = [i for i in pos_bones if float(np.ptp(t[:, i])) > 1e-6]
        root_idx = moving[0] if moving else pos_bones[0]

    fps = _snap_fps(frame_time)
    return MotionClip(
        skeleton=sk,
        fps=fps,
        t=t,
        r=r,
        s=s,
        animated=animated,
        curve_ids=curve_ids,
        extras=[],
        source_path=ap,
        root_index=root_idx,
        warnings=[],
        input_paths=[ap],
    )


def save_bvh(clip: MotionClip, dst: str | os.PathLike, *, overwrite: bool = False) -> None:
    """MotionClip を標準 BVH 形式で書き出す。"""
    dst_p = os.path.abspath(os.fspath(dst))
    if os.path.exists(dst_p) and not overwrite:
        raise OutputPathError(f"出力ファイルが既にあります: {dst_p}")

    sk = clip.skeleton
    B = sk.n_bones
    F = clip.n_frames
    children: list[list[int]] = [[] for _ in range(B)]
    roots: list[int] = []
    for i in range(B):
        p = int(sk.parents[i])
        if p < 0:
            roots.append(i)
        else:
            children[p].append(i)
    if not roots:
        raise UnsupportedAnimationError("BVH に書き出せるルートボーンがありません")

    # 回転はすべて XYZ (BVH 表記: Zrotation Yrotation Xrotation) に統一
    r_xyz = np.empty((F, B, 3), dtype=np.float64)
    for i in range(B):
        if sk.rot_order[i] == "XYZ":
            r_xyz[:, i] = clip.r[:, i]
        else:
            q = euler_to_quat(clip.r[:, i], sk.rot_order[i])
            r_xyz[:, i] = quat_to_euler(q, "XYZ")

    has_pos = [bool(clip.animated[i, 0].any() or int(sk.parents[i]) < 0) for i in range(B)]
    emit_order: list[int] = []
    hdr_lines: list[str] = ["HIERARCHY"]

    def _emit_joint(i: int, depth: int, is_root: bool) -> None:
        emit_order.append(i)
        ind = "  " * depth
        tag = "ROOT" if is_root else "JOINT"
        hdr_lines.append(f"{ind}{tag} {sk.names[i]}")
        hdr_lines.append(f"{ind}{{")
        off = sk.rest_t[i]
        hdr_lines.append(f"{ind}  OFFSET {off[0]:.6f} {off[1]:.6f} {off[2]:.6f}")
        if has_pos[i]:
            hdr_lines.append(f"{ind}  CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation")
        else:
            hdr_lines.append(f"{ind}  CHANNELS 3 Zrotation Yrotation Xrotation")
        if children[i]:
            for ch in children[i]:
                _emit_joint(ch, depth + 1, False)
        else:
            hdr_lines.append(f"{ind}  End Site")
            hdr_lines.append(f"{ind}  {{")
            hdr_lines.append(f"{ind}    OFFSET 0.000000 0.000000 0.000000")
            hdr_lines.append(f"{ind}  }}")
        hdr_lines.append(f"{ind}}}")

    _emit_joint(roots[0], 0, True)
    hdr_lines.append("MOTION")
    hdr_lines.append(f"Frames: {F}")
    ft = 1.0 / clip.fps if clip.fps > 0 else 1.0 / 30.0
    hdr_lines.append(f"Frame Time: {ft:.8f}")

    # フレーム行を作成
    tmp = dst_p + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fo:
            fo.write("\n".join(hdr_lines) + "\n")
            for f in range(F):
                row: list[str] = []
                for bi in emit_order:
                    if has_pos[bi]:
                        tx, ty, tz = clip.t[f, bi]
                        row.append(f"{tx:.6f} {ty:.6f} {tz:.6f}")
                    rx, ry, rz = r_xyz[f, bi]
                    row.append(f"{rz:.6f} {ry:.6f} {rx:.6f}")
                fo.write(" ".join(row) + "\n")
        os.replace(tmp, dst_p)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
