"""タイムラインの編集状態と、その組み立て(docs/design_timeline.md §3〜§5)。Qt に依存しない。

- SeqSpec: 編集状態の全体(不変)。元に戻す・計算の単位。
- layout(): ブロックの位置・実効ブレンド・つなぎ目の区間(軽い。マウスが動くたびに呼んでよい)。
- assemble(): 既存の cut / concat / make_loop を呼んで結果のクリップを作る(式は変えない)。
- 編集の関数(insert, remove, move, trim, split, trim_to, set_lap, set_joint, replace_settings)は
  新しい SeqSpec を返す。できない操作は ValueError(日本語の理由つき)。
"""
from __future__ import annotations

import dataclasses
import math
import os
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field

from . import ops
from .keyframes import (
    KF_EASINGS,
    TimeKey,
    TransformKey,
    eval_time_curve,
    eval_transform_curve,
    normalize_time_keys,
    normalize_xf_keys,
    time_remap_out_len,
)
from .motion import MotionClip
from .ops import LOOP_ROOT_MODES, concat, cut, make_loop

ALIGN_MODES = ops.ALIGN_MODES
EASINGS = ("smoothstep", "linear")
GAP_FRAMES = tuple(range(16, 57, 4))     # 16, 20, …, 56(第 2 段)
GAPS_ENABLED = True                      # 第 2 段: すき間を MotionBricks の生成で埋める
DEFAULT_BLEND = 10


@dataclass(frozen=True)
class Seg:
    """タイムライン上の 1 ブロック = 素材の一部(範囲は両端を含む、0 始まり)。"""
    uid: int
    path: str
    start: int
    end: int
    src_frames: int
    tx: float = 0.0     # 位置オフセット X (m)
    ty: float = 0.0     # 位置オフセット Y (m)
    tz: float = 0.0     # 位置オフセット Z (m)
    rx: float = 0.0     # 回転オフセット X / Pitch (度)
    ry: float = 0.0     # 回転オフセット Y / Yaw (度)
    rz: float = 0.0     # 回転オフセット Z / Roll (度)
    speed: float = 1.0  # 一様速度倍率 (0.05..20.0)
    xf_keys: tuple[TransformKey, ...] = ()
    time_keys: tuple[TimeKey, ...] = ()


@dataclass(frozen=True)
class AudioClipSpec:
    """タイムライン上のオーディオクリップ(音合わせ用)。"""
    uid: int
    path: str
    offset_frame: int = 0
    trim_in: float = 0.0
    trim_out: float | None = None
    volume: float = 1.0
    muted: bool = False


_XF_KEYS = ("tx", "ty", "tz", "rx", "ry", "rz")
_AUDIO_EDIT_KEYS = ("offset_frame", "trim_in", "trim_out", "volume", "muted")


def seg_transform(s: Seg) -> tuple[float, float, float, float, float, float]:
    return (float(s.tx), float(s.ty), float(s.tz), float(s.rx), float(s.ry), float(s.rz))


def has_transform(s: Seg) -> bool:
    if s.xf_keys:
        return True
    return any(abs(v) > 1e-9 for v in seg_transform(s))


def has_time_remap(s: Seg) -> bool:
    return bool(s.time_keys) or abs(float(s.speed) - 1.0) > 1e-6


@dataclass(frozen=True)
class Junction:
    """segs[k] と segs[k+1] の間。"""
    blend: int = DEFAULT_BLEND
    align: str = "position"
    gap: int = 0
    gap_targets: int = 4
    gap_travel: float = 1.0
    gap_variation: int = 0


@dataclass(frozen=True)
class SeqSpec:
    segs: tuple[Seg, ...] = ()
    joints: tuple[Junction, ...] = ()
    easing: str = "smoothstep"
    root_bone: str | None = None
    hip_height: bool = True
    loop_enabled: bool = False
    loop_blend: int = 10
    loop_root: str = "inplace"
    audio_clips: tuple[AudioClipSpec, ...] = ()


_SETTING_KEYS = ("easing", "root_bone", "hip_height", "loop_enabled", "loop_blend", "loop_root")
_JOINT_KEYS = tuple(f.name for f in dataclasses.fields(Junction))


def norm_path(p: str) -> str:
    return os.path.normcase(os.path.abspath(p))


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


# ---------------------------------------------------------------- 検査(§3.1)

def validate(spec: SeqSpec) -> None:
    if not isinstance(spec, SeqSpec):
        raise ValueError("SeqSpec ではありません")
    if len(spec.joints) != max(0, len(spec.segs) - 1):
        raise ValueError(f"つなぎ目の数 {len(spec.joints)} がブロックの数 {len(spec.segs)} と合いません")
    uids = [s.uid for s in spec.segs]
    if len(set(uids)) != len(uids):
        raise ValueError("ブロックの番号(uid)が重複しています")
    for s in spec.segs:
        if not all(_is_int(v) for v in (s.uid, s.start, s.end, s.src_frames)):
            raise ValueError("ブロックの範囲は整数で指定してください")
        if not (0 <= s.start <= s.end <= s.src_frames - 1):
            raise ValueError(f"範囲 {s.start}–{s.end} は不正です({os.path.basename(s.path)} は "
                             f"{s.src_frames} フレームなので 0〜{s.src_frames - 1})")
        for k_xf in _XF_KEYS:
            val = getattr(s, k_xf)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"ブロックの変換 {k_xf}={val!r} は有限な数値にしてください")
        if isinstance(s.speed, bool) or not isinstance(s.speed, (int, float)) or not math.isfinite(float(s.speed)) or not (0.05 <= float(s.speed) <= 20.0):
            raise ValueError(f"ブロックの速度 {s.speed!r} は 0.05〜20.0 の数値にしてください")
        for kf in s.xf_keys:
            if not isinstance(kf, TransformKey) or not _is_int(kf.frame) or kf.frame < 0:
                raise ValueError("トランスフォームキーフレームが不正です")
            if kf.easing not in KF_EASINGS:
                raise ValueError(f"キーフレーム補間 {kf.easing!r} は不正です")
        for tk in s.time_keys:
            if not isinstance(tk, TimeKey) or not _is_int(tk.out_frame) or tk.out_frame < 0:
                raise ValueError("タイムリマップキーフレームが不正です")
            if not math.isfinite(float(tk.src_frame)) or float(tk.src_frame) < 0.0:
                raise ValueError("タイムリマップの素材フレームが不正です")
            if tk.easing not in KF_EASINGS:
                raise ValueError(f"キーフレーム補間 {tk.easing!r} は不正です")
    auids = [a.uid for a in spec.audio_clips]
    if len(set(auids)) != len(auids):
        raise ValueError("オーディオクリップの番号(uid)が重複しています")
    for a in spec.audio_clips:
        if not isinstance(a, AudioClipSpec) or not _is_int(a.uid) or not _is_int(a.offset_frame):
            raise ValueError("オーディオクリップの指定が不正です")
        if isinstance(a.volume, bool) or not isinstance(a.volume, (int, float)) or not (0.0 <= float(a.volume) <= 3.0):
            raise ValueError("オーディオ音量は 0.0〜3.0 です")
    for k, j in enumerate(spec.joints):
        if not _is_int(j.blend) or j.blend < 0:
            raise ValueError(f"つなぎ目 {k + 1} のブレンド {j.blend!r} は 0 以上の整数にしてください")
        if j.align not in ALIGN_MODES:
            raise ValueError(f"つなぎ目 {k + 1} の位置合わせ {j.align!r} は不正です")
        if j.gap != 0:
            if not GAPS_ENABLED:
                raise ValueError("すき間はまだ使えません(第 2 段で対応)")
            if j.gap not in GAP_FRAMES:
                raise ValueError(f"すき間の長さ {j.gap} は不正です({GAP_FRAMES[0]}〜{GAP_FRAMES[-1]} の 4 刻み)")
        if not (_is_int(j.gap_targets) and 1 <= j.gap_targets <= 4):
            raise ValueError("target の枚数は 1〜4 です")
        if isinstance(j.gap_travel, bool) or not isinstance(j.gap_travel, (int, float))                 or not (0.0 <= float(j.gap_travel) <= 3.0):
            raise ValueError("移動量の倍率は 0〜3 です")
        if not (_is_int(j.gap_variation) and 0 <= j.gap_variation <= 11):
            raise ValueError("変化の番号は 0〜11 の整数です")
    if spec.easing not in EASINGS:
        raise ValueError(f"補間 {spec.easing!r} は不正です")
    if spec.loop_root not in LOOP_ROOT_MODES:
        raise ValueError(f"ループのルート {spec.loop_root!r} は不正です")
    if not _is_int(spec.loop_blend) or spec.loop_blend < 1:
        raise ValueError("ループのブレンドは 1 以上の整数にしてください")


# ---------------------------------------------------------------- 配置(§4.1)

def seg_len(s: Seg) -> int:
    raw = s.end - s.start + 1
    return time_remap_out_len(s.time_keys, s.speed, raw)


def effective_blends(spec: SeqSpec) -> list[int]:
    """指定値を、今の範囲で使える上限に切った値(すき間のつなぎ目は 0)。左から順に決める。"""
    lens = [seg_len(s) for s in spec.segs]
    eff: list[int] = []
    for k, j in enumerate(spec.joints):
        before = eff[k - 1] if k > 0 else 0
        mx = max(0, min(lens[k] - before, lens[k] - 1, lens[k + 1] - 1))
        eff.append(0 if j.gap > 0 else max(0, min(j.blend, mx)))
    return eff


def max_blend(spec: SeqSpec, k: int, eff: list[int] | None = None) -> int:
    """つなぎ目 k に指定できる上限(前後のつなぎ目は実効値で数える)。"""
    lens = [seg_len(s) for s in spec.segs]
    eff = effective_blends(spec) if eff is None else eff
    before = eff[k - 1] if k > 0 else 0
    after = eff[k + 1] if k + 1 < len(eff) else 0
    return max(0, min(lens[k] - before, lens[k + 1] - after, lens[k + 1] - 1, lens[k] - 1))


def is_through(spec: SeqSpec, k: int, eff: list[int] | None = None) -> bool:
    """通し編集か(同じ素材の連続した範囲が、ブレンド 0・すき間なし・同じ変換・キー/リマップなしで隣り合う)。"""
    eff = effective_blends(spec) if eff is None else eff
    a, b = spec.segs[k], spec.segs[k + 1]
    return (norm_path(a.path) == norm_path(b.path) and a.end + 1 == b.start
            and seg_transform(a) == seg_transform(b)
            and not a.xf_keys and not b.xf_keys
            and not has_time_remap(a) and not has_time_remap(b)
            and eff[k] == 0 and spec.joints[k].gap == 0)


@dataclass(frozen=True)
class JunctionGeom:
    kind: str        # 'through' | 'butt' | 'blend' | 'gap'
    x0: int          # blend: 重なり区間 / gap: すき間(両端を含む)。through・butt: x0 = 後ろのブロックの先頭、x1 = x0 − 1
    x1: int


@dataclass(frozen=True)
class Layout:
    pos: tuple[int, ...]
    length: tuple[int, ...]
    eff: tuple[int, ...]
    junctions: tuple[JunctionGeom, ...]
    n_frames: int


def layout(spec: SeqSpec) -> Layout:
    lens = [seg_len(s) for s in spec.segs]
    eff = effective_blends(spec)
    pos: list[int] = []
    p = 0
    for k in range(len(lens)):
        pos.append(p)
        if k < len(eff):
            p = p + lens[k] - eff[k] + spec.joints[k].gap
    n = pos[-1] + lens[-1] if lens else 0
    js = []
    for k, j in enumerate(spec.joints):
        end_a = pos[k] + lens[k] - 1
        if j.gap > 0:
            js.append(JunctionGeom("gap", end_a + 1, pos[k + 1] - 1))
        elif eff[k] > 0:
            js.append(JunctionGeom("blend", pos[k + 1], end_a))
        else:
            kind = "through" if is_through(spec, k, eff) else "butt"
            js.append(JunctionGeom(kind, pos[k + 1], pos[k + 1] - 1))
    return Layout(tuple(pos), tuple(lens), tuple(eff), tuple(js), n)


@dataclass(frozen=True)
class Hit:
    kind: str            # 'body' | 'blend' | 'gap' | 'none'
    index: int           # body: ブロック番号 / blend・gap: つなぎ目番号
    source_frame: int    # body のときの素材フレーム(それ以外は −1)


def locate(spec: SeqSpec, frame: int, lay: Layout | None = None) -> Hit:
    """連結結果のフレームがどこに当たるか。重なり区間は 'blend'。"""
    lay = layout(spec) if lay is None else lay
    for k, g in enumerate(lay.junctions):
        if g.kind in ("blend", "gap") and g.x0 <= frame <= g.x1:
            return Hit(g.kind, k, -1)
    for k, s in enumerate(spec.segs):
        p = lay.pos[k]
        if p <= frame <= p + lay.length[k] - 1:
            return Hit("body", k, s.start + (frame - p))
    return Hit("none", -1, -1)


# ---------------------------------------------------------------- 組み立て(§4.3)

@dataclass
class GapInfo:
    """すき間ごとの生成の状態(§4.3, §7.6)。status: 'generated' | 'needed' | 'blocked' | 'unsupported'。"""
    joint: int
    status: str
    request: object | None = None      # GapRequest('needed' / 'generated' / 'blocked')
    message: str = ""
    placement: dict = field(default_factory=dict)   # {'distance_m', 'yaw_deg', ...}
    result: object | None = None       # GenResult('generated')


@dataclass
class AssembleResult:
    clip: MotionClip | None
    layout: Layout
    loop_offset: int = 0
    loop_note: str = ""
    gaps: list[GapInfo] = field(default_factory=list)
    blend_notes: list[tuple[int, int, int]] = field(default_factory=list)


class AssembleCache:
    """途中結果の LRU キャッシュ。出したクリップは誰も書き換えない(concat / cut / make_loop は入力を書き換えない)。"""

    def __init__(self, capacity: int = 64):
        self.capacity = capacity
        self._d: OrderedDict = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key) -> MotionClip | None:
        v = self._d.get(key)
        if v is None:
            self.misses += 1
            return None
        self._d.move_to_end(key)
        self.hits += 1
        return v

    def put(self, key, clip: MotionClip) -> None:
        self._d[key] = clip
        self._d.move_to_end(key)
        while len(self._d) > self.capacity:
            self._d.popitem(last=False)

    def clear(self) -> None:
        self._d.clear()


def runs_of(spec: SeqSpec, eff: list[int] | None = None) -> tuple[list[tuple[str, int, int]], list[int]]:
    """通し編集でつながったブロックを連にまとめる。戻り値: (連の (path, start, end) の列, 連の間のつなぎ目番号)。"""
    eff = effective_blends(spec) if eff is None else eff
    runs: list[list] = []
    rj: list[int] = []
    for k, s in enumerate(spec.segs):
        if k > 0 and is_through(spec, k - 1, eff):
            runs[-1][2] = s.end
        else:
            if k > 0:
                rj.append(k - 1)
            runs.append([s.path, s.start, s.end])
    return [tuple(r) for r in runs], rj


_SOMA_OK: dict = {}


def _soma_reason(clip: MotionClip, ref) -> str | None:
    """soma_check の結果を素材ごとに覚える(素材は書き換えない)。"""
    from .soma import soma_check
    k = (id(clip), id(ref))
    hit = _SOMA_OK.get(k)
    if hit is not None and hit[0] is clip and hit[1] is ref:
        return hit[2]
    msg = soma_check(clip, ref)
    if len(_SOMA_OK) > 256:
        _SOMA_OK.clear()
    _SOMA_OK[k] = (clip, ref, msg)
    return msg


def _slice(clip: MotionClip, idx) -> MotionClip:
    idx = list(idx)
    return dataclasses.replace(clip, t=clip.t[idx], r=clip.r[idx], s=clip.s[idx], extras=[])


NO_REF_REASON = "生成エンジンの情報がまだありません(生成エンジンを一度起動してください)"
ENDPOINT_TOL_M = 1e-3
ENDPOINT_TOL_DEG = 0.1


def _endpoint_error(res, ref) -> tuple[float, float]:
    """生成結果の端点と入力の差(全関節のワールド位置 m、回転 度)の最大。"""
    import numpy as np

    from .soma import soma_world
    req = res.request
    V = res.poses.shape[0]
    a = np.stack([res.poses[0], res.poses[V - 1]])
    b = np.stack([req.context[3], req.target[0]])
    pa, Ra = soma_world(a, ref.parents)
    pb, Rb = soma_world(b, ref.parents)
    dpos = float(np.abs(pa - pb).max())
    # 弦の長さから(arccos((tr−1)/2) は 0 付近で条件が悪く、float32 の姿勢では 0.1° ほど出てしまう)
    ch = np.linalg.norm(Ra - Rb, axis=(-2, -1)) / (2 * np.sqrt(2))
    ang = float(np.degrees(2 * np.arcsin(np.clip(ch, 0.0, 1.0))).max())
    return dpos, ang


def _apply_seg_effects(B: MotionClip, seg: Seg, *, root_bone: str | None) -> MotionClip:
    """単一ブロックにタイムリマップと 3D トランスフォーム(静的またはキーフレーム)を適用する。"""
    if has_time_remap(seg):
        sf = eval_time_curve(seg.time_keys, seg.speed, B.n_frames)
        B = ops.resample_clip_time(B, sf)
    if seg.xf_keys:
        curve = eval_transform_curve(seg.xf_keys, seg_transform(seg), B.n_frames)
        B = ops.apply_clip_transform_curves(B, curve, root_bone=root_bone)
    else:
        xf = seg_transform(seg)
        if any(abs(v) > 1e-9 for v in xf):
            B = ops.apply_clip_transform(B, *xf, root_bone=root_bone)
    return B


def _gap_step(spec: SeqSpec, k: int, R: MotionClip, head: MotionClip, bsrc: MotionClip, nxt, lay: Layout,
              prev_gaps: list, gens, ref, key, nkey, cache, nxt_seg: Seg | None = None):
    """すき間のつなぎ目 k(§7.6)。戻り値: (新しい R, 新しいキー, GapInfo)。"""
    from .gen import GapRequest, heading_for_variation, tokens_for_gap
    from .soma import fbx_to_soma, soma_to_clip
    j = spec.joints[k]
    G = j.gap
    B = cut(bsrc, nxt[1], nxt[2])
    if nxt_seg is not None and has_time_remap(nxt_seg):
        B = ops.resample_clip_time(B, eval_time_curve(nxt_seg.time_keys, nxt_seg.speed, B.n_frames))
    nR = R.n_frames
    # 1. SOMA どうしか
    reason = None
    if ref is None:
        reason = NO_REF_REASON
    else:
        reason = _soma_reason(head, ref) or _soma_reason(bsrc, ref)
    # 2. 後ろの置き場所
    kT = max(1, min(j.gap_targets, B.n_frames))
    tail = _slice(R, range(max(0, nR - 4), nR))
    theta, d, c, pinfo = ops.gap_placement(tail, _slice(B, range(kT)), gap=G, align=j.align, targets=kT,
                                           travel=j.gap_travel, root_bone=spec.root_bone)
    Bp = ops.transform_root(B, theta, d, c, root_bone=spec.root_bone)
    if nxt_seg is not None and has_transform(nxt_seg):
        if nxt_seg.xf_keys:
            curve = eval_transform_curve(nxt_seg.xf_keys, seg_transform(nxt_seg), Bp.n_frames)
            Bp = ops.apply_clip_transform_curves(Bp, curve, root_bone=spec.root_bone)
        else:
            Bp = ops.apply_clip_transform(Bp, *seg_transform(nxt_seg), root_bone=spec.root_bone)
    # 3. 生成の入力
    req = None
    res = None
    status = "unsupported"
    message = reason or ""
    if reason is None:
        ctx_idx = [max(0, nR - 4 + i) for i in range(4)]
        req = GapRequest.make(fbx_to_soma(R, ref, frames=ctx_idx), fbx_to_soma(Bp, ref, frames=range(kT)),
                              tokens_for_gap(G), heading_for_variation(j.gap_variation), ref.model, ref.names)
        res = gens.find(req) if gens is not None else None
        if res is not None:
            status = "generated"
        else:
            # context に前の未生成のすき間(仮の補間)のフレームが入っているなら、まだ入力が決まらない
            blocked = any(g.status != "generated" and lay.junctions[g.joint].x1 >= nR - 4 for g in prev_gaps)
            status = "blocked" if blocked else "needed"
            message = "前のすき間の生成待ち" if blocked else "未生成(仮の補間で表示しています)"
    gid = res.request.key if res is not None else ("placeholder", status)
    key = key + (("gap", G, j.align, j.gap_targets, float(j.gap_travel), j.gap_variation, gid), nkey)
    got = cache.get(key) if cache is not None else None
    warn = None
    if res is not None:
        dpos, dang = _endpoint_error(res, ref)
        pinfo = dict(pinfo, endpoint_mm=dpos * 1000.0, endpoint_deg=dang)
        if dpos > ENDPOINT_TOL_M or dang > ENDPOINT_TOL_DEG:
            warn = f"生成結果の端点が入力と合っていません(最大 {dpos * 1000:.2f} mm / {dang:.2f}°)"
            message = warn
    if got is None:
        if res is not None:
            V = res.poses.shape[0]
            Gc = soma_to_clip(res.poses[1:V - 1], R, ref)
        else:
            Gc = ops.interpolate_gap(R, Bp, G, easing=spec.easing)
        got = concat(R, Gc, blend_frames=0, align="none", easing=spec.easing, root_bone=spec.root_bone,
                     hip_height=False)
        got = concat(got, Bp, blend_frames=0, align="none", easing=spec.easing, root_bone=spec.root_bone,
                     hip_height=False)
        if warn:
            got.warnings.append(warn)
        if cache is not None:
            cache.put(key, got)
    return got, key, GapInfo(k, status, req, message, pinfo, res)


def _loop_note(n_frames: int) -> str:
    return f"結果が {n_frames} フレームしかないのでループ化できません(3 フレーム以上必要)"


def assemble(spec: SeqSpec, media: Mapping[str, MotionClip], *, gens=None, soma_ref=None,
             cache: AssembleCache | None = None) -> AssembleResult:
    """spec を既存の cut / concat / make_loop で組み立てる。media はパス → 素材のクリップ。"""
    validate(spec)
    lay = layout(spec)
    notes = [(k, j.blend, lay.eff[k]) for k, j in enumerate(spec.joints) if j.gap == 0 and lay.eff[k] != j.blend]
    if not spec.segs:
        return AssembleResult(None, lay, blend_notes=notes)
    eff = list(lay.eff)
    runs, rj = runs_of(spec, eff)
    run_segs = [spec.segs[0]] + [spec.segs[k + 1] for k in rj]

    def clip_of(path: str) -> MotionClip:
        c = media.get(path)
        if c is None:
            c = media.get(os.path.abspath(path))
        if c is None:
            raise ValueError(f"素材が読み込まれていません: {path}")
        return c

    head = (spec.easing, spec.root_bone, bool(spec.hip_height))

    def run_key(r, s: Seg):
        c = clip_of(r[0])
        return (norm_path(r[0]), id(c), r[1], r[2], seg_transform(s), s.xf_keys, round(float(s.speed), 6), s.time_keys)

    key = head + (run_key(runs[0], run_segs[0]),)
    R = cache.get(key) if cache is not None else None
    if R is None:
        R = cut(clip_of(runs[0][0]), runs[0][1], runs[0][2])
        R = _apply_seg_effects(R, run_segs[0], root_bone=spec.root_bone)
        if len(runs) == 1:
            R = R.copy()
            R.loop = None
        if cache is not None:
            cache.put(key, R)
    gaps: list[GapInfo] = []
    for i, k in enumerate(rj):
        j = spec.joints[k]
        nxt = runs[i + 1]
        nseg = run_segs[i + 1]
        if j.gap > 0:
            got, gkey, info = _gap_step(spec, k, R, clip_of(runs[0][0]), clip_of(nxt[0]), nxt, lay, gaps, gens,
                                        soma_ref, key, run_key(nxt, nseg), cache, nxt_seg=nseg)
            gaps.append(info)
            key = gkey
            R = got
            continue
        key = key + ((eff[k], j.align, 0, None), run_key(nxt, nseg))
        got = cache.get(key) if cache is not None else None
        if got is None:
            B = cut(clip_of(nxt[0]), nxt[1], nxt[2])
            if has_time_remap(nseg):
                B = ops.resample_clip_time(B, eval_time_curve(nseg.time_keys, nseg.speed, B.n_frames))
            if has_transform(nseg):
                if j.align != "none":
                    B = ops.align_clip_to(R, B, blend_frames=eff[k], align=j.align, root_bone=spec.root_bone)
                if nseg.xf_keys:
                    curve = eval_transform_curve(nseg.xf_keys, seg_transform(nseg), B.n_frames)
                    B = ops.apply_clip_transform_curves(B, curve, root_bone=spec.root_bone)
                else:
                    B = ops.apply_clip_transform(B, *seg_transform(nseg), root_bone=spec.root_bone)
                got = concat(R, B, blend_frames=eff[k], align="none", easing=spec.easing, root_bone=spec.root_bone,
                             hip_height=spec.hip_height)
            else:
                got = concat(R, B, blend_frames=eff[k], align=j.align, easing=spec.easing, root_bone=spec.root_bone,
                             hip_height=spec.hip_height)
            if cache is not None:
                cache.put(key, got)
        R = got
    offset, note = 0, ""
    if spec.loop_enabled:
        n = max(0, min(spec.loop_blend, (R.n_frames - 1) // 2))
        if n < 1:
            note = _loop_note(R.n_frames)
        else:
            lkey = key + (("loop", n, spec.loop_root),)
            got = cache.get(lkey) if cache is not None else None
            if got is None:
                got = make_loop(R, blend_frames=n, root=spec.loop_root, easing=spec.easing,
                                root_bone=spec.root_bone)
                if cache is not None:
                    cache.put(lkey, got)
            R = got
            offset = n
    return AssembleResult(R, lay, offset, note, gaps, notes)


# ---------------------------------------------------------------- 編集(§5)

def next_uid(spec: SeqSpec) -> int:
    return max((s.uid for s in spec.segs), default=0) + 1


def _done(spec: SeqSpec) -> SeqSpec:
    validate(spec)
    return spec


def make_seg(uid: int, path: str, src_frames: int, start: int = 0, end: int | None = None) -> Seg:
    return Seg(uid, os.path.abspath(path), int(start), int(src_frames - 1 if end is None else end), int(src_frames))


def insert(spec: SeqSpec, index: int, seg: Seg, joint: Junction | None = None) -> SeqSpec:
    n = len(spec.segs)
    if not (0 <= index <= n):
        raise ValueError(f"挿入位置 {index} は不正です")
    if any(s.uid == seg.uid for s in spec.segs):
        raise ValueError("ブロックの番号(uid)が重複しています")
    segs = list(spec.segs)
    segs.insert(index, seg)
    joints = list(spec.joints)
    if n >= 1:
        J = joint or Junction()
        if index == 0:
            joints.insert(0, J)
        elif index == n:
            joints.append(J)
        else:
            joints.insert(index - 1, J)
    return _done(dataclasses.replace(spec, segs=tuple(segs), joints=tuple(joints)))


def remove(spec: SeqSpec, index: int) -> SeqSpec:
    n = len(spec.segs)
    if not (0 <= index < n):
        raise ValueError(f"ブロック {index + 1} はありません")
    segs = list(spec.segs)
    del segs[index]
    joints = list(spec.joints)
    if joints:
        del joints[index if index < len(joints) else index - 1]
    return _done(dataclasses.replace(spec, segs=tuple(segs), joints=tuple(joints)))


def move(spec: SeqSpec, src: int, dst: int) -> SeqSpec:
    """src のブロックを取り除き、残りの列の dst 番目に入れる。つなぎ目は場所に付く。"""
    n = len(spec.segs)
    if not (0 <= src < n) or not (0 <= dst < n):
        raise ValueError(f"並べ替えの位置 {src + 1} → {dst + 1} は不正です")
    if src == dst:
        return spec
    segs = list(spec.segs)
    s = segs.pop(src)
    segs.insert(dst, s)
    return _done(dataclasses.replace(spec, segs=tuple(segs)))


def trim(spec: SeqSpec, index: int, start: int, end: int) -> SeqSpec:
    if not (0 <= index < len(spec.segs)):
        raise ValueError(f"ブロック {index + 1} はありません")
    s = spec.segs[index]
    start, end = int(start), int(end)
    if not (0 <= start <= end <= s.src_frames - 1):
        raise ValueError(f"範囲 {start}–{end} は不正です(0〜{s.src_frames - 1}、開始 ≤ 終了)")
    segs = list(spec.segs)
    segs[index] = dataclasses.replace(s, start=start, end=end)
    return _done(dataclasses.replace(spec, segs=tuple(segs)))


def set_transform(spec: SeqSpec, index: int, **changes) -> SeqSpec:
    """ブロック index の 3D 位置・回転オフセット(tx, ty, tz, rx, ry, rz)を変更する。"""
    if not (0 <= index < len(spec.segs)):
        raise ValueError(f"ブロック {index + 1} はありません")
    bad = set(changes) - set(_XF_KEYS)
    if bad:
        raise ValueError(f"不明な変換項目: {sorted(bad)}")
    ch = {k: round(float(v), 6) for k, v in changes.items()}
    segs = list(spec.segs)
    segs[index] = dataclasses.replace(segs[index], **ch)
    return _done(dataclasses.replace(spec, segs=tuple(segs)))


def split_point(spec: SeqSpec, frame: int, lay: Layout | None = None) -> tuple[int, int]:
    """frame(連結結果)の直前で分割できるブロックと、左側の長さ。できなければ ValueError。"""
    lay = layout(spec) if lay is None else lay
    eff = lay.eff
    for k, g in enumerate(lay.junctions):
        if g.kind == "gap" and g.x0 <= frame <= g.x1:
            raise ValueError("すき間は分割できません")
    for k in range(len(spec.segs)):
        ln = lay.length[k]
        left = frame - lay.pos[k]
        e_before = eff[k - 1] if k > 0 else 0
        e_after = eff[k] if k < len(eff) else 0
        if left >= max(1, e_before + 1 if e_before > 0 else 1) and ln - left >= max(1, e_after + 1 if e_after > 0 else 1):
            return k, left
    raise ValueError("ブレンド区間の中やブロックの端では分割できません")


def split(spec: SeqSpec, frame: int, new_uid: int) -> SeqSpec:
    """再生位置(連結結果のフレーム)の直前でブロックを 2 つに割る。結果は分割の前後でビット一致する。"""
    if new_uid in {t.uid for t in spec.segs}:
        raise ValueError("ブロックの番号(uid)が重複しています")
    lay = layout(spec)
    k, left = split_point(spec, frame, lay)
    s = spec.segs[k]
    if has_time_remap(s):
        raise ValueError("タイムリマップ適用中のクリップは分割できません(先に速度/リマップをリセットしてください)")
    x = s.start + left
    if s.xf_keys:
        keys_a = tuple(kf for kf in s.xf_keys if kf.frame < left)
        keys_b = tuple(dataclasses.replace(kf, frame=kf.frame - left) for kf in s.xf_keys if kf.frame >= left)
    else:
        keys_a, keys_b = (), ()
    a = dataclasses.replace(s, end=x - 1, xf_keys=keys_a)
    b = dataclasses.replace(s, uid=new_uid, start=x, xf_keys=keys_b)
    segs = list(spec.segs)
    segs[k:k + 1] = [a, b]
    joints = list(spec.joints)
    align = joints[k].align if k < len(joints) else "position"
    joints.insert(k, Junction(blend=0, align=align))
    out = dataclasses.replace(spec, segs=tuple(segs), joints=tuple(joints))
    # split_point の条件(後ろの重なりより前で分ける)のもとでは、どのつなぎ目の上限も変わらないので、
    # 実効ブレンドは新しいつなぎ目(0)を足しただけになる。指定値は書き換えない(監査3 #16)。
    assert tuple(effective_blends(out)) == tuple(lay.eff[:k]) + (0,) + tuple(lay.eff[k:]), "split changed blends"
    return _done(out)


def trim_to(spec: SeqSpec, frame: int, side: str, index: int | None = None) -> SeqSpec:
    """再生位置のフレームがブロックの先頭('start')/ 末尾('end')になるよう切り詰める(Q / W)。"""
    if side not in ("start", "end"):
        raise ValueError(side)
    h = locate(spec, frame)
    if h.kind != "body" or (index is not None and h.index != index):
        if h.kind == "blend":
            raise ValueError("ブレンド区間の中では切り詰められません")
        raise ValueError("再生位置がブロックの中にありません")
    s = spec.segs[h.index]
    if side == "start":
        return trim(spec, h.index, h.source_frame, s.end)
    return trim(spec, h.index, s.start, h.source_frame)


def set_lap(spec: SeqSpec, k: int, lap: int) -> SeqSpec:
    if not (0 <= k < len(spec.joints)):
        raise ValueError(f"つなぎ目 {k + 1} はありません")
    lap = int(lap)
    j = spec.joints[k]
    if lap >= 0:
        j2 = dataclasses.replace(j, blend=lap, gap=0)
    else:
        if -lap not in GAP_FRAMES:
            raise ValueError(f"すき間の長さ {-lap} は不正です")
        j2 = dataclasses.replace(j, gap=-lap)
    joints = list(spec.joints)
    joints[k] = j2
    return _done(dataclasses.replace(spec, joints=tuple(joints)))


def lap_of(j: Junction) -> int:
    return -j.gap if j.gap > 0 else j.blend


def set_joint(spec: SeqSpec, k: int, **changes) -> SeqSpec:
    if not (0 <= k < len(spec.joints)):
        raise ValueError(f"つなぎ目 {k + 1} はありません")
    bad = set(changes) - set(_JOINT_KEYS)
    if bad:
        raise ValueError(f"不明な項目: {sorted(bad)}")
    joints = list(spec.joints)
    joints[k] = dataclasses.replace(joints[k], **changes)
    return _done(dataclasses.replace(spec, joints=tuple(joints)))


def replace_settings(spec: SeqSpec, **changes) -> SeqSpec:
    bad = set(changes) - set(_SETTING_KEYS)
    if bad:
        raise ValueError(f"不明な項目: {sorted(bad)}")
    return _done(dataclasses.replace(spec, **changes))


def snap_gap(g: float) -> int:
    """すき間の長さの吸着: 8 未満 → 0、8〜18 未満 → 16、以降は最も近い GAP_FRAMES(上限 56)。"""
    if g < 8:
        return 0
    if g < 18:
        return GAP_FRAMES[0]
    return min(GAP_FRAMES, key=lambda v: (abs(v - g), v))


def slip(spec: SeqSpec, index: int, delta: int) -> SeqSpec:
    """ブロックの長さ・位置を変えずに素材内の使用範囲(start..end)だけを delta フレームずらす。"""
    if not (0 <= index < len(spec.segs)):
        raise ValueError(f"ブロック {index + 1} はありません")
    s = spec.segs[index]
    d = int(delta)
    lo = -s.start
    hi = (s.src_frames - 1) - s.end
    d = max(lo, min(hi, d))
    if d == 0:
        return spec
    return trim(spec, index, s.start + d, s.end + d)


def roll(spec: SeqSpec, joint_index: int, delta: int) -> SeqSpec:
    """つなぎ目 joint_index の境界を delta フレーム動かす(前の end と後ろの start を同じ量だけ変更)。"""
    if not (0 <= joint_index < len(spec.joints)):
        raise ValueError(f"つなぎ目 {joint_index + 1} はありません")
    a = spec.segs[joint_index]
    b = spec.segs[joint_index + 1]
    d = int(delta)
    # a.end + d in [a.start, a.src_frames - 1] かつ b.start + d in [0, b.end]
    lo = max(a.start - a.end, -b.start)
    hi = min((a.src_frames - 1) - a.end, b.end - b.start)
    d = max(lo, min(hi, d))
    if d == 0:
        return spec
    segs = list(spec.segs)
    segs[joint_index] = dataclasses.replace(a, end=a.end + d)
    segs[joint_index + 1] = dataclasses.replace(b, start=b.start + d)
    return _done(dataclasses.replace(spec, segs=tuple(segs)))


def remove_many(spec: SeqSpec, indices) -> SeqSpec:
    """複数のブロックを一度に削除する(後ろを詰める)。"""
    idxs = sorted({int(i) for i in indices})
    if not idxs:
        return spec
    n = len(spec.segs)
    if idxs[0] < 0 or idxs[-1] >= n:
        raise ValueError("削除するブロック番号が範囲外です")
    out = spec
    for i in reversed(idxs):
        out = remove(out, i)
    return out


def remove_leave_gap(spec: SeqSpec, index: int) -> SeqSpec:
    """ブロックを削除し、前後にブロックがある場合は元の長さ分のすき間を残す(GAP_FRAMES に吸着)。"""
    n = len(spec.segs)
    if not (0 <= index < n):
        raise ValueError(f"ブロック {index + 1} はありません")
    if index == 0 or index == n - 1:
        return remove(spec, index)
    lay = layout(spec)
    # 前ブロックの末尾と後ブロックの先頭の間のフレーム数を計算
    prev_end = lay.pos[index - 1] + lay.length[index - 1] - 1
    next_start = lay.pos[index + 1]
    raw_gap = max(0, next_start - prev_end - 1)
    g = snap_gap(raw_gap)
    out = remove(spec, index)
    if g > 0:
        out = set_lap(out, index - 1, -g)
    else:
        out = set_lap(out, index - 1, 0)
    return out


def move_many(spec: SeqSpec, indices, dst: int) -> SeqSpec:
    """複数のブロックを順序を保ったまま、残りのブロック列の dst 番目へ移動する。"""
    n = len(spec.segs)
    idxs = sorted({int(i) for i in indices})
    if not idxs:
        return spec
    if idxs[0] < 0 or idxs[-1] >= n:
        raise ValueError("移動するブロック番号が範囲外です")
    idx_set = set(idxs)
    picked = [spec.segs[i] for i in idxs]
    rest = [spec.segs[i] for i in range(n) if i not in idx_set]
    dst = max(0, min(len(rest), int(dst)))
    new_segs = tuple(rest[:dst] + picked + rest[dst:])
    if new_segs == spec.segs:
        return spec
    return _done(dataclasses.replace(spec, segs=new_segs))


# ---------------------------------------------------------------- キーフレーム / タイムリマップ / オーディオ編集

def set_xf_keys(spec: SeqSpec, index: int, keys: tuple[TransformKey, ...] | list[TransformKey]) -> SeqSpec:
    if not (0 <= index < len(spec.segs)):
        raise ValueError(f"ブロック {index + 1} はありません")
    norm = normalize_xf_keys(keys)
    segs = list(spec.segs)
    segs[index] = dataclasses.replace(segs[index], xf_keys=norm)
    return _done(dataclasses.replace(spec, segs=tuple(segs)))


def upsert_xf_key(spec: SeqSpec, index: int, key: TransformKey) -> SeqSpec:
    if not (0 <= index < len(spec.segs)):
        raise ValueError(f"ブロック {index + 1} はありません")
    s = spec.segs[index]
    keys = [k for k in s.xf_keys if k.frame != int(key.frame)]
    keys.append(key)
    return set_xf_keys(spec, index, keys)


def remove_xf_key(spec: SeqSpec, index: int, frame: int) -> SeqSpec:
    if not (0 <= index < len(spec.segs)):
        raise ValueError(f"ブロック {index + 1} はありません")
    s = spec.segs[index]
    keys = [k for k in s.xf_keys if k.frame != int(frame)]
    return set_xf_keys(spec, index, keys)


def set_speed(spec: SeqSpec, index: int, speed: float) -> SeqSpec:
    if not (0 <= index < len(spec.segs)):
        raise ValueError(f"ブロック {index + 1} はありません")
    sp = round(max(0.05, min(20.0, float(speed))), 4)
    segs = list(spec.segs)
    segs[index] = dataclasses.replace(segs[index], speed=sp, time_keys=())
    return _done(dataclasses.replace(spec, segs=tuple(segs)))


def set_time_keys(spec: SeqSpec, index: int, keys: tuple[TimeKey, ...] | list[TimeKey]) -> SeqSpec:
    if not (0 <= index < len(spec.segs)):
        raise ValueError(f"ブロック {index + 1} はありません")
    s = spec.segs[index]
    max_src = float(max(0, s.end - s.start))
    norm = normalize_time_keys(keys, max_src=max_src)
    segs = list(spec.segs)
    segs[index] = dataclasses.replace(segs[index], time_keys=norm, speed=1.0 if norm else segs[index].speed)
    return _done(dataclasses.replace(spec, segs=tuple(segs)))


def upsert_time_key(spec: SeqSpec, index: int, key: TimeKey) -> SeqSpec:
    if not (0 <= index < len(spec.segs)):
        raise ValueError(f"ブロック {index + 1} はありません")
    s = spec.segs[index]
    keys = [k for k in s.time_keys if k.out_frame != int(key.out_frame)]
    keys.append(key)
    return set_time_keys(spec, index, keys)


def remove_time_key(spec: SeqSpec, index: int, out_frame: int) -> SeqSpec:
    if not (0 <= index < len(spec.segs)):
        raise ValueError(f"ブロック {index + 1} はありません")
    s = spec.segs[index]
    keys = [k for k in s.time_keys if k.out_frame != int(out_frame)]
    return set_time_keys(spec, index, keys)


def next_audio_uid(spec: SeqSpec) -> int:
    return max((a.uid for a in spec.audio_clips), default=0) + 1


def add_audio_clip(spec: SeqSpec, clip: AudioClipSpec) -> SeqSpec:
    if any(a.uid == clip.uid for a in spec.audio_clips):
        raise ValueError("オーディオクリップの番号(uid)が重複しています")
    return _done(dataclasses.replace(spec, audio_clips=spec.audio_clips + (clip,)))


def update_audio_clip(spec: SeqSpec, uid: int, **changes) -> SeqSpec:
    bad = set(changes) - set(_AUDIO_EDIT_KEYS)
    if bad:
        raise ValueError(f"不明なオーディオ項目: {sorted(bad)}")
    out = []
    found = False
    for a in spec.audio_clips:
        if a.uid == uid:
            out.append(dataclasses.replace(a, **changes))
            found = True
        else:
            out.append(a)
    if not found:
        raise ValueError(f"オーディオクリップ {uid} はありません")
    return _done(dataclasses.replace(spec, audio_clips=tuple(out)))


def remove_audio_clip(spec: SeqSpec, uid: int) -> SeqSpec:
    out = tuple(a for a in spec.audio_clips if a.uid != uid)
    if len(out) == len(spec.audio_clips):
        raise ValueError(f"オーディオクリップ {uid} はありません")
    return _done(dataclasses.replace(spec, audio_clips=out))
