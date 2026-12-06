"""モーションのデータモデルと読み込み・FK(設計書 §4.1, §4.2)。"""
from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from . import fbx_binary
from .errors import NoAnimationError, UnsupportedAnimationError
from .fbx_binary import KTIME_PER_SEC
from .fbx_scene import Scene, get_props70, prop70_value, split_name
from .rotation import ORDERS, euler_to_quat, quat_conj, quat_mul, quat_to_mat
from .skeleton import Skeleton

TRS_PROPS = ("Lcl Translation", "Lcl Rotation", "Lcl Scaling")
AXES = "XYZ"
MOTION_EXTS = (".fbx", ".bvh")


def is_motion_path(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in MOTION_EXTS
_TIMEMODE_FPS = {
    1: 120.0, 2: 100.0, 3: 60.0, 4: 50.0, 5: 48.0, 6: 30.0, 7: 30.0,
    8: 30000 / 1001, 9: 30000 / 1001, 10: 25.0, 11: 24.0, 12: 1000.0,
    13: 24000 / 1001, 15: 96.0, 16: 72.0, 17: 60000 / 1001,
}
_PIVOT_PROPS = ("RotationOffset", "RotationPivot", "ScalingOffset", "ScalingPivot")


@dataclass
class ExtraChannel:
    """TRS 以外のカーブ。"""
    key: tuple[str, str, str]   # (接続先オブジェクトの "名前\x00\x01クラス", プロパティ名, チャンネル名)
    values: np.ndarray          # float64[F]
    curve_id: int


@dataclass
class MotionClip:
    skeleton: Skeleton
    fps: float
    t: np.ndarray                # float64[F,B,3]
    r: np.ndarray                # float64[F,B,3](度、カーブの生の値)
    s: np.ndarray                # float64[F,B,3]
    animated: np.ndarray         # bool[B,3,3]  [ボーン, T/R/S, X/Y/Z]
    curve_ids: np.ndarray        # int64[B,3,3]
    extras: list[ExtraChannel]
    source_path: str
    root_index: int
    warnings: list[str] = field(default_factory=list)
    # 結果を作るのに使った入力ファイル(出力先がこれらと同じなら拒否する)
    input_paths: list[str] = field(default_factory=list)
    # ループ化した結果なら {'blend', 'root', 'period', 'travel'(m), 'yaw_deg', 'yaw_diff_deg'}
    loop: dict | None = None

    @property
    def n_frames(self) -> int:
        return int(self.t.shape[0])

    @property
    def duration(self) -> float:
        return (self.n_frames - 1) / self.fps if self.fps > 0 else 0.0

    def copy(self) -> "MotionClip":
        return MotionClip(
            skeleton=self.skeleton, fps=self.fps, t=self.t.copy(), r=self.r.copy(), s=self.s.copy(),
            animated=self.animated.copy(), curve_ids=self.curve_ids.copy(),
            extras=[ExtraChannel(e.key, e.values.copy(), e.curve_id) for e in self.extras],
            source_path=self.source_path, root_index=self.root_index, warnings=list(self.warnings),
            input_paths=list(self.input_paths),
            loop=None if self.loop is None else dict(self.loop),
        )


# ---------------------------------------------------------------- 読み込み

def _vec(props: dict, name: str, default) -> np.ndarray:
    v = prop70_value(props, name, None)
    if v is None:
        return np.array(default, float)
    if not isinstance(v, list) or len(v) != 3:
        return np.array(default, float)
    return np.array([float(x) for x in v], float)


def detect_fps(gs: dict, key_times: list[np.ndarray]) -> float:
    tm = prop70_value(gs, "TimeMode", 0)
    tm = int(tm) if tm is not None else 0
    if tm == 14:
        cf = prop70_value(gs, "CustomFrameRate", None)
        if cf and float(cf) > 0:
            return float(cf)
    if tm in _TIMEMODE_FPS:
        return _TIMEMODE_FPS[tm]
    diffs = Counter()
    for kt in key_times:
        if len(kt) > 1:
            diffs.update(np.diff(kt).tolist())
    if diffs:
        d = diffs.most_common(1)[0][0]
        if d > 0:
            return KTIME_PER_SEC / d
    return 30.0


def load_clip(path: str | os.PathLike) -> MotionClip:
    path = os.fspath(path)
    if os.path.splitext(path)[1].lower() == ".bvh":
        from . import bvh
        return bvh.load_bvh(path)
    doc = fbx_binary.read(path)
    return clip_from_document(doc, path)


def clip_from_document(doc, path: str) -> MotionClip:
    fname = os.path.basename(path)
    sc = Scene(doc)
    warnings: list[str] = []
    if sc.objects_node is None or sc.connections_node is None:
        raise NoAnimationError(f"{fname}: Objects または Connections がありません")

    stacks = sc.anim_stacks()
    if not stacks:
        raise NoAnimationError(f"{fname}: アニメーションがありません(AnimationStack が 0 個)")
    if len(stacks) > 1:
        raise UnsupportedAnimationError(f"{fname}: 複数テイク(AnimationStack {len(stacks)} 個)は未対応です")
    layers = sc.layers_of(stacks[0].values()[0])
    if len(layers) > 1:
        raise UnsupportedAnimationError(f"{fname}: 複数レイヤ(AnimationLayer {len(layers)} 個)は未対応です")

    # ---- モデル階層 ----
    models = sc.of_type("Model")
    model_set = set(models)
    parent: dict[int, int] = {}
    for c in sc.connections:
        if c[0] == "OO" and c[1] in model_set and (c[2] == 0 or c[2] in model_set):
            parent[c[1]] = c[2]
    order: list[int] = []
    seen: set[int] = set()

    def visit(i: int, depth: int = 0) -> None:
        if i in seen or i == 0:
            return
        if depth > 10000:
            raise UnsupportedAnimationError(f"{fname}: モデルの親子関係が循環しています")
        p = parent.get(i, 0)
        if p:
            visit(p, depth + 1)
        seen.add(i)
        order.append(i)

    for i in models:
        visit(i)
    idx = {m: k for k, m in enumerate(order)}
    B = len(order)

    names, kinds, rot_orders, inherit = [], [], [], []
    rest_t = np.zeros((B, 3))
    rest_r = np.zeros((B, 3))
    rest_s = np.ones((B, 3))
    pre_q = np.tile([1.0, 0, 0, 0], (B, 1))
    post_q = np.tile([1.0, 0, 0, 0], (B, 1))
    has_pivot = np.zeros(B, bool)
    for k, mid in enumerate(order):
        names.append(sc.obj_name(mid)[0])
        kinds.append(sc.obj_subclass(mid))
        P = get_props70(sc.objects[mid])
        rest_t[k] = _vec(P, "Lcl Translation", [0, 0, 0])
        rest_r[k] = _vec(P, "Lcl Rotation", [0, 0, 0])
        rest_s[k] = _vec(P, "Lcl Scaling", [1, 1, 1])
        active = bool(prop70_value(P, "RotationActive", 0))
        ro = int(prop70_value(P, "RotationOrder", 0) or 0)
        if active:
            if ro < 0 or ro >= len(ORDERS):
                warnings.append(f"{names[-1]}: 未対応の RotationOrder {ro}(XYZ として扱います)")
                ro = 0
            rot_orders.append(ORDERS[ro])
            pre_q[k] = euler_to_quat(_vec(P, "PreRotation", [0, 0, 0]), "XYZ")
            post_q[k] = euler_to_quat(_vec(P, "PostRotation", [0, 0, 0]), "XYZ")
        else:
            rot_orders.append("XYZ")
        has_pivot[k] = any(np.abs(_vec(P, n, [0, 0, 0])).max() > 0 for n in _PIVOT_PROPS)
        it = int(prop70_value(P, "InheritType", 1) or 0)
        inherit.append(it)

    gs = sc.global_settings()

    def gi(n, d):
        v = prop70_value(gs, n, d)
        return int(v) if v is not None else d

    skel = Skeleton(
        names=tuple(names), kinds=tuple(kinds), model_ids=tuple(order),
        parents=np.array([idx.get(parent.get(i, 0), -1) for i in order], int),
        rest_t=rest_t, rest_r=rest_r, rest_s=rest_s, rot_order=tuple(rot_orders),
        pre_q=pre_q, post_q=post_q, has_pivot=has_pivot, inherit_type=tuple(inherit),
        up_axis=gi("UpAxis", 1), up_sign=gi("UpAxisSign", 1),
        front_axis=gi("FrontAxis", 2), front_sign=gi("FrontAxisSign", 1),
        coord_axis=gi("CoordAxis", 0), coord_sign=gi("CoordAxisSign", 1),
        unit_scale=float(prop70_value(gs, "UnitScaleFactor", 1.0) or 1.0),
    )

    # ---- カーブの束縛 ----
    curve_nodes: dict[int, tuple[int, str]] = {}  # カーブノード → (接続先オブジェクト, プロパティ)
    for c in sc.connections:
        if c[0] == "OP" and len(c) >= 4 and c[1] in sc.objects and sc.objects[c[1]].name == "AnimationCurveNode":
            if c[1] in curve_nodes:
                raise UnsupportedAnimationError(f"{fname}: 1 つのカーブノードが複数のプロパティにつながっています")
            curve_nodes[c[1]] = (c[2], c[3])
    curve_bind: dict[int, tuple[int, str]] = {}   # カーブ → (カーブノード, チャンネル)
    for c in sc.connections:
        if c[0] == "OP" and len(c) >= 4 and c[1] in sc.objects and sc.objects[c[1]].name == "AnimationCurve":
            if c[2] not in curve_nodes:
                continue
            if c[1] in curve_bind:
                raise UnsupportedAnimationError(
                    f"{fname}: 1 本のカーブ(ID {c[1]})が複数のカーブノードにつながっています")
            curve_bind[c[1]] = (c[2], c[3])
    if not curve_bind:
        raise NoAnimationError(f"{fname}: アニメーションカーブがありません")

    # キーの読み出し
    keys: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
    for cid in curve_bind:
        cn = sc.objects[cid]
        ktn, kvn, dfn = cn.find("KeyTime"), cn.find("KeyValueFloat"), cn.find("Default")
        kt = ktn.values()[0].astype(np.int64) if ktn is not None and ktn.values() else np.zeros(0, np.int64)
        kv = kvn.values()[0].astype(np.float64) if kvn is not None and kvn.values() else np.zeros(0)
        dv = float(dfn.values()[0]) if dfn is not None and dfn.values() else 0.0
        if len(kt) != len(kv):
            raise UnsupportedAnimationError(f"{fname}: カーブ {cid} の KeyTime と KeyValueFloat の数が違います")
        keys[cid] = (kt, kv, dv)

    fps = detect_fps(gs, [k[0] for k in keys.values()])
    tick = KTIME_PER_SEC / fps
    all_f = [k[0] / tick for k in keys.values() if len(k[0])]
    if not all_f:
        raise NoAnimationError(f"{fname}: キーが 1 つもありません")
    f0 = int(np.rint(min(a.min() for a in all_f)))
    f1 = int(np.rint(max(a.max() for a in all_f)))
    F = f1 - f0 + 1
    frames = np.arange(f0, f1 + 1, dtype=float)

    T = np.repeat(rest_t[None], F, 0)
    R = np.repeat(rest_r[None], F, 0)
    S = np.repeat(rest_s[None], F, 0)
    tgt = {"Lcl Translation": (T, 0), "Lcl Rotation": (R, 1), "Lcl Scaling": (S, 2)}
    animated = np.zeros((B, 3, 3), bool)
    curve_ids = np.zeros((B, 3, 3), np.int64)
    extras: list[ExtraChannel] = []
    resampled = 0
    coarse_cubic = 0
    for cid, (cnid, chan) in curve_bind.items():
        kt, kv, dv = keys[cid]
        if len(kt) == 0:
            vals = np.full(F, dv)
        else:
            kf = kt / tick
            on_grid = len(kf) == F and np.all(np.abs(kf - frames) < 1e-3)
            if on_grid:
                vals = kv.copy()
            else:
                resampled += 1
                vals = np.interp(frames, kf, kv)
                if len(kf) > 1 and np.diff(kf).max() > 1 + 1e-3 and _has_cubic(sc.objects[cid]):
                    coarse_cubic += 1
        target, prop = curve_nodes[cnid]
        ax = chan[-1:] if isinstance(chan, str) else ""
        if target in idx and prop in tgt and ax in AXES and ax:
            arr, tri = tgt[prop]
            b = idx[target]
            a = AXES.index(ax)
            arr[:, b, a] = vals
            animated[b, tri, a] = True
            curve_ids[b, tri, a] = cid
        else:
            o = sc.objects.get(target)
            full = o.values()[1] if o is not None and len(o.values()) > 1 else str(target)
            extras.append(ExtraChannel((full, str(prop), str(chan)), vals, cid))
    if resampled:
        warnings.append(f"{fname}: {resampled} 本のカーブをフレーム格子に線形補間で取り直しました")
    if coarse_cubic:
        warnings.append(f"{fname}: 3 次補間のキーが 1 フレームより粗い間隔のカーブが {coarse_cubic} 本あります"
                        "(線形補間で取り直したので、元の曲線と少し違う可能性があります)")
    for k in range(B):
        if skel.kinds[k] == "LimbNode" and skel.has_pivot[k] and animated[k].any():
            warnings.append(f"{names[k]}: ピボット/オフセットがあります(カット以外は未対応)")
        if inherit[k] not in (1,) and np.abs(S[:, k] - 1).max() > 1e-6:
            warnings.append(f"{names[k]}: InheritType={inherit[k]} でスケールが 1 ではありません")

    clip = MotionClip(
        skeleton=skel, fps=fps, t=T, r=R, s=S, animated=animated, curve_ids=curve_ids,
        extras=extras, source_path=os.path.abspath(path), root_index=-1, warnings=warnings,
        input_paths=[os.path.abspath(path)],
    )
    clip.root_index = find_root_bone(clip)
    return clip


def _has_cubic(curve) -> bool:
    """KeyAttrFlags に 3 次補間(0x08)が含まれるか。"""
    fl = curve.find("KeyAttrFlags")
    if fl is None or not fl.values():
        return False
    return bool(np.any(np.asarray(fl.values()[0]).astype(np.int64) & 0x08))


def find_root_bone(clip: MotionClip, name: str | None = None) -> int:
    """ルートボーン(§4.6)。name を与えればそれを使う。見つからなければ -1。"""
    sk = clip.skeleton
    if name:
        if name not in sk.names:
            raise ValueError(f"ルートボーン '{name}' がありません")
        return sk.names.index(name)
    tops = [i for i in range(sk.n_bones) if sk.kinds[i] == "LimbNode"
            and (sk.parents[i] < 0 or sk.kinds[sk.parents[i]] != "LimbNode")]
    for i in tops:
        if clip.animated[i, 0].any():
            return i
    return tops[0] if tops else -1


# ---------------------------------------------------------------- 回転と FK

def local_quats(clip: MotionClip, r: np.ndarray | None = None) -> np.ndarray:
    """親空間でのローカル回転 G = pre · R · post⁻¹ のクォータニオン [F,B,4]。"""
    sk = clip.skeleton
    r = clip.r if r is None else r
    G = np.empty(r.shape[:2] + (4,))
    for order in set(sk.rot_order):
        cols = [b for b in range(sk.n_bones) if sk.rot_order[b] == order]
        q = euler_to_quat(r[:, cols], order)
        G[:, cols] = quat_mul(quat_mul(sk.pre_q[cols][None], q), quat_conj(sk.post_q[cols])[None])
    return G


def fk(clip: MotionClip) -> tuple[np.ndarray, np.ndarray]:
    """ワールド位置 pos[F,B,3] とワールドの線形部分 rot[F,B,3,3](スケール込み)を返す。"""
    sk = clip.skeleton
    G = quat_to_mat(local_quats(clip))
    F, B = clip.n_frames, sk.n_bones
    W = np.empty((F, B, 3, 3))
    P = np.empty((F, B, 3))
    for b in range(B):
        L = G[:, b] * clip.s[:, b][:, None, :]
        p = sk.parents[b]
        if p < 0:
            W[:, b] = L
            P[:, b] = clip.t[:, b]
        else:
            W[:, b] = W[:, p] @ L
            P[:, b] = P[:, p] + np.einsum("fij,fj->fi", W[:, p], clip.t[:, b])
    return P, W
