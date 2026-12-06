"""カット・連結・ブレンド・位置合わせ(設計書 §4.4〜4.8)。"""
from __future__ import annotations

import dataclasses
import os

import numpy as np

from .errors import IncompatibleSkeletonError, UnsupportedSkeletonError
from .motion import ExtraChannel, MotionClip, find_root_bone, fk
from .rotation import (axis_angle_quat, euler_to_quat, mat_to_quat, quat_angle, quat_conj, quat_mul,
                       quat_rotate, quat_to_euler, slerp, twist_angle, unroll_euler)

ALIGN_MODES = ("none", "position", "position+yaw")
LOOP_ROOT_MODES = ("inplace", "travel", "travel+yaw")
EASINGS = ("smoothstep", "linear")
# 「B の値が A の静的値と同じ」とみなす許容差(T, R[度], S)
_STATIC_TOL = (1e-5, 1e-4, 1e-6)


# ---------------------------------------------------------------- カット

def cut(clip: MotionClip, start: int, end: int) -> MotionClip:
    """フレーム start〜end(両端を含む、0 始まり)を残す。値は変換しない。"""
    F = clip.n_frames
    if not (isinstance(start, (int, np.integer)) and isinstance(end, (int, np.integer))):
        raise ValueError("開始・終了フレームは整数で指定してください")
    if not (0 <= start <= end <= F - 1):
        raise ValueError(f"範囲 {start}〜{end} は不正です(指定できるのは 0〜{F - 1}、開始 ≤ 終了)")
    out = clip.copy()
    out.loop = None  # ループ済みのクリップを切ったら、もうループではない
    sl = slice(start, end + 1)
    out.t = clip.t[sl].copy()
    out.r = clip.r[sl].copy()
    out.s = clip.s[sl].copy()
    for e in out.extras:
        e.values = e.values[sl].copy()
    return out


# ---------------------------------------------------------------- 互換チェック

def _limb_names(clip: MotionClip) -> list[str]:
    sk = clip.skeleton
    return [sk.names[i] for i in sk.limb_indices()]


def _fmt_names(names, limit=10) -> str:
    names = sorted(names)
    s = ", ".join(names[:limit])
    return s + (", …" if len(names) > limit else "")


def _ancestor_local_mats(clip: MotionClip, root: int) -> np.ndarray:
    """ルートの祖先それぞれのローカル変換 3×4 行列 [F, n_anc, 3, 4](根元から順)。"""
    from .motion import local_quats
    from .rotation import quat_to_mat
    sk = clip.skeleton
    anc = list(reversed(sk.ancestors(root)))
    if not anc:
        return np.zeros((clip.n_frames, 0, 3, 4))
    G = quat_to_mat(local_quats(clip)[:, anc])
    M = np.empty((clip.n_frames, len(anc), 3, 4))
    M[..., :3] = G * clip.s[:, anc][:, :, None, :]
    M[..., 3] = clip.t[:, anc]
    return M


def check_compatible(a: MotionClip, b: MotionClip, root_bone: str | None = None) -> list[str]:
    """連結できなければ IncompatibleSkeletonError。できる場合は警告文のリストを返す。"""
    na = os.path.basename(a.source_path)
    nb = os.path.basename(b.source_path)
    sa, sb = a.skeleton, b.skeleton
    warnings: list[str] = []

    la, lb = _limb_names(a), _limb_names(b)
    for clip, lst, nm in ((a, la, na), (b, lb, nb)):
        dup = {n for n in clip.skeleton.names if clip.skeleton.names.count(n) > 1}
        if dup:
            raise IncompatibleSkeletonError(f"{nm}: モデル名が重複しています({_fmt_names(dup)})")
    only_a = set(la) - set(lb)
    only_b = set(lb) - set(la)
    if only_a or only_b:
        raise IncompatibleSkeletonError(
            f"骨格が一致しません({na} と {nb}): "
            f"A にだけあるボーン {len(only_a)} 本({_fmt_names(only_a)})、"
            f"B にだけあるボーン {len(only_b)} 本({_fmt_names(only_b)})")

    ia, ib = sa.index_map(), sb.index_map()

    def parent_key(sk, i):
        p = int(sk.parents[i])
        if p < 0 or sk.kinds[p] != "LimbNode":
            return None
        return sk.names[p]

    diff_parent = [n for n in la if parent_key(sa, ia[n]) != parent_key(sb, ib[n])]
    if diff_parent:
        raise IncompatibleSkeletonError(f"ボーンの親子関係が違います({na} と {nb}): {_fmt_names(diff_parent)}")

    axes_a = (sa.up_axis, sa.up_sign, sa.front_axis, sa.front_sign, sa.coord_axis, sa.coord_sign)
    axes_b = (sb.up_axis, sb.up_sign, sb.front_axis, sb.front_sign, sb.coord_axis, sb.coord_sign)
    if axes_a != axes_b:
        raise IncompatibleSkeletonError(f"座標軸の設定が違います: {na} {axes_a} / {nb} {axes_b}")
    if abs(sa.unit_scale - sb.unit_scale) > 1e-9:
        if sa.unit_scale <= 0 or sb.unit_scale <= 0:
            raise IncompatibleSkeletonError(f"単位が不正です: {na} {sa.unit_scale} / {nb} {sb.unit_scale}")
        warnings.append(f"単位を自動変換します: {nb} ({sb.unit_scale:g} → {sa.unit_scale:g})")
    if abs(a.fps - b.fps) > 1e-6:
        if a.fps <= 0 or b.fps <= 0:
            raise IncompatibleSkeletonError(f"フレームレートが不正です: {na} {a.fps:g} fps / {nb} {b.fps:g} fps")
        warnings.append(f"フレームレートを自動変換します: {nb} ({b.fps:g} → {a.fps:g} fps)")

    for i in range(sa.n_bones):
        if sa.kinds[i] != "LimbNode" and a.animated[i].any() and sa.names[i] not in ib:
            raise IncompatibleSkeletonError(f"{na} でアニメーションしている {sa.names[i]} が {nb} にありません")

    for clip, nm in ((a, na), (b, nb)):
        sk = clip.skeleton
        piv = [sk.names[i] for i in sk.limb_indices() if sk.has_pivot[i]]
        if piv:
            raise UnsupportedSkeletonError(f"{nm}: ピボット/オフセット付きのボーンは連結できません({_fmt_names(piv)})")

    ra = find_root_bone(a, root_bone)
    rb = find_root_bone(b, root_bone if root_bone else sa.names[ra] if ra >= 0 else None)
    if ra >= 0 and rb >= 0:
        anc_a = [sa.names[i] for i in sa.ancestors(ra)]
        anc_b = [sb.names[i] for i in sb.ancestors(rb)]
        Ma = _ancestor_local_mats(a, ra)
        Mb = _ancestor_local_mats(b, rb)
        if anc_a != anc_b:
            eye = np.eye(4, dtype=np.float64)
            da = float(np.abs(Ma - eye).max()) if Ma.shape[1] else 0.0
            db = float(np.abs(Mb - eye).max()) if Mb.shape[1] else 0.0
            if max(da, db) > 1e-4:
                raise IncompatibleSkeletonError(f"ルート {sa.names[ra]} の祖先が違います: {anc_a} / {anc_b}")
        elif Ma.shape[1]:
            ref = Ma[0]
            d = max(np.abs(Ma - ref).max(), np.abs(Mb - ref).max())
            if d > 1e-4:
                raise IncompatibleSkeletonError(
                    f"ルートの親({', '.join(anc_a)})の変換が {na} と {nb} で違うか、動いています(差 {d:.3g})")

    # 警告
    limb = [n for n in la]
    off = max((np.abs(sa.rest_t[ia[n]] - sb.rest_t[ib[n]]).max() for n in limb), default=0.0)
    if off > 1e-3:
        warnings.append(f"休止姿勢のボーンのオフセットが最大 {off * 100:.1f} cm 違います({na} と {nb})。骨の長さは A のものを使います")
    pre_d = max((float(quat_angle(sa.pre_q[ia[n]], sb.pre_q[ib[n]])) for n in limb), default=0.0)
    if np.degrees(pre_d) >= 0.05:  # 同じ骨格どうしの丸め誤差(1e-6° 程度)では出さない
        warnings.append(f"PreRotation が最大 {np.degrees(pre_d):.1f}° 違います(載せ替えで吸収します)")
    ro = [n for n in limb if sa.rot_order[ia[n]] != sb.rot_order[ib[n]]]
    if ro:
        warnings.append(f"回転順が違うボーンがあります(載せ替えで吸収します): {_fmt_names(ro)}")
    it = [n for n in limb if sa.inherit_type[ia[n]] != sb.inherit_type[ib[n]]]
    if it:
        warnings.append(f"InheritType が違うボーンがあります: {_fmt_names(it)}")
    return warnings


# ---------------------------------------------------------------- 載せ替え

def retarget_rotations(a: MotionClip, b: MotionClip) -> np.ndarray:
    """B の回転を A の骨格の Lcl Rotation に相当するクォータニオン [Fb, Ba, 4] にする(§4.4)。

    B にないモデルは A の休止回転。
    """
    sa, sb = a.skeleton, b.skeleton
    ib = sb.index_map()
    Fb = b.n_frames
    out = np.empty((Fb, sa.n_bones, 4))
    for i in range(sa.n_bones):
        j = ib.get(sa.names[i])
        if j is None:
            out[:, i] = euler_to_quat(np.repeat(sa.rest_r[i][None], Fb, 0), sa.rot_order[i])
            continue
        qb = euler_to_quat(b.r[:, j], sb.rot_order[j])
        same = (sa.rot_order[i] == sb.rot_order[j]
                and float(quat_angle(sa.pre_q[i], sb.pre_q[j])) < 1e-9
                and float(quat_angle(sa.post_q[i], sb.post_q[j])) < 1e-9)
        if same:
            out[:, i] = qb
        else:
            g = quat_mul(quat_mul(sb.pre_q[j][None], qb), quat_conj(sb.post_q[j])[None])
            out[:, i] = quat_mul(quat_mul(quat_conj(sa.pre_q[i])[None], g), sa.post_q[i][None])
    return out


def _g_from_rq(sk, i: int, rq: np.ndarray) -> np.ndarray:
    """A の Lcl Rotation 相当のクォータニオン → 親空間の回転 G = pre·R·post⁻¹。"""
    return quat_mul(quat_mul(sk.pre_q[i][None], rq), quat_conj(sk.post_q[i])[None])


def _rq_from_g(sk, i: int, g: np.ndarray) -> np.ndarray:
    return quat_mul(quat_mul(quat_conj(sk.pre_q[i])[None], g), sk.post_q[i][None])


def _parent_world(clip: MotionClip, root: int) -> tuple[np.ndarray, np.ndarray]:
    """ルートの親のワールド回転(クォータニオン)と平行移動 [F,4], [F,3]。"""
    sk = clip.skeleton
    p = int(sk.parents[root])
    F = clip.n_frames
    if p < 0:
        return np.tile([1.0, 0, 0, 0], (F, 1)), np.zeros((F, 3))
    P, W = fk(clip)
    Wp = W[:, p]
    scale = np.linalg.norm(Wp, axis=1)  # 各列の長さ
    if np.abs(scale - 1.0).max() > 1e-6:
        raise UnsupportedSkeletonError(
            f"{os.path.basename(clip.source_path)}: ルートの祖先にスケールがあります(最大 {scale.max():.6g})")
    return mat_to_quat(Wp), P[:, p]


# ---------------------------------------------------------------- 連結

def blend_weights(n: int, easing: str) -> np.ndarray:
    if n <= 0:
        return np.zeros(0)
    s = (np.arange(n) + 1.0) / (n + 1.0)
    if easing == "smoothstep":
        return 3 * s * s - 2 * s * s * s
    if easing == "linear":
        return s
    raise ValueError(f"補間の種類が不正です: {easing}({' / '.join(EASINGS)})")


def align_transform(a: MotionClip, b: MotionClip, rq_b: np.ndarray, ra: int, ka: int, kb: int,
                    mode: str, tb_root: np.ndarray | None = None,
                    extrapolate: bool = False) -> tuple[float, np.ndarray, np.ndarray, list[str]]:
    """位置合わせの (θ, d, c, 警告) を求める(§4.6)。rq_b は載せ替え済みの B の回転。

    tb_root: B のルートの T(腰の高さの補正の後)。None なら B の生の値。
    extrapolate: ブレンドなし(N=0)のとき、A の最後の 1 フレーム分の水平移動 v を d に足す(§11.3)。
    """
    if mode not in ALIGN_MODES:
        raise ValueError(f"位置合わせの指定が不正です: {mode}({' / '.join(ALIGN_MODES)})")
    sk = a.skeleton
    u = sk.up_vector()
    warns: list[str] = []
    if mode == "none" or ra < 0:
        return 0.0, np.zeros(3), np.zeros(3), warns
    qpA, tpA = _parent_world(a, ra)
    qpB, tpB = _parent_world(_as_a_skeleton(a, b, rq_b), ra)
    from .motion import local_quats
    gA = local_quats(a)[ka, ra]
    pwA = quat_rotate(qpA[ka], a.t[ka, ra]) + tpA[ka]
    QwA = quat_mul(qpA[ka], gA)
    tb = _b_root_t(a, b, ra) if tb_root is None else tb_root
    gB = _g_from_rq(sk, ra, rq_b[kb:kb + 1, ra])[0]
    pwB = quat_rotate(qpB[kb], tb[kb]) + tpB[kb]
    QwB = quat_mul(qpB[kb], gB)
    diff = pwA - pwB
    if extrapolate and ka >= 1:
        prev = quat_rotate(qpA[ka - 1], a.t[ka - 1, ra]) + tpA[ka - 1]
        diff = diff + (pwA - prev)
    d = diff - np.dot(diff, u) * u
    theta = 0.0
    if mode == "position+yaw":
        theta, unstable = twist_angle(quat_mul(QwA, quat_conj(QwB)), u)
        if unstable:
            warns.append("位置合わせ: 向きの差を決められなかったので回転は 0 にしました")
    return float(theta), d, pwB, warns


def rest_fk(skeleton) -> np.ndarray:
    """休止姿勢(rest_t / rest_r / rest_s と Pre/PostRotation)で FK したワールド位置 [B,3]。"""
    from .rotation import quat_to_mat
    sk = skeleton
    B = sk.n_bones
    W = np.empty((B, 3, 3))
    P = np.empty((B, 3))
    for i in range(B):
        q = euler_to_quat(sk.rest_r[i], sk.rot_order[i])
        g = quat_mul(quat_mul(sk.pre_q[i], q), quat_conj(sk.post_q[i]))
        L = quat_to_mat(g) * sk.rest_s[i][None, :]
        p = int(sk.parents[i])
        if p < 0:
            W[i], P[i] = L, sk.rest_t[i]
        else:
            W[i] = W[p] @ L
            P[i] = P[p] + W[p] @ sk.rest_t[i]
    return P


def rest_hip_height(skeleton, root: int) -> float | None:
    """休止姿勢での「ルートの高さ − ルートの子孫 LimbNode の最低点の高さ」(m ではなくファイルの単位)。

    求められない(ルートなし・子孫なし・0.05 m 未満・非有限)ときは None。
    """
    sk = skeleton
    if root < 0:
        return None
    P = rest_fk(sk)
    u = sk.up_vector()
    desc = [i for i in range(sk.n_bones) if sk.kinds[i] == "LimbNode" and root in sk.ancestors(i)]
    if not desc:
        return None
    h = float(P[root] @ u - min(P[i] @ u for i in desc))
    min_h = 0.05 * 100.0 / sk.unit_scale  # 0.05 m をファイルの単位で
    if not np.isfinite(h) or h < min_h:
        return None
    return h


def _b_root_t(a: MotionClip, b: MotionClip, ra: int) -> np.ndarray:
    j = b.skeleton.index_map().get(a.skeleton.names[ra])
    return b.t[:, j].copy() if j is not None else np.repeat(a.skeleton.rest_t[ra][None], b.n_frames, 0)


def _as_a_skeleton(a: MotionClip, b: MotionClip, rq_b: np.ndarray) -> MotionClip:
    """B の値を A の骨格に並べ替えたクリップ(祖先の FK 用)。"""
    sa = a.skeleton
    ib = b.skeleton.index_map()
    Fb = b.n_frames
    t = np.repeat(sa.rest_t[None], Fb, 0)
    s = np.repeat(sa.rest_s[None], Fb, 0)
    r = np.empty((Fb, sa.n_bones, 3))
    for i in range(sa.n_bones):
        j = ib.get(sa.names[i])
        if j is not None:
            t[:, i] = b.t[:, j]
            s[:, i] = b.s[:, j]
        r[:, i] = quat_to_euler(rq_b[:, i], sa.rot_order[i])
    out = a.copy()
    out.t, out.r, out.s = t, r, s
    out.extras = []
    return out


def concat(a: MotionClip, b: MotionClip, *, blend_frames: int = 0, align: str = "position",
           easing: str = "smoothstep", root_bone: str | None = None,
           hip_height: bool = True) -> MotionClip:
    """a の後ろに b をつなぐ。骨格・書き込み基準は a。

    順序: 載せ替え(§4.4)→ 腰の高さの補正(§11.4)→ 位置合わせ(§4.6, §11.3)→ ブレンド(§4.8)。
    """
    N = _as_int(blend_frames, "ブレンドのフレーム数")
    b, conv_notes = match_clip_to(b, a)
    nA, nB = a.n_frames, b.n_frames
    if not (0 <= N <= min(nA, nB) - 1):
        raise ValueError(f"ブレンドのフレーム数 {N} は不正です(0〜{min(nA, nB) - 1})")
    if align not in ALIGN_MODES:
        raise ValueError(f"位置合わせの指定が不正です: {align}({' / '.join(ALIGN_MODES)})")
    w = blend_weights(N, easing)
    warnings = list(a.warnings) + conv_notes + check_compatible(a, b, root_bone)
    sa = a.skeleton
    Ba = sa.n_bones
    ib = b.skeleton.index_map()
    ra = find_root_bone(a, root_bone)

    # ---- B を A の骨格へ ----
    rq_b = retarget_rotations(a, b)
    tB = np.repeat(sa.rest_t[None], nB, 0)
    sB = np.repeat(sa.rest_s[None], nB, 0)
    b_anim = np.zeros((Ba, 3, 3), bool)
    for i in range(Ba):
        j = ib.get(sa.names[i])
        if j is not None:
            tB[:, i] = b.t[:, j]
            sB[:, i] = b.s[:, j]
            b_anim[i] = b.animated[j]

    # ---- 腰の高さの補正(ルートだけ) ----
    if hip_height and a.skeleton is not b.skeleton:
        if ra >= 0:
            warnings += _apply_hip_height(a, b, rq_b, ra, tB, root_bone)
        else:
            warnings.append("腰の高さの補正を行いませんでした(ルートボーンが見つかりません)")

    # ---- 位置合わせ(ルートだけ) ----
    if N >= 1:
        ka, kb = nA - N + N // 2, N // 2
    else:
        ka, kb = nA - 1, 0
    theta, d, c, wl = align_transform(a, b, rq_b, ra, ka, kb, align,
                                      tb_root=tB[:, ra] if ra >= 0 else None, extrapolate=(N == 0))
    warnings += wl
    if ra >= 0 and align != "none":
        u = sa.up_vector()
        qp, tp = _parent_world(_as_a_skeleton(a, b, rq_b), ra)
        qth = axis_angle_quat(u, theta)
        pw = quat_rotate(qp, tB[:, ra]) + tp
        pw2 = quat_rotate(np.broadcast_to(qth, qp.shape), pw - c) + c + d
        tB[:, ra] = quat_rotate(quat_conj(qp), pw2 - tp)
        g = _g_from_rq(sa, ra, rq_b[:, ra])
        qw2 = quat_mul(qth[None], quat_mul(qp, g))
        rq_b[:, ra] = _rq_from_g(sa, ra, quat_mul(quat_conj(qp), qw2))

    # ---- 組み立て ----
    F = nA + nB - N
    cut0 = nA - N  # ここから先(ブレンド区間+B 区間)は再計算
    t = np.empty((F, Ba, 3))
    s = np.empty((F, Ba, 3))
    t[:cut0], s[:cut0] = a.t[:cut0], a.s[:cut0]
    if N:
        wv = w[:, None, None]
        t[cut0:nA] = (1 - wv) * a.t[cut0:nA] + wv * tB[:N]
        s[cut0:nA] = (1 - wv) * a.s[cut0:nA] + wv * sB[:N]
    t[nA:] = tB[N:]
    s[nA:] = sB[N:]

    # 回転: クォータニオンで混ぜて A の回転順で再ベイク
    rq_a = np.empty((N, Ba, 4))
    for i in range(Ba):
        rq_a[:, i] = euler_to_quat(a.r[cut0:nA, i], sa.rot_order[i])
    q_tail = np.empty((F - cut0, Ba, 4))
    if N:
        q_tail[:N] = slerp(rq_a, rq_b[:N], np.broadcast_to(w[:, None], (N, Ba)))
    q_tail[N:] = rq_b[N:]
    r = np.empty((F, Ba, 3))
    r[:cut0] = a.r[:cut0]
    for order in set(sa.rot_order):
        cols = [i for i in range(Ba) if sa.rot_order[i] == order]
        e = quat_to_euler(q_tail[:, cols], order)
        r[cut0:, cols] = unroll_euler(e, order, a.r[cut0 - 1, cols])

    # ---- チャンネルの対応(§4.5) ----
    animated = a.animated.copy()
    arrays = (t, r, s)
    rests = (sa.rest_t, sa.rest_r, sa.rest_s)
    for i in range(Ba):
        for tri in range(3):
            a_has = a.animated[i, tri].any()
            b_has = b_anim[i, tri].any()
            if a_has:
                if tri == 1:
                    # 再ベイクで、カーブのない軸の値が変わるならその軸も作る
                    for ax in range(3):
                        if not animated[i, 1, ax]:
                            if np.abs(r[:, i, ax] - sa.rest_r[i, ax]).max() > _STATIC_TOL[1]:
                                animated[i, 1, ax] = True
                            else:
                                r[:, i, ax] = sa.rest_r[i, ax]
                continue
            if b_has:
                dev = np.abs(arrays[tri][:, i] - rests[tri][i]).max(axis=0)
                if (dev > _STATIC_TOL[tri]).any():
                    animated[i, tri] = True  # 全 3 軸を新しく作る(curve_ids は 0 のまま)
                    continue
            # A にも B にもない(または B の値が A の静的値と同じ) → A の静的値のまま
            arrays[tri][:, i] = rests[tri][i]

    # ---- その他チャンネル ----
    extras = []
    b_extra = {e.key: e for e in b.extras}
    a_keys = {e.key for e in a.extras}
    for e in a.extras:
        eb = b_extra.get(e.key)
        if eb is None:
            vb = np.full(nB, e.values[-1])
            warnings.append(f"その他チャンネル {e.key[1]} {e.key[2]} が B にないので、A の最後の値を保ちます")
        else:
            vb = eb.values
        v = np.empty(F)
        v[:cut0] = e.values[:cut0]
        if N:
            v[cut0:nA] = (1 - w) * e.values[cut0:nA] + w * vb[:N]
        v[nA:] = vb[N:]
        extras.append(ExtraChannel(e.key, v, e.curve_id))
    dropped = [k for k in b_extra if k not in a_keys]
    if dropped:
        warnings.append(f"B にだけあるその他チャンネル {len(dropped)} 本は捨てました")

    out = MotionClip(
        skeleton=sa, fps=a.fps, t=t, r=r, s=s, animated=animated, curve_ids=a.curve_ids.copy(),
        extras=extras, source_path=a.source_path, root_index=ra if ra >= 0 else a.root_index,
        warnings=list(dict.fromkeys(warnings)),
        input_paths=list(dict.fromkeys(a.input_paths + b.input_paths)),
    )
    return out


def _apply_hip_height(a: MotionClip, b: MotionClip, rq_b: np.ndarray, ra: int, tB: np.ndarray,
                      root_bone: str | None) -> list[str]:
    """B のルートのワールド位置を、地面上の点 g を中心に k = hA/hB 倍する(§11.4)。tB を書き換える。"""
    sa = a.skeleton
    nb = os.path.basename(b.source_path)
    rb = b.skeleton.index_map().get(sa.names[ra], -1)
    hA = rest_hip_height(sa, ra)
    hB = rest_hip_height(b.skeleton, rb) if rb >= 0 else None
    if hA is None or hB is None or not (0.5 <= hA / hB <= 2.0):
        m = 100.0 / sa.unit_scale  # 1 m あたりの単位数
        fa = f"{hA / m:.3f}" if hA is not None else "?"
        fb = f"{hB / m:.3f}" if hB is not None else "?"
        return [f"腰の高さの補正を行いませんでした(休止姿勢から腰の高さを求められません: A {fa} m / B {fb} m)"]
    k = hA / hB
    if abs(k - 1.0) < 1e-4:
        return []
    u = sa.up_vector()
    qp, tp = _parent_world(_as_a_skeleton(a, b, rq_b), ra)
    pw = quat_rotate(qp, tB[:, ra]) + tp
    g = pw[0] - np.dot(pw[0], u) * u
    pw_s = g + k * (pw - g)
    tB[:, ra] = quat_rotate(quat_conj(qp), pw_s - tp)
    m = 100.0 / sa.unit_scale
    return [f"腰の高さの補正: {nb} のルートの移動を {k:.3f} 倍にしました"
            f"(休止時の腰の高さ A {hA / m:.3f} m / B {hB / m:.3f} m)。切るには --no-hip-height"]


def _as_int(v, what: str) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
        if isinstance(v, (float, np.floating)) and float(v).is_integer():
            return int(v)
        raise ValueError(f"{what}は整数で指定してください: {v!r}")
    return int(v)


def _as_list(v, n: int, what: str) -> list:
    if isinstance(v, (list, tuple)):
        if len(v) != n:
            raise ValueError(f"{what} の個数 {len(v)} がつなぎ目の数 {n} と合いません")
        return list(v)
    return [v] * n


def concat_many(clips: list[MotionClip], *, blend_frames: int | list[int] = 0,
                align: str | list[str] = "position", easing: str = "smoothstep",
                root_bone: str | None = None, hip_height: bool = True) -> MotionClip:
    """左から順に concat を畳み込む。"""
    if not clips:
        raise ValueError("クリップがありません")
    if len(clips) == 1:
        out1 = clips[0].copy()
        out1.loop = None
        return out1
    nj = len(clips) - 1
    Ns = [_as_int(x, "ブレンドのフレーム数") for x in _as_list(blend_frames, nj, "ブレンドのフレーム数")]
    aligns = _as_list(align, nj, "位置合わせ")
    for k, c in enumerate(clips):
        before = Ns[k - 1] if k > 0 else 0
        after = Ns[k] if k < nj else 0
        for n_ in (before, after):
            if n_ < 0 or (n_ > 0 and n_ > c.n_frames - 1):
                raise ValueError(
                    f"ブレンドのフレーム数 {n_} は不正です(クリップ {k + 1} は {c.n_frames} フレームなので"
                    f" 0〜{c.n_frames - 1})")
        if before + after > c.n_frames:
            raise ValueError(
                f"クリップ {k + 1}({os.path.basename(c.source_path)})は {c.n_frames} フレームしかなく、"
                f"前後のブレンド {before}+{after} フレームに足りません")
    out = clips[0]
    for k in range(nj):
        out = concat(out, clips[k + 1], blend_frames=Ns[k], align=aligns[k], easing=easing, root_bone=root_bone,
                     hip_height=hip_height)
    return out


def max_blend_frames(clips_frames: list[int], blends: list[int], joint: int) -> int:
    """つなぎ目 joint(クリップ joint と joint+1 の間)で指定できるブレンドの上限。"""
    a, b = clips_frames[joint], clips_frames[joint + 1]
    before = blends[joint - 1] if joint > 0 else 0
    after = blends[joint + 1] if joint + 1 < len(blends) else 0
    return max(0, min(a - 1, b - 1, a - before, b - after))


# ---------------------------------------------------------------- ループ化(§11.1)

def make_loop(clip: MotionClip, *, blend_frames: int, root: str = "inplace",
              easing: str = "smoothstep", root_bone: str | None = None) -> MotionClip:
    """末尾 N フレームを先頭へ混ぜてループさせる。戻り値は F − N + 1 フレーム(最後 = 最初のポーズ)。

    concat(C, C, N) の出力のフレーム N〜F を切り出す。出力は C のフレーム N から始まる。
    """
    N = _as_int(blend_frames, "ループのブレンドのフレーム数")
    F = clip.n_frames
    if root not in LOOP_ROOT_MODES:
        raise ValueError(f"ループのルートの指定が不正です: {root}({' / '.join(LOOP_ROOT_MODES)})")
    if not (1 <= N <= (F - 1) // 2):
        if (F - 1) // 2 < 1:
            raise ValueError(f"ループ化するには 3 フレーム以上必要です(このクリップは {F} フレーム)")
        raise ValueError(f"ループのブレンド {N} は不正です(このクリップは {F} フレームなので 1〜{(F - 1) // 2})")
    sk = clip.skeleton
    ra = find_root_bone(clip, root_bone)
    align = "none" if ra < 0 else ("position+yaw" if root == "travel+yaw" else "position")
    cc = concat(clip, clip, blend_frames=N, align=align, easing=easing, root_bone=root_bone, hip_height=False)
    out = cut(cc, N, F)
    L = F - N
    warnings = [w for w in out.warnings]
    u = sk.up_vector()
    m = 100.0 / sk.unit_scale  # 1 m あたりの単位数
    info = {"blend": N, "root": root, "period": L, "travel": 0.0, "yaw_deg": 0.0, "yaw_diff_deg": 0.0}
    if ra >= 0:
        from .motion import local_quats
        qp, tp = _parent_world(clip, ra)
        g = local_quats(clip)[:, ra]
        pw = quat_rotate(qp, clip.t[:, ra]) + tp
        qw = quat_mul(qp, g)
        ka, kb = F - N + N // 2, N // 2
        dd = pw[ka] - pw[kb]
        yaw_diff, _ = twist_angle(quat_mul(qw[ka], quat_conj(qw[kb])), u)
        info["yaw_diff_deg"] = float(np.degrees(yaw_diff))
        if root == "travel+yaw":
            info["yaw_deg"] = float(np.degrees(yaw_diff))
        if abs(np.degrees(yaw_diff)) > 15.0 and root != "travel+yaw":
            warnings.append(f"ループ化: 先頭と末尾で向きが {np.degrees(yaw_diff):.1f}° 違います。ブレンド区間で向きを戻すので"
                            "足が滑って見えることがあります(切り出し範囲を見直すか、travel+yaw を使ってください)")
        hd = abs(float(np.dot(dd, u))) / m
        if hd > 0.10:
            warnings.append(f"ループ化: 先頭と末尾で腰の高さが {hd:.2f} m 違います")
        # 1 周の移動は出力のルートの「最後 − 最初」の水平成分(inplace は差し引く前の値)。
        # travel では基準フレーム間の |d| と同じ。travel+yaw では回転の中心がずれるので出力から求める(監査2 #4)
        qpo, tpo = _parent_world(out, ra)
        pwo = quat_rotate(qpo[[0, L]], out.t[[0, L], ra]) + tpo[[0, L]]
        dc = pwo[1] - pwo[0]
        d_cyc = dc - np.dot(dc, u) * u
        info["travel"] = float(np.linalg.norm(d_cyc) / m)
        if root == "inplace":
            local = quat_rotate(quat_conj(qpo[0]), d_cyc)  # 祖先は静止(§4.5 条件 7)
            j = np.arange(L + 1)[:, None]
            out.t[:, ra] = out.t[:, ra] - (j / L) * local[None, :]
            out.t[L, ra] = out.t[0, ra]
    # 閉じのフレームの回転: ほぼ同じなら先頭の値をそのまま入れる(ビット一致)
    for i in range(sk.n_bones):
        if root == "travel+yaw" and i == ra:
            continue
        if np.abs(out.r[L, i] - out.r[0, i]).max() < 1e-3:
            out.r[L, i] = out.r[0, i]
    out.warnings = list(dict.fromkeys(warnings))
    out.loop = info
    return out


# ---------------------------------------------------------------- すき間(docs/design_timeline.md §7.4, §7.6)

def root_world(clip: MotionClip, root: int) -> tuple[np.ndarray, np.ndarray]:
    """ルートのワールド位置 [F,3] と回転(クォータニオン)[F,4]。"""
    sk = clip.skeleton
    from .motion import local_quats
    qp, tp = _parent_world(clip, root)
    g = local_quats(clip)[:, root]
    return quat_rotate(qp, clip.t[:, root]) + tp, quat_mul(qp, g)


def transform_root(clip: MotionClip, theta: float, d: np.ndarray, c: np.ndarray, *,
                   root_bone: str | None = None) -> MotionClip:
    """ルートのワールド位置・向きに D(x) = Rθ(x − c) + c + d を掛けた写しを返す(ほかのボーンは不変)。

    式は concat の位置合わせ(§4.6)と同じ。concat には手を入れず、同じ式をここに書く。
    """
    out = clip.copy()
    sk = clip.skeleton
    ra = find_root_bone(clip, root_bone)
    d = np.asarray(d, float)
    if ra < 0 or (abs(theta) < 1e-15 and not np.any(d)):
        return out
    u = sk.up_vector()
    qp, tp = _parent_world(clip, ra)
    qth = axis_angle_quat(u, theta)
    pw = quat_rotate(qp, clip.t[:, ra]) + tp
    pw2 = quat_rotate(np.broadcast_to(qth, qp.shape), pw - c) + c + d
    out.t[:, ra] = quat_rotate(quat_conj(qp), pw2 - tp)
    rq = euler_to_quat(clip.r[:, ra], sk.rot_order[ra])
    g = _g_from_rq(sk, ra, rq)
    qw2 = quat_mul(qth[None], quat_mul(qp, g))
    rq2 = _rq_from_g(sk, ra, quat_mul(quat_conj(qp), qw2))
    out.r[:, ra] = unroll_euler(quat_to_euler(rq2, sk.rot_order[ra]), sk.rot_order[ra], None)
    for ax in range(3):
        if not out.animated[ra, 0, ax] and np.abs(out.t[:, ra, ax] - sk.rest_t[ra, ax]).max() > _STATIC_TOL[0]:
            out.animated[ra, 0, ax] = True
        if not out.animated[ra, 1, ax] and np.abs(out.r[:, ra, ax] - sk.rest_r[ra, ax]).max() > _STATIC_TOL[1]:
            out.animated[ra, 1, ax] = True
    return out


def gap_placement(r: MotionClip, b: MotionClip, *, gap: int, align: str, targets: int = 4, travel: float = 1.0,
                  root_bone: str | None = None) -> tuple[float, np.ndarray, np.ndarray, dict]:
    """すき間の後ろのクリップ b の置き場所 (θ, d, c, 情報)。D(x) = Rθ(x − c) + c + d(§7.4)。

    position 系: 前の終点から、最初の 1 フレームは前の速度 vA、残りの G フレームは (vA + Rθ·vB)/2 で進んだ所。
    """
    if align not in ALIGN_MODES:
        raise ValueError(f"位置合わせの指定が不正です: {align}({' / '.join(ALIGN_MODES)})")
    sk = r.skeleton
    u = sk.up_vector()
    sigma = sk.unit_scale / 100.0

    def h(x):
        return x - np.dot(x, u) * u

    ra = find_root_bone(r, root_bone)
    rb = b.skeleton.index_map().get(sk.names[ra], -1) if ra >= 0 else -1
    info = {"distance_m": 0.0, "yaw_deg": 0.0, "vA": np.zeros(3), "vB": np.zeros(3)}
    if ra < 0 or rb < 0:
        return 0.0, np.zeros(3), np.zeros(3), info
    pwR, QwR = root_world(r, ra)
    pwB, QwB = root_world(b, rb)
    nR, nB = r.n_frames, b.n_frames
    mA = min(3, nR - 1)
    vA = h(pwR[-1] - pwR[-1 - mA]) / mA if mA > 0 else np.zeros(3)
    kT = max(1, min(int(targets), nB))
    mB = kT - 1
    vB = h(pwB[mB] - pwB[0]) / mB if mB > 0 else np.zeros(3)
    c = pwB[0].copy()
    theta = 0.0
    if align == "position+yaw":
        theta, _unstable = twist_angle(quat_mul(QwR[-1], quat_conj(QwB[0])), u)
    if align == "none":
        d = np.zeros(3)
    else:
        qth = axis_angle_quat(u, theta)
        delta = vA + gap * (vA + quat_rotate(qth, vB)) / 2.0
        d = h(pwR[-1] - pwB[0]) + float(travel) * delta
    qth = axis_angle_quat(u, theta)
    yaw, _ = twist_angle(quat_mul(QwR[-1], quat_conj(quat_mul(qth, QwB[0]))), u)
    info = {"distance_m": float(np.linalg.norm(h(pwB[0] + d - pwR[-1])) * sigma),
            "yaw_deg": float(np.degrees(yaw)), "vA": vA, "vB": vB}
    return float(theta), d, c, info


def interpolate_gap(r: MotionClip, bp: MotionClip, frames: int, *, easing: str = "smoothstep") -> MotionClip:
    """仮の補間: r の最後のフレームと bp(r の骨格に載せ替え)の最初のフレームの間の frames フレーム。

    重み w_i = smoothstep((i + 1) / (frames + 1))。T・S は線形、回転は slerp。SOMA でない骨格でも動く。
    """
    G = int(frames)
    sa = r.skeleton
    Ba = sa.n_bones
    w = blend_weights(G, easing)
    rq_b = retarget_rotations(r, cut(bp, 0, 0))[0]
    ib = bp.skeleton.index_map()
    tb = sa.rest_t.copy()
    sb = sa.rest_s.copy()
    for i in range(Ba):
        j = ib.get(sa.names[i])
        if j is not None:
            tb[i] = bp.t[0, j]
            sb[i] = bp.s[0, j]
    wv = w[:, None, None]
    t = (1 - wv) * r.t[-1][None] + wv * tb[None]
    s = (1 - wv) * r.s[-1][None] + wv * sb[None]
    rq_a = np.empty((Ba, 4))
    for i in range(Ba):
        rq_a[i] = euler_to_quat(r.r[-1, i], sa.rot_order[i])
    q = slerp(np.broadcast_to(rq_a, (G, Ba, 4)), np.broadcast_to(rq_b, (G, Ba, 4)),
              np.broadcast_to(w[:, None], (G, Ba)))
    rr = np.empty((G, Ba, 3))
    for order in set(sa.rot_order):
        cols = [i for i in range(Ba) if sa.rot_order[i] == order]
        rr[:, cols] = quat_to_euler(q[:, cols], order)
    out = cut(r, r.n_frames - 1, r.n_frames - 1)
    out.t, out.r, out.s = t, rr, s
    for e in out.extras:
        e.values = np.full(G, e.values[-1])
    out.warnings = []
    out.loop = None
    return out


# ---------------------------------------------------------------- クリップの 3D 位置・回転オフセット

def apply_clip_transform(clip: MotionClip, tx: float = 0.0, ty: float = 0.0, tz: float = 0.0,
                         rx: float = 0.0, ry: float = 0.0, rz: float = 0.0, *,
                         root_bone: str | None = None) -> MotionClip:
    """クリップのルート(Hips 等)に 3D 位置オフセット(tx,ty,tz m)と回転(rx,ry,rz °)を適用した写しを返す。

    入力の (tx, ty, tz) は表示座標(Y 上・メートル単位)、(rx, ry, rz) は Pitch/Yaw/Roll(度)。
    フレーム 0 のルートワールド位置をピボットとして回転し、平行移動を加える。
    すべて 0 なら元のクリップをそのまま返す。
    """
    tx, ty, tz, rx, ry, rz = float(tx), float(ty), float(tz), float(rx), float(ry), float(rz)
    if max(abs(tx), abs(ty), abs(tz), abs(rx), abs(ry), abs(rz)) < 1e-12:
        return clip
    out = clip.copy()
    sk = clip.skeleton
    ra = find_root_bone(clip, root_bone)
    if ra < 0:
        return out
    # 表示座標(Y 上、m) → ファイルのワールド座標(unit_scale cm, up_axis)
    inv_scale = 100.0 / float(sk.unit_scale)
    dy_s = ty * (-1.0 if sk.up_sign < 0 else 1.0)
    if sk.up_axis == 1:
        d = np.array([tx, dy_s, tz], dtype=np.float64) * inv_scale
        ax_x, ax_y, ax_z = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
    elif sk.up_axis == 2:
        d = np.array([tx, -tz, dy_s], dtype=np.float64) * inv_scale
        ax_x, ax_y, ax_z = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0])
    else:
        d = np.array([dy_s, -tx, tz], dtype=np.float64) * inv_scale
        ax_x, ax_y, ax_z = np.array([0.0, -1.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
    if sk.up_sign < 0:
        ax_y = -ax_y

    # 回転クォータニオン: Yaw(Y) -> Pitch(X) -> Roll(Z)
    q_off = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    if abs(ry) >= 1e-12:
        q_off = quat_mul(q_off, axis_angle_quat(ax_y, np.radians(ry)))
    if abs(rx) >= 1e-12:
        q_off = quat_mul(q_off, axis_angle_quat(ax_x, np.radians(rx)))
    if abs(rz) >= 1e-12:
        q_off = quat_mul(q_off, axis_angle_quat(ax_z, np.radians(rz)))

    qp, tp = _parent_world(clip, ra)
    pw = quat_rotate(qp, clip.t[:, ra]) + tp
    c = pw[0].copy()
    pw2 = quat_rotate(np.broadcast_to(q_off, qp.shape), pw - c) + c + d
    out.t[:, ra] = quat_rotate(quat_conj(qp), pw2 - tp)
    rq = euler_to_quat(clip.r[:, ra], sk.rot_order[ra])
    g = _g_from_rq(sk, ra, rq)
    qw2 = quat_mul(q_off[None], quat_mul(qp, g))
    rq2 = _rq_from_g(sk, ra, quat_mul(quat_conj(qp), qw2))
    out.r[:, ra] = unroll_euler(quat_to_euler(rq2, sk.rot_order[ra]), sk.rot_order[ra], None)
    for ax in range(3):
        if not out.animated[ra, 0, ax] and np.abs(out.t[:, ra, ax] - sk.rest_t[ra, ax]).max() > _STATIC_TOL[0]:
            out.animated[ra, 0, ax] = True
        if not out.animated[ra, 1, ax] and np.abs(out.r[:, ra, ax] - sk.rest_r[ra, ax]).max() > _STATIC_TOL[1]:
            out.animated[ra, 1, ax] = True
    return out


def apply_clip_transform_curves(clip: MotionClip, xf_curve: np.ndarray, *,
                                root_bone: str | None = None) -> MotionClip:
    """クリップのルートにフレームごとの 3D 位置・回転カーブ [F, 6](tx,ty,tz m / rx,ry,rz °)を適用する。"""
    arr = np.asarray(xf_curve, dtype=np.float64)
    if arr.shape != (clip.n_frames, 6):
        raise ValueError(f"xf_curve の形状が不正です: {arr.shape} (期待: {(clip.n_frames, 6)})")
    if float(np.abs(arr).max()) < 1e-12:
        return clip
    out = clip.copy()
    sk = clip.skeleton
    ra = find_root_bone(clip, root_bone)
    if ra < 0:
        return out
    F = clip.n_frames
    inv_scale = 100.0 / float(sk.unit_scale)
    tx, ty, tz = arr[:, 0], arr[:, 1], arr[:, 2]
    rx, ry, rz = np.radians(arr[:, 3]), np.radians(arr[:, 4]), np.radians(arr[:, 5])
    dy_s = ty * (-1.0 if sk.up_sign < 0 else 1.0)
    if sk.up_axis == 1:
        d = np.stack([tx, dy_s, tz], axis=-1) * inv_scale
        ax_x = np.array([1.0, 0.0, 0.0])
        ax_y = np.array([0.0, 1.0, 0.0])
        ax_z = np.array([0.0, 0.0, 1.0])
    elif sk.up_axis == 2:
        d = np.stack([tx, -tz, dy_s], axis=-1) * inv_scale
        ax_x = np.array([1.0, 0.0, 0.0])
        ax_y = np.array([0.0, 0.0, 1.0])
        ax_z = np.array([0.0, -1.0, 0.0])
    else:
        d = np.stack([dy_s, -tx, tz], axis=-1) * inv_scale
        ax_x = np.array([0.0, -1.0, 0.0])
        ax_y = np.array([1.0, 0.0, 0.0])
        ax_z = np.array([0.0, 0.0, 1.0])
    if sk.up_sign < 0:
        ax_y = -ax_y

    def _batch_axis_quat(axis: np.ndarray, angles: np.ndarray) -> np.ndarray:
        half = 0.5 * angles
        c = np.cos(half)
        s = np.sin(half)
        q = np.empty((F, 4), dtype=np.float64)
        q[:, 0] = c
        q[:, 1] = axis[0] * s
        q[:, 2] = axis[1] * s
        q[:, 3] = axis[2] * s
        return q

    q_off = quat_mul(quat_mul(_batch_axis_quat(ax_y, ry), _batch_axis_quat(ax_x, rx)), _batch_axis_quat(ax_z, rz))

    qp, tp = _parent_world(clip, ra)
    pw = quat_rotate(qp, clip.t[:, ra]) + tp
    c = pw[0].copy()
    pw2 = quat_rotate(q_off, pw - c) + c + d
    out.t[:, ra] = quat_rotate(quat_conj(qp), pw2 - tp)
    rq = euler_to_quat(clip.r[:, ra], sk.rot_order[ra])
    g = _g_from_rq(sk, ra, rq)
    qw2 = quat_mul(q_off, quat_mul(qp, g))
    rq2 = _rq_from_g(sk, ra, quat_mul(quat_conj(qp), qw2))
    out.r[:, ra] = unroll_euler(quat_to_euler(rq2, sk.rot_order[ra]), sk.rot_order[ra], None)
    for ax in range(3):
        if not out.animated[ra, 0, ax] and np.abs(out.t[:, ra, ax] - sk.rest_t[ra, ax]).max() > _STATIC_TOL[0]:
            out.animated[ra, 0, ax] = True
        if not out.animated[ra, 1, ax] and np.abs(out.r[:, ra, ax] - sk.rest_r[ra, ax]).max() > _STATIC_TOL[1]:
            out.animated[ra, 1, ax] = True
    return out


def resample_clip_time(clip: MotionClip, src_frames: np.ndarray) -> MotionClip:
    """素材フレーム位置の配列 src_frames [F_out] (小数可) でクリップを時間リサンプリングする。

    T・S・extras は線形補間、回転はクォータニオン SLERP + オイラー連続化。
    """
    sf = np.asarray(src_frames, dtype=np.float64)
    if sf.ndim != 1 or sf.size == 0:
        raise ValueError("src_frames は 1 次元の空でない配列にしてください")
    n_in = clip.n_frames
    F_out = int(sf.size)
    # 恒等リサンプリングならそのままコピーせず返す
    if F_out == n_in and np.allclose(sf, np.arange(n_in, dtype=np.float64), atol=1e-9):
        return clip
    sf_c = np.clip(sf, 0.0, float(max(0, n_in - 1)))
    i0 = np.floor(sf_c).astype(np.int64)
    i1 = np.minimum(i0 + 1, n_in - 1)
    alpha = (sf_c - i0).astype(np.float64)
    a3 = alpha[:, None, None]

    t = (1.0 - a3) * clip.t[i0] + a3 * clip.t[i1]
    s = (1.0 - a3) * clip.s[i0] + a3 * clip.s[i1]

    sk = clip.skeleton
    B = sk.n_bones
    r = np.empty((F_out, B, 3), dtype=np.float64)
    for order in set(sk.rot_order):
        cols = [i for i in range(B) if sk.rot_order[i] == order]
        q0 = euler_to_quat(clip.r[i0][:, cols], order)
        q1 = euler_to_quat(clip.r[i1][:, cols], order)
        q = slerp(q0, q1, np.broadcast_to(alpha[:, None], (F_out, len(cols))))
        e = quat_to_euler(q, order)
        r[:, cols] = unroll_euler(e, order, None)

    extras = [
        ExtraChannel(e.key, (1.0 - alpha) * e.values[i0] + alpha * e.values[i1], e.curve_id)
        for e in clip.extras
    ]
    return MotionClip(
        skeleton=sk,
        fps=clip.fps,
        t=t,
        r=r,
        s=s,
        animated=clip.animated.copy(),
        curve_ids=clip.curve_ids.copy(),
        extras=extras,
        source_path=clip.source_path,
        root_index=clip.root_index,
        warnings=list(clip.warnings),
        input_paths=list(clip.input_paths),
        loop=None,
    )


def convert_clip_units(clip: MotionClip, target_unit_scale: float) -> MotionClip:
    """クリップの単位系(unit_scale: 1.0=cm, 100.0=m 等)を target_unit_scale へ変換した写しを返す。"""
    target = float(target_unit_scale)
    cur = float(clip.skeleton.unit_scale)
    if target <= 0.0 or cur <= 0.0 or abs(cur - target) <= 1e-9:
        return clip
    factor = cur / target
    sk2 = dataclasses.replace(
        clip.skeleton,
        rest_t=clip.skeleton.rest_t * factor,
        unit_scale=target,
    )
    out = clip.copy()
    out.skeleton = sk2
    out.t = out.t * factor
    return out


def resample_clip_fps(clip: MotionClip, target_fps: float) -> MotionClip:
    """クリップのフレームレートを target_fps へ SLERP リサンプリングした写しを返す。"""
    tfps = float(target_fps)
    cfps = float(clip.fps)
    if tfps <= 0.0 or cfps <= 0.0 or abs(cfps - tfps) <= 1e-6:
        return clip
    if clip.n_frames <= 1:
        out = clip.copy()
        out.fps = tfps
        return out
    dur = (clip.n_frames - 1) / cfps
    n_out = max(2, int(round(dur * tfps)) + 1)
    src_frames = np.linspace(0.0, float(clip.n_frames - 1), n_out, dtype=np.float64)
    out = resample_clip_time(clip, src_frames)
    out.fps = tfps
    return out


def match_clip_to(clip: MotionClip, ref: MotionClip) -> tuple[MotionClip, list[str]]:
    """clip の単位系と FPS を ref に自動変換する。変更がなければ元の clip をそのまま返す。"""
    notes: list[str] = []
    out = clip
    if abs(out.skeleton.unit_scale - ref.skeleton.unit_scale) > 1e-9:
        old_u = out.skeleton.unit_scale
        out = convert_clip_units(out, ref.skeleton.unit_scale)
        notes.append(f"単位を自動変換しました ({old_u:g} → {ref.skeleton.unit_scale:g})")
    if abs(out.fps - ref.fps) > 1e-6:
        old_f = out.fps
        old_n = out.n_frames
        out = resample_clip_fps(out, ref.fps)
        notes.append(f"FPS を自動変換しました ({old_f:g} → {ref.fps:g} fps, {old_n} → {out.n_frames} f)")
    return out, notes


def align_clip_to(a: MotionClip, b: MotionClip, *, blend_frames: int, align: str,
                  root_bone: str | None = None) -> MotionClip:
    """concat の位置合わせだけを実行して b を配置した写しを返す(オフセット加算前の基準位置を作る)。"""
    if align == "none":
        return b
    ra = find_root_bone(a, root_bone)
    rb = b.skeleton.index_map().get(a.skeleton.names[ra], -1) if ra >= 0 else -1
    if ra < 0 or rb < 0:
        return b
    u = a.skeleton.up_vector()
    pwA, QwA = root_world(a, ra)
    pwB, QwB = root_world(b, rb)
    N = int(blend_frames)
    if N > 0:
        m = N // 2
        ka = a.n_frames - N + m
        kb = m
        target_p = pwA[ka]
        target_q = QwA[ka]
    else:
        ka = a.n_frames - 1
        kb = 0
        vA = (pwA[-1] - pwA[-2]) if a.n_frames >= 2 else np.zeros(3)
        vA = vA - np.dot(vA, u) * u
        target_p = pwA[-1] + vA
        target_q = QwA[-1]
    theta = 0.0
    if align == "position+yaw":
        theta, _ = twist_angle(quat_mul(target_q, quat_conj(QwB[kb])), u)
    c = pwB[kb].copy()
    d = target_p - pwB[kb]
    d = d - np.dot(d, u) * u
    return transform_root(b, float(theta), d, c, root_bone=a.skeleton.names[ra])
