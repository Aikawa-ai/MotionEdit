"""1対N 一括つなぎモーション生成(Source A -> Targets B, C, D, ...)のコア処理。Qt に依存しない。

タイムラインの単一すき間生成(sequence._gap_step)と完全に同一の配置・SOMA変換・
GapRequest 構築・端点誤差評価を用いて、1つの元モーション(A)から複数のターゲット
モーション(B, C, D, ...)へのつなぎモーションを順次生成・書き出しする。
"""
from __future__ import annotations

import dataclasses
import math
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np

from ..mb import paths as mbpaths
from . import anim_writer, ops, soma
from . import sequence as sq
from .errors import OutputPathError
from .gen import MAX_VARIATION, GapRequest, GenResult, GenStore, heading_for_variation, tokens_for_gap
from .motion import MotionClip, is_motion_path, load_clip
from .rotation import unroll_euler
from .soma import SomaRef

OUTPUT_MODES: tuple[str, ...] = ("transition_only", "with_anchors", "full_concat")
OUTPUT_EXTS: tuple[str, ...] = (".fbx", ".bvh")
ANCHOR_SRC_FRAMES: int = 4

_INVALID_FNAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_WINDOWS_RESERVED_NAMES = frozenset({
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
})


@dataclass(frozen=True)
class BatchTarget:
    """一括つなぎ生成のターゲット1件(到達先モーション B)。"""
    path: str
    entry_frame: int = 0
    out_name: str = ""


@dataclass(frozen=True)
class BatchConfig:
    """1対N 一括つなぎ生成の設定(不変)。"""
    src_path: str
    targets: tuple[BatchTarget, ...]
    out_dir: str
    src_exit_frame: int | None = None
    gap: int = 24
    align: str = "position"
    gap_targets: int = 4
    gap_travel: float = 1.0
    gap_variation: int = 0
    output_mode: str = "transition_only"
    output_ext: str = ".fbx"
    name_template: str = "{src}_to_{dst}"
    overwrite: bool = False
    root_bone: str | None = None
    easing: str = "smoothstep"
    hip_height: bool = True
    auto_retarget: bool = True


@dataclass
class PreparedTransition:
    """1件分の生成前データ(切り出し・単位/FPS一致・ルート配置・GapRequest)。"""
    target: BatchTarget
    src_clip: MotionClip
    dst_aligned_clip: MotionClip
    request: GapRequest
    pinfo: dict
    out_path: str
    k_targets: int
    warnings: list[str] = field(default_factory=list)


@dataclass
class BatchItemResult:
    """ターゲット1件ごとの実行結果。status: 'done' | 'error' | 'cancelled'。"""
    target: BatchTarget
    status: str
    out_path: str = ""
    message: str = ""
    n_frames: int = 0
    endpoint_mm: float = 0.0
    endpoint_deg: float = 0.0


# ---------------------------------------------------------------- 補助

def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _norm_path(p: str) -> str:
    return os.path.normcase(os.path.abspath(p))


def _same_path(a: str, b: str) -> bool:
    try:
        if os.path.exists(a) and os.path.exists(b) and os.path.samefile(a, b):
            return True
    except OSError:
        pass
    return _norm_path(a) == _norm_path(b)


def _slice_clip(clip: MotionClip, idx) -> MotionClip:
    idx = list(idx)
    return dataclasses.replace(clip, t=clip.t[idx], r=clip.r[idx], s=clip.s[idx], extras=[])


def _check_not_inside_mb(path: str, *, mb_root: str | None = None) -> None:
    roots: list[str] = []
    if mb_root:
        roots.append(os.path.abspath(mb_root))
    env_root = mbpaths.mb_root()
    if env_root:
        roots.append(env_root)
    for r in roots:
        if mbpaths.is_inside(path, r):
            raise ValueError(f"出力先を MotionBricks のフォルダ内に指定することはできません: {path}")


def _strip_motion_ext(name: str) -> str:
    stem, ext = os.path.splitext(name)
    if ext.lower() in OUTPUT_EXTS:
        return stem
    return name


def sanitize_filename(name: str) -> str:
    """ファイル名(拡張子なし)から OS 禁止文字・末尾ドット・予約名を安全化する。"""
    s = _INVALID_FNAME_RE.sub("_", str(name))
    s = s.strip().rstrip(". ")
    if not s or s in (".", ".."):
        return "transition"
    head = s.split(".", 1)[0]
    if head.upper() in _WINDOWS_RESERVED_NAMES:
        s = f"{head}_{s[len(head):]}"
    return s


# ---------------------------------------------------------------- 検証・出力パス解決

def validate_config(cfg: BatchConfig, *, mb_root: str | None = None) -> None:
    """BatchConfig の妥当性を検証する。不正な場合は ValueError を送出する。"""
    if not isinstance(cfg, BatchConfig):
        raise ValueError("BatchConfig を指定してください")
    if not isinstance(cfg.src_path, str) or not cfg.src_path.strip():
        raise ValueError("元モーション(A)のパスを指定してください")
    if not is_motion_path(cfg.src_path):
        raise ValueError(f"元モーション(A)の拡張子は .fbx または .bvh にしてください: {os.path.basename(cfg.src_path)}")
    if not isinstance(cfg.targets, (tuple, list)) or len(cfg.targets) == 0:
        raise ValueError("ターゲットモーションを 1 つ以上指定してください")
    for idx, tgt in enumerate(cfg.targets):
        if not isinstance(tgt, BatchTarget):
            raise ValueError(f"ターゲット {idx + 1} が BatchTarget ではありません")
        if not isinstance(tgt.path, str) or not tgt.path.strip():
            raise ValueError(f"ターゲット {idx + 1} のパスが空です")
        if not is_motion_path(tgt.path):
            raise ValueError(
                f"ターゲット {idx + 1} の拡張子は .fbx または .bvh にしてください: {os.path.basename(tgt.path)}"
            )
        if not _is_int(tgt.entry_frame) or tgt.entry_frame < 0:
            raise ValueError(f"ターゲット {idx + 1} の開始フレームは 0 以上の整数にしてください: {tgt.entry_frame!r}")
    if cfg.src_exit_frame is not None:
        if not _is_int(cfg.src_exit_frame) or cfg.src_exit_frame < 0:
            raise ValueError(f"元モーション(A)の終了フレームは 0 以上の整数にしてください: {cfg.src_exit_frame!r}")
    if not _is_int(cfg.gap) or cfg.gap not in sq.GAP_FRAMES:
        raise ValueError(f"すき間の長さ {cfg.gap!r} は不正です({sq.GAP_FRAMES[0]}〜{sq.GAP_FRAMES[-1]} の 4 刻み)")
    if cfg.align not in ops.ALIGN_MODES:
        raise ValueError(f"位置合わせ {cfg.align!r} は不正です({' / '.join(ops.ALIGN_MODES)})")
    if not (_is_int(cfg.gap_targets) and 1 <= cfg.gap_targets <= 4):
        raise ValueError(f"target の枚数は 1〜4 の整数にしてください: {cfg.gap_targets!r}")
    if (isinstance(cfg.gap_travel, bool)
            or not isinstance(cfg.gap_travel, (int, float))
            or not math.isfinite(float(cfg.gap_travel))
            or not (0.0 <= float(cfg.gap_travel) <= 3.0)):
        raise ValueError(f"移動量の倍率は 0.0〜3.0 の数値にしてください: {cfg.gap_travel!r}")
    if not (_is_int(cfg.gap_variation) and 0 <= cfg.gap_variation <= MAX_VARIATION):
        raise ValueError(f"変化の番号は 0〜{MAX_VARIATION} の整数にしてください: {cfg.gap_variation!r}")
    if cfg.output_mode not in OUTPUT_MODES:
        raise ValueError(f"出力モード {cfg.output_mode!r} は不正です({' / '.join(OUTPUT_MODES)})")
    if not isinstance(cfg.output_ext, str) or cfg.output_ext.lower() not in OUTPUT_EXTS:
        raise ValueError(f"出力拡張子 {cfg.output_ext!r} は .fbx または .bvh にしてください")
    if os.path.splitext(cfg.src_path)[1].lower() == ".bvh" and cfg.output_ext.lower() == ".fbx":
        raise ValueError(
            "元モーション(A)が BVH の場合、出力形式は .bvh を指定してください"
            "(BVH 基準での .fbx 書き出しはできません)"
        )
    if cfg.easing not in sq.EASINGS:
        raise ValueError(f"補間 {cfg.easing!r} は不正です({' / '.join(sq.EASINGS)})")
    if not isinstance(cfg.name_template, str):
        raise ValueError("ファイル名テンプレートは文字列で指定してください")
    if cfg.name_template.strip():
        try:
            cfg.name_template.format(
                src="src", dst="dst", gap=cfg.gap, mode=cfg.output_mode, var=cfg.gap_variation, entry=0
            )
        except (KeyError, ValueError, IndexError) as exc:
            raise ValueError(f"ファイル名テンプレートが不正です: {exc}") from exc
    if not isinstance(cfg.out_dir, str) or not cfg.out_dir.strip():
        raise ValueError("出力先フォルダを指定してください")
    if os.path.exists(cfg.out_dir) and not os.path.isdir(cfg.out_dir):
        raise ValueError(f"出力先がフォルダではありません: {cfg.out_dir}")
    _check_not_inside_mb(cfg.out_dir, mb_root=mb_root)


def resolve_output_path(cfg: BatchConfig, target: BatchTarget, used_paths: set[str]) -> str:
    """ターゲットの出力ファイルパスを決定する。

    - ファイル名をサニタイズする
    - used_paths との衝突および全入力ファイル(src_path / targets)との一致を連番(_2, _3, ...)で回避する
    - 決定した正規化パスを used_paths に登録し、絶対パスを返す
    """
    if not isinstance(cfg.out_dir, str) or not cfg.out_dir.strip():
        raise ValueError("出力先フォルダを指定してください")
    ext = cfg.output_ext.lower()
    if ext not in OUTPUT_EXTS:
        raise ValueError(f"出力拡張子 {cfg.output_ext!r} は .fbx または .bvh にしてください")

    src_stem = os.path.splitext(os.path.basename(cfg.src_path))[0] or "src"
    dst_stem = os.path.splitext(os.path.basename(target.path))[0] or "dst"
    raw_override = target.out_name.strip()
    if raw_override:
        raw_stem = _strip_motion_ext(raw_override)
    else:
        tmpl = cfg.name_template.strip() or "{src}_to_{dst}"
        try:
            raw_stem = tmpl.format(
                src=src_stem,
                dst=dst_stem,
                gap=cfg.gap,
                mode=cfg.output_mode,
                var=cfg.gap_variation,
                entry=target.entry_frame,
            )
        except (KeyError, ValueError, IndexError) as exc:
            raise ValueError(f"ファイル名テンプレートが不正です: {exc}") from exc
        raw_stem = _strip_motion_ext(raw_stem)

    stem = sanitize_filename(raw_stem)
    out_dir_abs = os.path.abspath(cfg.out_dir)

    all_inputs: list[str] = []
    if cfg.src_path:
        all_inputs.append(cfg.src_path)
    for t in cfg.targets:
        if t.path:
            all_inputs.append(t.path)
    if target.path:
        all_inputs.append(target.path)

    used_norm = {_norm_path(p) for p in used_paths}

    n = 1
    while True:
        fname = f"{stem}{ext}" if n == 1 else f"{stem}_{n}{ext}"
        cand = os.path.abspath(os.path.join(out_dir_abs, fname))
        cand_norm = _norm_path(cand)
        if cand_norm not in used_norm and not any(_same_path(cand, inp) for inp in all_inputs):
            used_paths.add(cand_norm)
            return cand
        n += 1


# ---------------------------------------------------------------- 端点誤差・準備・仕上げ

def endpoint_error(poses: np.ndarray, req: GapRequest, soma_ref: SomaRef) -> tuple[float, float]:
    """生成結果の端点誤差 (最大ワールド位置誤差 mm, 最大回転誤差 度)。sequence._endpoint_error と同式。"""
    V = int(poses.shape[0])
    a = np.stack([poses[0], poses[V - 1]])
    b = np.stack([req.context[3], req.target[0]])
    pa, Ra = soma.soma_world(a, soma_ref.parents)
    pb, Rb = soma.soma_world(b, soma_ref.parents)
    dpos_m = float(np.abs(pa - pb).max())
    ch = np.linalg.norm(Ra - Rb, axis=(-2, -1)) / (2.0 * np.sqrt(2.0))
    dang_deg = float(np.degrees(2.0 * np.arcsin(np.clip(ch, 0.0, 1.0))).max())
    return dpos_m * 1000.0, dang_deg


def needs_soma_retarget(clip: MotionClip, soma_ref: SomaRef | None = None) -> bool:
    """FBX クリップが非 SOMA 骨格のため MotionBricks による SOMA リターゲットを必要とするか判定する。

    FPS の違いだけ(骨格自体は SOMA 互換)の場合は False を返す(リサンプリングのみで対応可能)。
    """
    if os.path.splitext(clip.source_path)[1].lower() != ".fbx":
        return False
    probe = clip
    if abs(float(clip.fps) - soma.SOMA_FPS) > 1e-6:
        probe = dataclasses.replace(clip, fps=soma.SOMA_FPS)
    if soma_ref is not None:
        return soma.soma_check(probe, soma_ref) is not None
    return soma.soma_precheck(probe) is not None


def _ensure_soma_fps(clip: MotionClip) -> tuple[MotionClip, list[str]]:
    """生成モデルに合わせて 30 fps 以外のクリップを自動リサンプリングする。"""
    if abs(float(clip.fps) - soma.SOMA_FPS) <= 1e-6:
        return clip, []
    old_f, old_n = clip.fps, clip.n_frames
    out = ops.resample_clip_fps(clip, soma.SOMA_FPS)
    return out, [f"FPS を生成用 30 fps へ自動変換しました ({old_f:g} → {soma.SOMA_FPS:g} fps, {old_n} → {out.n_frames} f)"]


def prepare_transition(
    src_clip: MotionClip,
    dst_clip: MotionClip,
    cfg: BatchConfig,
    target: BatchTarget,
    soma_ref: SomaRef,
    *,
    out_path: str,
) -> PreparedTransition:
    """元クリップ A とターゲットクリップ B から MotionBricks 用の GapRequest を構築する。

    - A を 0..src_exit_frame で切り出し、B を target.entry_frame..末尾 で切り出す
    - B の単位系・FPS を A に自動一致させる(ops.match_clip_to)
    - A・B ともに SOMA 互換チェックを行う(soma.soma_check; W_rest == I の SOMA BVH も対応)
    - sequence._gap_step と完全に同一の式で ops.gap_placement / ops.transform_root / GapRequest を構築する
    """
    if soma_ref is None:
        raise ValueError(sq.NO_REF_REASON)
    if not _is_int(cfg.gap) or cfg.gap not in sq.GAP_FRAMES:
        raise ValueError(f"すき間の長さ {cfg.gap!r} は不正です({sq.GAP_FRAMES[0]}〜{sq.GAP_FRAMES[-1]} の 4 刻み)")
    if cfg.align not in ops.ALIGN_MODES:
        raise ValueError(f"位置合わせ {cfg.align!r} は不正です({' / '.join(ops.ALIGN_MODES)})")
    if not (_is_int(cfg.gap_targets) and 1 <= cfg.gap_targets <= 4):
        raise ValueError(f"target の枚数は 1〜4 の整数にしてください: {cfg.gap_targets!r}")
    if not (_is_int(cfg.gap_variation) and 0 <= cfg.gap_variation <= MAX_VARIATION):
        raise ValueError(f"変化の番号は 0〜{MAX_VARIATION} の整数にしてください: {cfg.gap_variation!r}")

    exit_f = src_clip.n_frames - 1 if cfg.src_exit_frame is None else int(cfg.src_exit_frame)
    if not (0 <= exit_f <= src_clip.n_frames - 1):
        raise ValueError(
            f"元モーション(A)の終了フレーム {exit_f} は範囲外です(0〜{src_clip.n_frames - 1})"
        )
    entry_f = int(target.entry_frame)
    if not (0 <= entry_f <= dst_clip.n_frames - 1):
        raise ValueError(
            f"ターゲット({os.path.basename(target.path)})の開始フレーム {entry_f} は範囲外です"
            f"(0〜{dst_clip.n_frames - 1})"
        )

    src_cut = ops.cut(src_clip, 0, exit_f)
    src_cut, src_fps_notes = _ensure_soma_fps(src_cut)
    dst_cut = ops.cut(dst_clip, entry_f, dst_clip.n_frames - 1)
    dst_matched, conv_notes = ops.match_clip_to(dst_cut, src_cut)
    conv_notes = list(src_fps_notes) + list(conv_notes)

    err_src = soma.soma_check(src_cut, soma_ref)
    if err_src:
        raise ValueError(f"元モーション(A)は SOMA 骨格ではありません: {err_src}")
    err_dst = soma.soma_check(dst_matched, soma_ref)
    if err_dst:
        raise ValueError(f"ターゲット({os.path.basename(target.path)})は SOMA 骨格ではありません: {err_dst}")

    G = int(cfg.gap)
    n_src = src_cut.n_frames
    kT = max(1, min(int(cfg.gap_targets), dst_matched.n_frames))
    tail = _slice_clip(src_cut, range(max(0, n_src - 4), n_src))
    dst_head = _slice_clip(dst_matched, range(kT))
    theta, d, c, pinfo = ops.gap_placement(
        tail,
        dst_head,
        gap=G,
        align=cfg.align,
        targets=kT,
        travel=float(cfg.gap_travel),
        root_bone=cfg.root_bone,
    )
    dst_aligned = ops.transform_root(dst_matched, theta, d, c, root_bone=cfg.root_bone)

    ctx_idx = [max(0, n_src - 4 + i) for i in range(4)]
    req = GapRequest.make(
        soma.fbx_to_soma(src_cut, soma_ref, frames=ctx_idx),
        soma.fbx_to_soma(dst_aligned, soma_ref, frames=range(kT)),
        tokens_for_gap(G),
        heading_for_variation(int(cfg.gap_variation)),
        soma_ref.model,
        soma_ref.names,
    )

    return PreparedTransition(
        target=target,
        src_clip=src_cut,
        dst_aligned_clip=dst_aligned,
        request=req,
        pinfo=dict(pinfo),
        out_path=os.path.abspath(out_path),
        k_targets=kT,
        warnings=list(conv_notes),
    )


def _compat_dst_for_concat(
    src_clip: MotionClip,
    dst_clip: MotionClip,
    soma_ref: SomaRef,
    root_bone: str | None,
) -> MotionClip:
    """src_clip と dst_clip でローカルボーン軸(例: FBX vs BVH)が異なる場合、SOMA 経由で src 骨格へ変換する。"""
    o_src = soma._map(src_clip, soma_ref).O
    o_dst = soma._map(dst_clip, soma_ref).O
    if np.allclose(o_src, o_dst, atol=1e-4):
        try:
            ops.check_compatible(src_clip, dst_clip, root_bone)
            return dst_clip
        except Exception:  # noqa: BLE001
            pass
    retargeted = soma.soma_to_clip(soma.fbx_to_soma(dst_clip, soma_ref), src_clip, soma_ref)
    retargeted.input_paths = list(dict.fromkeys(list(dst_clip.input_paths)))
    return retargeted


def _unroll_clip_rotations(clip: MotionClip, prev_r: np.ndarray | None) -> None:
    sk = clip.skeleton
    B = sk.n_bones
    for order in set(sk.rot_order):
        cols = [i for i in range(B) if sk.rot_order[i] == order]
        prev = None if prev_r is None else prev_r[cols]
        clip.r[:, cols] = unroll_euler(clip.r[:, cols], order, prev)


def finalize_transition(
    prep: PreparedTransition,
    gen_result: GenResult,
    cfg: BatchConfig,
    soma_ref: SomaRef,
    *,
    save: bool = True,
    mb_root: str | None = None,
) -> tuple[MotionClip, float, float]:
    """生成結果を MotionClip へ組み立て、cfg.output_mode に応じて書き出す。

    戻り値: (組み立て済み MotionClip, endpoint_mm, endpoint_deg)
    """
    if soma_ref is None:
        raise ValueError(sq.NO_REF_REASON)
    if cfg.output_mode not in OUTPUT_MODES:
        raise ValueError(f"出力モード {cfg.output_mode!r} は不正です({' / '.join(OUTPUT_MODES)})")

    poses = np.asarray(gen_result.poses, dtype=np.float32)
    expected_shape = (prep.request.frames, soma_ref.n_joints, 7)
    if poses.shape != expected_shape:
        raise ValueError(f"生成結果の形状 {poses.shape} が期待 {expected_shape} と一致しません")
    if not np.isfinite(poses).all():
        raise ValueError("生成結果に非有限値(NaN/Inf)が含まれています")

    endpoint_mm, endpoint_deg = endpoint_error(poses, prep.request, soma_ref)
    prep.pinfo["endpoint_mm"] = endpoint_mm
    prep.pinfo["endpoint_deg"] = endpoint_deg

    warns = list(prep.warnings)
    if endpoint_mm > sq.ENDPOINT_TOL_M * 1000.0 or endpoint_deg > sq.ENDPOINT_TOL_DEG:
        warns.append(f"生成結果の端点が入力と合っていません(最大 {endpoint_mm:.2f} mm / {endpoint_deg:.2f}°)")

    V = poses.shape[0]
    bridge = soma.soma_to_clip(poses[1:V - 1], prep.src_clip, soma_ref)

    if cfg.output_mode == "transition_only":
        _unroll_clip_rotations(bridge, prep.src_clip.r[-1])
        out_clip = bridge
    elif cfg.output_mode == "with_anchors":
        src_start = max(0, prep.src_clip.n_frames - ANCHOR_SRC_FRAMES)
        src_anchor = ops.cut(prep.src_clip, src_start, prep.src_clip.n_frames - 1)
        dst_anchor = ops.cut(prep.dst_aligned_clip, 0, prep.k_targets - 1)
        dst_anchor = _compat_dst_for_concat(prep.src_clip, dst_anchor, soma_ref, cfg.root_bone)
        got = ops.concat(
            src_anchor,
            bridge,
            blend_frames=0,
            align="none",
            easing=cfg.easing,
            root_bone=cfg.root_bone,
            hip_height=False,
        )
        out_clip = ops.concat(
            got,
            dst_anchor,
            blend_frames=0,
            align="none",
            easing=cfg.easing,
            root_bone=cfg.root_bone,
            hip_height=False,
        )
    else:  # "full_concat"
        dst_full = _compat_dst_for_concat(prep.src_clip, prep.dst_aligned_clip, soma_ref, cfg.root_bone)
        got = ops.concat(
            prep.src_clip,
            bridge,
            blend_frames=0,
            align="none",
            easing=cfg.easing,
            root_bone=cfg.root_bone,
            hip_height=False,
        )
        out_clip = ops.concat(
            got,
            dst_full,
            blend_frames=0,
            align="none",
            easing=cfg.easing,
            root_bone=cfg.root_bone,
            hip_height=False,
        )

    # 入力ファイルの上書き防止のため、全出力モードで入力パスを確実に保持する
    protected = [
        os.path.abspath(p)
        for p in (
            list(out_clip.input_paths)
            + list(prep.src_clip.input_paths)
            + list(prep.dst_aligned_clip.input_paths)
            + [cfg.src_path, prep.target.path]
            + [t.path for t in cfg.targets]
        )
        if p
    ]
    out_clip.input_paths = list(dict.fromkeys(protected))
    out_clip.warnings = list(dict.fromkeys(list(out_clip.warnings) + warns))

    if save:
        _check_not_inside_mb(prep.out_path, mb_root=mb_root)
        out_parent = os.path.dirname(os.path.abspath(prep.out_path))
        if os.path.exists(out_parent) and not os.path.isdir(out_parent):
            raise OutputPathError(f"出力先がフォルダではありません: {out_parent}")
        os.makedirs(out_parent, exist_ok=True)
        save_warns = anim_writer.save_clip(out_clip, prep.out_path, overwrite=cfg.overwrite)
        if save_warns:
            out_clip.warnings = list(dict.fromkeys(list(out_clip.warnings) + list(save_warns)))

    return out_clip, endpoint_mm, endpoint_deg


# ---------------------------------------------------------------- 同期一括実行

def _lookup_clip(
    path: str,
    media_cache: Mapping[str, MotionClip] | None,
    local_cache: dict[str, MotionClip],
) -> MotionClip:
    nk = _norm_path(path)
    if nk in local_cache:
        return local_cache[nk]
    if media_cache is not None:
        for cand in (path, os.path.abspath(path), nk):
            hit = media_cache.get(cand)
            if hit is not None:
                local_cache[nk] = hit
                return hit
        for k, v in media_cache.items():
            if _norm_path(k) == nk:
                local_cache[nk] = v
                return v
    clip = load_clip(path)
    local_cache[nk] = clip
    return clip


def _invoke_generator(generator, req: GapRequest) -> GenResult:
    if hasattr(generator, "generate") and callable(generator.generate):
        return generator.generate(req)
    return generator(req)


def run_batch(
    cfg: BatchConfig,
    generator,
    soma_ref: SomaRef,
    *,
    media_cache: Mapping[str, MotionClip] | None = None,
    gens: GenStore | None = None,
    on_progress: Callable[[int, int, BatchItemResult], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    mb_root: str | None = None,
    retarget_fn: Callable[[str], str] | None = None,
) -> list[BatchItemResult]:
    """1対N 一括つなぎ生成を同期実行する(CLI・単体テスト向け)。

    個々のターゲットのエラーは他のターゲットを中断せず status='error' として記録し続行する。
    cfg.auto_retarget が True の場合、非 SOMA 骨格の FBX は自動で SOMA 変換してから生成する。
    """
    validate_config(cfg, mb_root=mb_root)
    if soma_ref is None:
        raise ValueError(sq.NO_REF_REASON)

    def _do_retarget(raw_path: str) -> str:
        if retarget_fn is not None:
            return retarget_fn(raw_path)
        from ..mb.retarget import retarget_fbx_to_soma
        return retarget_fbx_to_soma(raw_path, root=mb_root)

    local_cache: dict[str, MotionClip] = {}
    retarget_cache: dict[str, MotionClip] = {}

    def _load_or_retarget(raw_path: str) -> MotionClip:
        nk = _norm_path(raw_path)
        if nk in retarget_cache:
            return retarget_cache[nk]
        clip = _lookup_clip(raw_path, media_cache, local_cache)
        if cfg.auto_retarget and needs_soma_retarget(clip, soma_ref):
            converted_path = _do_retarget(raw_path)
            clip = _lookup_clip(converted_path, media_cache, local_cache)
            retarget_cache[nk] = clip
        return clip

    src_raw = _lookup_clip(cfg.src_path, media_cache, local_cache)
    src_raw_n = src_raw.n_frames
    src_clip = _load_or_retarget(cfg.src_path)
    if cfg.src_exit_frame is None:
        exit_f = src_clip.n_frames - 1
    elif src_clip is not src_raw and src_raw_n > 1 and src_clip.n_frames != src_raw_n:
        # リターゲットでフレーム数(FPS等)が変わった場合は相対位置を保つ
        ratio = max(0.0, min(1.0, float(cfg.src_exit_frame) / float(src_raw_n - 1)))
        exit_f = int(round(ratio * (src_clip.n_frames - 1)))
    else:
        exit_f = int(cfg.src_exit_frame)
    if not (0 <= exit_f <= src_clip.n_frames - 1):
        raise ValueError(
            f"元モーション(A)の終了フレーム {exit_f} は範囲外です(0〜{src_clip.n_frames - 1})"
        )
    eff_cfg = dataclasses.replace(cfg, src_exit_frame=exit_f)
    src_cut, _ = _ensure_soma_fps(ops.cut(src_clip, 0, exit_f))
    src_err = soma.soma_check(src_cut, soma_ref)
    if src_err:
        raise ValueError(f"元モーション(A)は SOMA 骨格ではありません: {src_err}")

    used_paths: set[str] = set()
    results: list[BatchItemResult] = []
    total = len(cfg.targets)
    cancelled = False

    for idx, target in enumerate(cfg.targets):
        if cancelled or (cancel_check is not None and cancel_check()):
            cancelled = True
            item = BatchItemResult(target=target, status="cancelled", message="中止されました")
            results.append(item)
            if on_progress is not None:
                on_progress(idx, total, item)
            continue

        out_path = ""
        try:
            out_path = resolve_output_path(eff_cfg, target, used_paths)
            dst_raw = _lookup_clip(target.path, media_cache, local_cache)
            dst_clip = _load_or_retarget(target.path)
            eff_target = target
            if dst_clip is not dst_raw and dst_raw.n_frames > 1 and dst_clip.n_frames != dst_raw.n_frames:
                ratio = max(0.0, min(1.0, float(target.entry_frame) / float(dst_raw.n_frames - 1)))
                eff_target = dataclasses.replace(target, entry_frame=int(round(ratio * (dst_clip.n_frames - 1))))
            prep = prepare_transition(src_clip, dst_clip, eff_cfg, eff_target, soma_ref, out_path=out_path)

            gen_res = gens.find(prep.request) if gens is not None else None
            if gen_res is None:
                gen_res = _invoke_generator(generator, prep.request)
                if gens is not None:
                    gens.put(gen_res)

            if cancel_check is not None and cancel_check():
                cancelled = True
                item = BatchItemResult(
                    target=target,
                    status="cancelled",
                    out_path=out_path,
                    message="中止されました",
                )
            else:
                out_clip, ep_mm, ep_deg = finalize_transition(
                    prep, gen_res, cfg, soma_ref, save=True, mb_root=mb_root
                )
                msg = "; ".join(out_clip.warnings) if out_clip.warnings else ""
                item = BatchItemResult(
                    target=target,
                    status="done",
                    out_path=out_path,
                    message=msg,
                    n_frames=out_clip.n_frames,
                    endpoint_mm=ep_mm,
                    endpoint_deg=ep_deg,
                )
        except Exception as exc:  # noqa: BLE001
            item = BatchItemResult(
                target=target,
                status="error",
                out_path=out_path,
                message=str(exc),
            )

        results.append(item)
        if on_progress is not None:
            on_progress(idx, total, item)

    return results
