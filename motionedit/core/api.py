"""ファイル単位の高水準関数(GUI と CLI が呼ぶ)。設計書 §5.3。"""
from __future__ import annotations

import os

from . import fbx_binary
from .anim_writer import check_output_path, save_clip as _save_clip
from .fbx_scene import Scene
from .motion import MotionClip, find_root_bone, load_clip
from .ops import concat_many, cut, make_loop

__all__ = ["inspect_file", "load_clip", "save_clip", "cut_file", "concat_files", "loop_file"]

_AXIS_NAME = "XYZ"


def inspect_file(path: str) -> dict:
    """版・Creator・軸・fps・フレーム数・ボーン・警告を返す。"""
    doc = fbx_binary.read(path)
    sc = Scene(doc)
    from .motion import clip_from_document
    clip = clip_from_document(doc, path)
    sk = clip.skeleton
    bones = []
    for i in range(sk.n_bones):
        p = int(sk.parents[i])
        bones.append({
            "name": sk.names[i], "kind": sk.kinds[i], "parent": sk.names[p] if p >= 0 else None,
            "t": bool(clip.animated[i, 0].any()), "r": bool(clip.animated[i, 1].any()),
            "s": bool(clip.animated[i, 2].any()), "rotation_order": sk.rot_order[i],
        })
    sign = lambda s: "+" if s >= 0 else "-"
    return {
        "path": os.path.abspath(path),
        "version": doc.version,
        "creator": sc.creator(),
        "footer_style": doc.foot_style,
        "up_axis": f"{sign(sk.up_sign)}{_AXIS_NAME[sk.up_axis]}",
        "front_axis": f"{sign(sk.front_sign)}{_AXIS_NAME[sk.front_axis]}",
        "unit_scale": sk.unit_scale,
        "fps": clip.fps,
        "frames": clip.n_frames,
        "duration": clip.duration,
        "root_bone": sk.names[clip.root_index] if clip.root_index >= 0 else None,
        "n_models": sk.n_bones,
        "n_limb_nodes": len(sk.limb_indices()),
        "n_curves": int(clip.animated.sum()) + len(clip.extras),
        "n_extra_channels": len(clip.extras),
        "bones": bones,
        "warnings": list(clip.warnings),
    }


def save_clip(clip: MotionClip, dst: str, *, overwrite: bool = False, rename_takes: bool = True) -> list[str]:
    """clip.source_path を基準に dst へ書く。書き込み中の警告を返す。"""
    return _save_clip(clip, dst, overwrite=overwrite, rename_takes=rename_takes)


def _result(out: MotionClip, dst: str, extra_warnings: list[str]) -> dict:
    return {"frames": out.n_frames, "fps": out.fps, "warnings": list(out.warnings) + extra_warnings,
            "output": os.path.abspath(dst), "loop": out.loop}


def cut_file(src: str, dst: str, start: int, end: int, *, overwrite: bool = False,
             rename_takes: bool = True) -> dict:
    check_output_path(dst, [src], overwrite)
    clip = load_clip(src)
    out = cut(clip, start, end)
    w = save_clip(out, dst, overwrite=overwrite, rename_takes=rename_takes)
    return _result(out, dst, w)


def _parse_range(clip: MotionClip, rng) -> MotionClip:
    if rng is None:
        return clip
    s, e = rng
    s = 0 if s is None else int(s)
    e = clip.n_frames - 1 if e is None else int(e)
    return cut(clip, s, e)


def concat_files(srcs: list[str], dst: str, *,
                 ranges: list[tuple[int | None, int | None] | None] | None = None,
                 blend_frames: int | list[int] = 0,
                 align: str | list[str] = "position",
                 easing: str = "smoothstep",
                 root_bone: str | None = None,
                 overwrite: bool = False,
                 hip_height: bool = True,
                 loop: int | None = None,
                 loop_root: str = "inplace",
                 rename_takes: bool = True) -> dict:
    """戻り値: {'frames': F, 'fps': fps, 'warnings': [...], 'output': dst, 'loop': dict | None}

    順序は 各クリップの切り出し → 連結(concat_many)→ ループ化(loop が None でなければ)。
    """
    if len(srcs) < 1:
        raise ValueError("入力ファイルがありません")
    check_output_path(dst, list(srcs), overwrite)
    if ranges is not None and len(ranges) != len(srcs):
        raise ValueError(f"切り出し範囲の数 {len(ranges)} が入力の数 {len(srcs)} と合いません")
    clips = []
    for k, p in enumerate(srcs):
        c = load_clip(p)
        clips.append(_parse_range(c, ranges[k] if ranges else None))
    if root_bone is not None:
        find_root_bone(clips[0], root_bone)  # 名前の検査
    out = concat_many(clips, blend_frames=blend_frames, align=align, easing=easing, root_bone=root_bone,
                      hip_height=hip_height)
    if loop is not None:
        out = make_loop(out, blend_frames=loop, root=loop_root, easing=easing, root_bone=root_bone)
    w = save_clip(out, dst, overwrite=overwrite, rename_takes=rename_takes)
    return _result(out, dst, w)


def loop_file(src: str, dst: str, *, blend_frames: int, root: str = "inplace",
              start: int | None = None, end: int | None = None, easing: str = "smoothstep",
              root_bone: str | None = None, overwrite: bool = False, rename_takes: bool = True) -> dict:
    """切り出してからループ化する(concat_files([src], loop=…) と同じ)。"""
    return concat_files([src], dst, ranges=[(start, end)], loop=blend_frames, loop_root=root, easing=easing,
                        root_bone=root_bone, overwrite=overwrite, rename_takes=rename_takes)
