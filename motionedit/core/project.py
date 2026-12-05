"""プロジェクトファイル(.meproj)の保存と読み込み(docs/design_timeline.md §8)。Qt に依存しない。

- UTF-8 の JSON(字下げ 1)。生成結果は隣のフォルダ `<ファイル名>.gen\\<key の先頭 16 桁>.npz`。
- 書き込みは一時ファイル → os.replace(途中で落ちても元のファイルが残る)。
- 素材のパスは絶対パスと、プロジェクトからの相対パスの両方を持つ。読むときは相対 → 絶対 → 同じ名前の順に探す。
- 生成結果が有効かどうかは保存内容ではなく、今の入力と照合して決める(GenStore.find)。
"""
from __future__ import annotations

import dataclasses
import datetime
import hashlib
import json
import os
from dataclasses import dataclass, field

from .. import __version__
from .gen import GenResult, GenStore
from .keyframes import TimeKey, TransformKey
from .sequence import AudioClipSpec, Junction, Seg, SeqSpec, validate

FORMAT = "motionedit-project"
VERSION = 1
EXT = ".meproj"


class ProjectError(Exception):
    pass


@dataclass
class ProjectData:
    path: str
    spec: SeqSpec                       # 素材のパスは解決前(保存されていた絶対パス)
    media: list[dict]                   # 保存されていた素材の記録
    seg_media: list[str]                # segs と同じ並びの素材 id
    gens: GenStore
    rename_takes: bool = True
    view: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def gen_dir(project_path: str) -> str:
    return project_path + ".gen"


def _sha1(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _rel(path: str, base: str) -> str | None:
    try:
        return os.path.relpath(path, base).replace("\\", "/")
    except ValueError:      # ドライブが違う
        return None


def _now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def save_project(path: str, spec: SeqSpec, *, gens: GenStore | None = None, rename_takes: bool = True,
                 view: dict | None = None, frames: dict[str, tuple[int, float]] | None = None,
                 gen_used: dict[int, GenResult] | None = None) -> None:
    """spec を path に保存する。frames: 素材のパス → (フレーム数, fps)。gen_used: つなぎ目 → 今使っている結果。"""
    path = os.path.abspath(path)
    if path.lower().endswith(".fbx"):
        raise ProjectError("プロジェクトは .fbx には保存できません")
    validate(spec)
    base = os.path.dirname(path)
    ids: dict[str, str] = {}
    media = []
    for s in spec.segs:
        key = os.path.normcase(os.path.abspath(s.path))
        if key in ids:
            continue
        mid = f"m{len(ids) + 1}"
        ids[key] = mid
        ap = os.path.abspath(s.path)
        fr, fps = (frames or {}).get(s.path, (s.src_frames, None))
        ent = {"id": mid, "path": ap.replace("\\", "/"), "relpath": _rel(ap, base), "frames": int(fr), "fps": fps}
        if os.path.isfile(ap):
            ent["size"] = os.path.getsize(ap)
            ent["sha1"] = _sha1(ap)
        media.append(ent)
    gdir = gen_dir(path)
    gen_used = gen_used or {}
    junctions = []
    for k, j in enumerate(spec.joints):
        d = dataclasses.asdict(j)
        res = gen_used.get(k)
        if j.gap > 0 and res is not None:
            m = res.meta or {}
            d["gen"] = {"key": res.request.key, "file": res.request.key[:16] + ".npz", "tokens": res.request.tokens,
                        "model": res.request.model, "tensorrt": m.get("tensorrt"), "device": m.get("device"),
                        "created": m.get("created")}
        junctions.append(d)
    doc = {
        "format": FORMAT, "version": VERSION, "app_version": __version__, "saved_at": _now(),
        "media": media,
        "segments": [
            {
                "uid": s.uid,
                "media": ids[os.path.normcase(os.path.abspath(s.path))],
                "start": s.start,
                "end": s.end,
                **({k: getattr(s, k) for k in ("tx", "ty", "tz", "rx", "ry", "rz") if abs(getattr(s, k)) > 1e-9}),
                **({"speed": float(s.speed)} if abs(float(s.speed) - 1.0) > 1e-6 else {}),
                **({"xf_keys": [dataclasses.asdict(kf) for kf in s.xf_keys]} if s.xf_keys else {}),
                **({"time_keys": [dataclasses.asdict(tk) for tk in s.time_keys]} if s.time_keys else {}),
            }
            for s in spec.segs
        ],
        "junctions": junctions,
        **({
            "audio_clips": [
                {
                    "uid": a.uid,
                    "path": os.path.abspath(a.path).replace("\\", "/"),
                    "relpath": _rel(os.path.abspath(a.path), base),
                    "offset_frame": int(a.offset_frame),
                    "trim_in": float(a.trim_in),
                    "trim_out": None if a.trim_out is None else float(a.trim_out),
                    "volume": float(a.volume),
                    "muted": bool(a.muted),
                }
                for a in spec.audio_clips
            ]
        } if spec.audio_clips else {}),
        "settings": {"easing": spec.easing, "root_bone": spec.root_bone, "hip_height": spec.hip_height,
                     "rename_takes": bool(rename_takes),
                     "loop": {"enabled": spec.loop_enabled, "blend": spec.loop_blend, "root": spec.loop_root}},
        "view": view or {},
    }
    # 生成結果(元に戻す用も含めて全部。既にあるものは書かない)
    results = gens.results() if gens is not None else []
    if results:
        os.makedirs(gdir, exist_ok=True)
        for res in results:
            f = os.path.join(gdir, res.request.key[:16] + ".npz")
            if not os.path.exists(f):
                res.save_npz(f)
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fo:
            json.dump(doc, fo, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def load_project(path: str) -> ProjectData:
    path = os.path.abspath(path)
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError) as e:
        raise ProjectError(f"プロジェクトを読めません: {e}") from e
    if not isinstance(doc, dict) or doc.get("format") != FORMAT:
        raise ProjectError("MotionEdit のプロジェクトではありません")
    ver = doc.get("version")
    if not isinstance(ver, int) or ver > VERSION:
        raise ProjectError(f"新しい版のプロジェクトです(version {ver})。MotionEdit を更新してください")
    try:
        media = list(doc["media"])
        byid = {m["id"]: m for m in media}
        segs, seg_media = [], []
        for e in doc["segments"]:
            m = byid[e["media"]]
            xf_keys = tuple(
                TransformKey(
                    frame=int(k["frame"]),
                    tx=float(k.get("tx", 0.0)), ty=float(k.get("ty", 0.0)), tz=float(k.get("tz", 0.0)),
                    rx=float(k.get("rx", 0.0)), ry=float(k.get("ry", 0.0)), rz=float(k.get("rz", 0.0)),
                    easing=str(k.get("easing", "linear")),
                )
                for k in (e.get("xf_keys") or ())
            )
            time_keys = tuple(
                TimeKey(
                    out_frame=int(k["out_frame"]),
                    src_frame=float(k["src_frame"]),
                    easing=str(k.get("easing", "linear")),
                )
                for k in (e.get("time_keys") or ())
            )
            segs.append(Seg(
                int(e["uid"]), m["path"].replace("/", os.sep), int(e["start"]), int(e["end"]),
                int(m.get("frames") or (int(e["end"]) + 1)),
                float(e.get("tx", 0.0)), float(e.get("ty", 0.0)), float(e.get("tz", 0.0)),
                float(e.get("rx", 0.0)), float(e.get("ry", 0.0)), float(e.get("rz", 0.0)),
                float(e.get("speed", 1.0)), xf_keys, time_keys,
            ))
            seg_media.append(m["id"])
        audio_clips = []
        base = os.path.dirname(path)
        for a in (doc.get("audio_clips") or ()):
            ap = str(a["path"]).replace("/", os.sep)
            if a.get("relpath"):
                rel_cand = os.path.normpath(os.path.join(base, a["relpath"]))
                if os.path.isfile(rel_cand):
                    ap = rel_cand
            audio_clips.append(AudioClipSpec(
                uid=int(a["uid"]),
                path=ap,
                offset_frame=int(a.get("offset_frame", 0)),
                trim_in=float(a.get("trim_in", 0.0)),
                trim_out=None if a.get("trim_out") is None else float(a["trim_out"]),
                volume=float(a.get("volume", 1.0)),
                muted=bool(a.get("muted", False)),
            ))
        names = {f.name for f in dataclasses.fields(Junction)}
        joints = tuple(Junction(**{k: v for k, v in j.items() if k in names}) for j in doc["junctions"])
        st = doc.get("settings", {})
        lp = st.get("loop", {})
        spec = SeqSpec(tuple(segs), joints, st.get("easing", "smoothstep"), st.get("root_bone"),
                       bool(st.get("hip_height", True)), bool(lp.get("enabled", False)), int(lp.get("blend", 10)),
                       lp.get("root", "inplace"), tuple(audio_clips))
    except (KeyError, TypeError, ValueError) as e:
        raise ProjectError(f"プロジェクトの内容が壊れています: {e}") from e
    gens = GenStore()
    warnings = []
    gdir = gen_dir(path)
    if os.path.isdir(gdir):
        for fn in sorted(os.listdir(gdir)):
            if fn.endswith(".npz") and not fn.endswith(".tmp.npz"):
                try:
                    gens.put(GenResult.load_npz(os.path.join(gdir, fn)))
                except Exception as e:  # noqa: BLE001
                    warnings.append(f"生成結果 {fn} を読めませんでした: {e}")
    return ProjectData(path, spec, media, seg_media, gens, bool(st.get("rename_takes", True)),
                       dict(doc.get("view") or {}), warnings)


def resolve_media(data: ProjectData, project_path: str | None = None) -> tuple[dict[str, str], list[str]]:
    """素材を探す。戻り値: (id → 見つかったパス, 見つからない id)。相対 → 絶対 → 同じ名前(プロジェクトのフォルダ・
    ほかの素材が見つかったフォルダ)の順。"""
    base = os.path.dirname(os.path.abspath(project_path or data.path))
    found: dict[str, str] = {}
    missing: list[str] = []
    dirs: list[str] = []
    for m in data.media:
        cands = []
        if m.get("relpath"):
            cands.append(os.path.normpath(os.path.join(base, m["relpath"])))
        cands.append(os.path.normpath(m["path"]))
        hit = next((c for c in cands if os.path.isfile(c)), None)
        if hit:
            found[m["id"]] = hit
            d = os.path.dirname(hit)
            if d not in dirs:
                dirs.append(d)
        else:
            missing.append(m["id"])
    for mid in list(missing):
        m = next(x for x in data.media if x["id"] == mid)
        name = os.path.basename(m["path"])
        for d in [base] + dirs:
            c = os.path.join(d, name)
            if os.path.isfile(c):
                found[mid] = c
                missing.remove(mid)
                break
    return found, missing


def build_spec(data: ProjectData, paths: dict[str, str], frames: dict[str, int]) -> tuple[SeqSpec, list[str]]:
    """解決したパスと実際のフレーム数で spec を作り直す。素材が外されていればそのブロックを除く。
    戻り値: (spec, 警告)。フレーム数が変わっていれば範囲を収める。"""
    warns = []
    rec = {m["id"]: m for m in data.media}
    for mid, p in paths.items():
        m = rec[mid]
        n = frames.get(mid)
        if n is not None and m.get("frames") and int(m["frames"]) != n:
            warns.append(f"{os.path.basename(p)} のフレーム数が変わっています({m['frames']} → {n})。範囲を収めました")
        elif m.get("size") is not None and os.path.isfile(p) and os.path.getsize(p) == m["size"] and m.get("sha1"):
            if _sha1(p) != m["sha1"]:
                warns.append(f"{os.path.basename(p)} の内容が保存したときと違います")
        elif m.get("size") is not None and os.path.isfile(p) and os.path.getsize(p) != m["size"]:
            warns.append(f"{os.path.basename(p)} の内容が保存したときと違います")
    segs, keep = [], []
    for k, (s, mid) in enumerate(zip(data.spec.segs, data.seg_media)):
        if mid not in paths:
            continue
        n = frames[mid]
        start = max(0, min(s.start, n - 1))
        end = max(start, min(s.end, n - 1))
        segs.append(dataclasses.replace(s, path=os.path.abspath(paths[mid]), start=start, end=end, src_frames=n))
        keep.append(k)
    joints = []
    for a, b in zip(keep, keep[1:]):
        joints.append(data.spec.joints[a] if b == a + 1 else Junction())
    spec = dataclasses.replace(data.spec, segs=tuple(segs), joints=tuple(joints))
    validate(spec)
    return spec, warns


def render_project(path: str, dst: str, *, generator=None, soma_ref=None, allow_placeholder: bool = False,
                   overwrite: bool = False, rename_takes: bool | None = None, save_generated: bool = True) -> dict:
    """プロジェクトを FBX に書き出す(CLI の render)。

    generator: GapRequest → GenResult(None なら生成しない)。生成した結果はプロジェクトの .gen に足す。
    未生成のすき間が残り allow_placeholder でなければ ProjectError(書き出さない)。
    戻り値: {'output', 'frames', 'warnings', 'gaps': [(つなぎ目, 状態)], 'generated': 生成した数}。
    """
    from .anim_writer import check_output_path, save_clip
    from .motion import load_clip
    from .ops import check_compatible
    from .sequence import assemble

    data = load_project(path)
    found, missing = resolve_media(data, path)
    if missing:
        names = [next(m["path"] for m in data.media if m["id"] == mid) for mid in missing]
        raise ProjectError("素材が見つかりません: " + ", ".join(names))
    clips = {mid: load_clip(p) for mid, p in found.items()}
    spec, warns = build_spec(data, found, {mid: c.n_frames for mid, c in clips.items()})
    if not spec.segs:
        raise ProjectError("クリップがありません")
    check_output_path(dst, [s.path for s in spec.segs], overwrite)
    media = {os.path.abspath(found[mid]): c for mid, c in clips.items()}
    head = media[spec.segs[0].path]
    for s in spec.segs[1:]:
        check_compatible(head, media[s.path], spec.root_bone)
    gens = data.gens
    n_gen = 0
    new: list[GenResult] = []
    tried: set[str] = set()
    while True:
        res = assemble(spec, media, gens=gens, soma_ref=soma_ref)
        need = [g for g in res.gaps if g.status == "needed"]
        if generator is None or not need:
            break
        for g in need:          # 前のすき間から順に(後ろは前の結果しだいで変わる)
            if g.request.key in tried:
                raise ProjectError(f"つなぎ目 {g.joint + 1} の生成結果が使われません(入力と合いません)")
            tried.add(g.request.key)
            r = generator(g.request)
            gens.put(r)
            new.append(r)
            n_gen += 1
    if save_generated and new:
        gdir = gen_dir(os.path.abspath(path))
        os.makedirs(gdir, exist_ok=True)
        for r in new:
            f = os.path.join(gdir, r.request.key[:16] + ".npz")
            if not os.path.exists(f):
                r.save_npz(f)
    if res.clip is None:
        raise ProjectError("組み立てられませんでした")
    left = [g for g in res.gaps if g.status != "generated"]
    gap_msgs = [f"つなぎ目 {g.joint + 1}: {g.status}" + (f"({g.message})" if g.message else "") for g in left]
    if left and not allow_placeholder:
        hint = ""
        if soma_ref is None:
            hint = "(生成エンジンの情報がありません。`python -m motionedit mbcheck` を 1 回実行してください)"
        raise ProjectError(f"未生成のすき間が {len(left)} 個あります(仮の補間のまま書き出すには --allow-placeholder、"
                           "生成するには --generate): " + " / ".join(gap_msgs) + hint)
    rt = data.rename_takes if rename_takes is None else rename_takes
    w = save_clip(res.clip, dst, overwrite=overwrite, rename_takes=rt)
    return {"output": os.path.abspath(dst), "frames": res.clip.n_frames, "fps": res.clip.fps,
            "warnings": data.warnings + warns + list(res.clip.warnings) + w
            + [f"仮の補間のまま書き出しました: {m}" for m in gap_msgs],
            "gaps": [(g.joint, g.status) for g in res.gaps], "generated": n_gen}
