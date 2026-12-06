"""MotionClip をファイルに書く(設計書 §3.5, §3.6)。

基準ファイル(clip.source_path)を読み直し、アニメーション関連のノードだけを書き換える。
それ以外のノードは生バイトのまま書き戻す。
"""
from __future__ import annotations

import os

import numpy as np

from . import fbx_binary
from .errors import FbxWriteError, OutputPathError, UnsupportedAnimationError
from .fbx_binary import KTIME_PER_SEC, FbxNode
from .fbx_scene import NAME_SEP, Scene, set_prop70, split_name
from .motion import AXES, TRS_PROPS, MotionClip

_TRI_NAME = ("T", "R", "S")


# ---------------------------------------------------------------- 出力パス

def _same_file(a: str, b: str) -> bool:
    try:
        if os.path.exists(a) and os.path.exists(b) and os.path.samefile(a, b):
            return True
    except OSError:
        pass
    na = os.path.normcase(os.path.abspath(a))
    nb = os.path.normcase(os.path.abspath(b))
    return na == nb


def check_output_path(dst: str, inputs: list[str], overwrite: bool) -> None:
    dst = os.fspath(dst)
    ext = os.path.splitext(dst)[1].lower()
    if ext not in (".fbx", ".bvh"):
        raise OutputPathError(f"出力ファイルの拡張子は .fbx または .bvh にしてください: {os.path.basename(dst)}")
    for src in inputs:
        if _same_file(dst, src):
            raise OutputPathError(f"入力ファイルと同じパスには書き出せません: {dst}")
    if os.path.exists(dst) and not overwrite:
        raise OutputPathError(f"出力ファイルが既にあります(上書きするには --overwrite): {dst}")
    d = os.path.dirname(os.path.abspath(dst))
    if not os.path.isdir(d):
        raise OutputPathError(f"出力先のフォルダがありません: {d}")


# ---------------------------------------------------------------- 書き込み

def build_document(clip: MotionClip, take_name: str | None = None,
                   warnings: list[str] | None = None) -> fbx_binary.FbxDocument:
    """clip を基準ファイルに書き込んだ FbxDocument を返す(ファイルには書かない)。

    take_name: テイク名(Stack・Layer・Take)をこの名前にする(§11.2)。None なら元のまま。
    warnings: 渡すと、書き込み中の警告を足す。
    """
    doc = fbx_binary.read(clip.source_path)
    sc = Scene(doc)
    fname = os.path.basename(clip.source_path)
    sk = clip.skeleton
    F = clip.n_frames
    if F < 1:
        raise FbxWriteError("フレーム数が 0 です")
    times = np.rint(np.arange(F) * (KTIME_PER_SEC / clip.fps)).astype(np.int64)
    stop = int(times[-1])

    # モデル ID が基準ファイルと同じか確かめる
    for b, mid in enumerate(sk.model_ids):
        if mid not in sc.objects or sc.objects[mid].name != "Model":
            raise FbxWriteError(f"{fname}: モデル {sk.names[b]}(ID {mid})が基準ファイルにありません")

    template = _template_curve(sc)
    new_objs: list[FbxNode] = []
    new_conns: list[FbxNode] = []
    added = {"AnimationCurveNode": 0, "AnimationCurve": 0}
    next_id = [sc.max_id() + 1]

    def alloc() -> int:
        i = next_id[0]
        next_id[0] += 1
        if i >= 2 ** 63:
            raise FbxWriteError("オブジェクト ID が上限を超えました")
        return i

    vals = (clip.t, clip.r, clip.s)
    curve_ids = clip.curve_ids.copy()  # clip は書き換えない(同じクリップを何度でも書き出せるように)
    need_create = clip.animated & (curve_ids == 0)
    if need_create.any():
        cn_map = _curve_node_map(sc)
        layer_id = _layer_id(sc, fname)
        for b, tri in zip(*np.nonzero(need_create.any(axis=2))):
            mid = sk.model_ids[b]
            prop = TRS_PROPS[tri]
            cnid = cn_map.get((mid, prop))
            if cnid is None:
                cnid = alloc()
                rest = (sk.rest_t, sk.rest_r, sk.rest_s)[tri][b]
                p70 = FbxNode("Properties70", [], children=[
                    FbxNode("P", [("S", f"d|{ax}"), ("S", "Number"), ("S", ""), ("S", template["pflags"]),
                                  ("D", float(rest[a]))])
                    for a, ax in enumerate(AXES)])
                new_objs.append(FbxNode("AnimationCurveNode", [
                    ("L", cnid), ("S", f"{_TRI_NAME[tri]}\x00\x01AnimCurveNode"), ("S", "")], children=[p70]))
                new_conns.append(FbxNode("C", [("S", "OO"), ("L", cnid), ("L", layer_id)]))
                new_conns.append(FbxNode("C", [("S", "OP"), ("L", cnid), ("L", mid), ("S", prop)]))
                added["AnimationCurveNode"] += 1
            for a in range(3):
                if not need_create[b, tri, a]:
                    continue
                cid = alloc()
                new_objs.append(_new_curve(cid, template, float(vals[tri][0, b, a])))
                new_conns.append(FbxNode("C", [("S", "OP"), ("L", cid), ("L", cnid), ("S", f"d|{AXES[a]}")]))
                curve_ids[b, tri, a] = cid
                added["AnimationCurve"] += 1
        sc.objects_node.children.extend(new_objs)
        sc.connections_node.children.extend(new_conns)
        for o in new_objs:
            sc.objects[o.values()[0]] = o
        _update_definitions(doc, added)

    # 既存(および新規)カーブの配列を差し替える
    for b, tri, a in zip(*np.nonzero(clip.animated)):
        cid = int(curve_ids[b, tri, a])
        node = sc.objects.get(cid)
        if node is None or node.name != "AnimationCurve":
            raise FbxWriteError(f"{fname}: カーブ {cid}({sk.names[b]} {_TRI_NAME[tri]}{AXES[a]})が見つかりません")
        _write_curve(node, times, vals[tri][:, b, a])
    for e in clip.extras:
        node = sc.objects.get(e.curve_id)
        if node is None or node.name != "AnimationCurve":
            raise FbxWriteError(f"{fname}: カーブ {e.curve_id}({e.key[1]})が見つかりません")
        _write_curve(node, times, e.values)

    # 時刻
    for stack in sc.anim_stacks():
        set_prop70(stack, "LocalStart", [0])
        set_prop70(stack, "ReferenceStart", [0])
        set_prop70(stack, "LocalStop", [stop])
        set_prop70(stack, "ReferenceStop", [stop])
    gs = doc.find("GlobalSettings")
    set_prop70(gs, "TimeSpanStart", [0])
    set_prop70(gs, "TimeSpanStop", [stop])
    takes = doc.find("Takes")
    if takes is not None:
        for tk in takes.find_all("Take"):
            for k in ("LocalTime", "ReferenceTime"):
                n = tk.find(k)
                if n is not None:
                    tcs = n.typecodes() or "LL"
                    n.set_props([(tcs[0], 0), (tcs[1] if len(tcs) > 1 else "L", stop)])
    if take_name is not None:
        w = rename_takes(doc, sc, take_name)
        if warnings is not None:
            warnings.extend(w)
    return doc


def rename_takes(doc, sc: Scene, new: str) -> list[str]:
    """AnimationStack・AnimationLayer・Takes/Current・Takes/Take(と FileName)の名前を new にする(§11.2)。"""
    try:
        new.encode("utf-8")
    except UnicodeEncodeError:
        return ["テイク名を変えられませんでした(ファイル名を UTF-8 にできません)"]
    stacks = sc.anim_stacks()
    if not stacks:
        return []
    stack = stacks[0]
    sv = stack.props
    old, cls = split_name(sv[1][1])

    def set_name(node):
        props = list(node.props)
        _, c = split_name(props[1][1])
        props[1] = (props[1][0], new + NAME_SEP + c)
        node.set_props(props)

    set_name(stack)
    for layer in sc.layers_of(sv[0][1]):
        set_name(layer)
    takes = doc.find("Takes")
    if takes is not None:
        cur = takes.find("Current")
        if cur is not None and cur.props and cur.values()[0] == old and old != "":
            cur.set_props([(cur.typecodes()[0], new)])
        for tk in takes.find_all("Take"):
            if tk.props and tk.values()[0] == old and old != "":
                tk.set_props([(tk.typecodes()[0], new)] + list(tk.props[1:]))
                fn = tk.find("FileName")
                if fn is not None and fn.props and fn.values()[0] == old + ".tak":
                    fn.set_props([(fn.typecodes()[0], new + ".tak")])
    return []


def take_name_for(dst: str) -> str:
    """出力ファイルの拡張子なしの名前。"""
    return os.path.splitext(os.path.basename(os.fspath(dst)))[0]


def save_clip(clip: MotionClip, dst: str, *, overwrite: bool = False, rename_takes: bool = True) -> list[str]:
    """dst に書き出す。書き込み中の警告(テイク名を変えられなかったなど)を返す。"""
    dst = os.fspath(dst)
    inputs = list(dict.fromkeys(list(clip.input_paths) + [clip.source_path]))
    check_output_path(dst, inputs, overwrite)
    if os.path.splitext(dst)[1].lower() == ".bvh":
        from . import bvh
        bvh.save_bvh(clip, dst, overwrite=overwrite)
        return []
    if os.path.splitext(clip.source_path)[1].lower() == ".bvh":
        raise FbxWriteError(
            "BVH クリップを基準にした FBX 書き出しはできません。"
            ".bvh として書き出すか、先頭に FBX クリップを配置してください。"
        )
    warnings: list[str] = []
    doc = build_document(clip, take_name_for(dst) if rename_takes else None, warnings)
    fbx_binary.write(doc, dst)
    return warnings


# ---------------------------------------------------------------- 補助

def _write_curve(node: FbxNode, times: np.ndarray, values: np.ndarray) -> None:
    F = len(times)
    kt = node.find("KeyTime")
    kv = node.find("KeyValueFloat")
    rc = node.find("KeyAttrRefCount")
    if kt is None or kv is None:
        raise FbxWriteError(f"AnimationCurve {node.values()[0]} に KeyTime/KeyValueFloat がありません")
    kt.set_array(times, "l")
    tc = kv.typecodes()[0] if kv.props else "f"
    kv.set_array(np.asarray(values, np.float64), tc)
    if rc is not None:
        rc.set_array(np.array([F], np.int32), "i")
    fl = node.find("KeyAttrFlags")
    if fl is not None and fl.props:
        arr = fl.values()[0]
        if len(arr) > 1:
            fl.set_array(arr[:1], fl.typecodes()[0])
    da = node.find("KeyAttrDataFloat")
    if da is not None and da.props:
        arr = da.values()[0]
        if len(arr) > 4:
            da.set_array(arr[:4], da.typecodes()[0])


def _template_curve(sc: Scene) -> dict:
    """新規カーブ用に、ファイル内の既存カーブ・カーブノードの書き方(KeyVer の値と型、
    KeyAttrFlags、Properties70 の d|X のフラグ)を写す。"""
    out = {"KeyVer": 4008, "KeyVerType": "I", "flags": 4, "pflags": "A"}
    for i in sc.of_type("AnimationCurve"):
        n = sc.objects[i]
        kv = n.find("KeyVer")
        if kv is not None and kv.props:
            out["KeyVer"] = int(kv.values()[0])
            out["KeyVerType"] = kv.typecodes()[0]
        fl = n.find("KeyAttrFlags")
        if fl is not None and fl.values() and len(fl.values()[0]):
            out["flags"] = int(fl.values()[0][0])
        break
    for i in sc.of_type("AnimationCurveNode"):
        p70 = sc.objects[i].find("Properties70")
        for c in (p70.children if p70 is not None else []):
            v = c.values()
            if c.name == "P" and len(v) >= 4 and isinstance(v[0], str) and v[0].startswith("d|"):
                out["pflags"] = v[3]
                return out
    return out


def _new_curve(cid: int, tpl: dict, default: float) -> FbxNode:
    ch = [
        FbxNode("Default", [("D", default)]),
        FbxNode("KeyVer", [(tpl["KeyVerType"], tpl["KeyVer"])]),
        FbxNode("KeyTime", [("l", np.zeros(0, np.int64))]),
        FbxNode("KeyValueFloat", [("f", np.zeros(0, np.float32))]),
        FbxNode("KeyAttrFlags", [("i", np.array([tpl["flags"]], np.int32))]),
        FbxNode("KeyAttrDataFloat", [("f", np.zeros(4, np.float32))]),
        FbxNode("KeyAttrRefCount", [("i", np.array([0], np.int32))]),
    ]
    return FbxNode("AnimationCurve", [("L", cid), ("S", "\x00\x01AnimCurve"), ("S", "")], children=ch)


def _curve_node_map(sc: Scene) -> dict[tuple[int, str], int]:
    out = {}
    for c in sc.connections:
        if c[0] == "OP" and len(c) >= 4 and c[1] in sc.objects and sc.objects[c[1]].name == "AnimationCurveNode":
            out[(c[2], c[3])] = c[1]
    return out


def _layer_id(sc: Scene, fname: str) -> int:
    stacks = sc.anim_stacks()
    layers = sc.layers_of(stacks[0].values()[0]) if stacks else []
    if len(layers) != 1:
        raise UnsupportedAnimationError(f"{fname}: AnimationLayer が 1 個ではありません")
    return layers[0].values()[0]


def _update_definitions(doc, added: dict[str, int]) -> None:
    defs = doc.find("Definitions")
    if defs is None:
        return
    total = 0
    for ot in defs.find_all("ObjectType"):
        v = ot.values()
        if v and v[0] in added and added[v[0]]:
            cnt = ot.find("Count")
            if cnt is not None and cnt.values():
                cnt.set_props([(cnt.typecodes()[0], int(cnt.values()[0]) + added[v[0]])])
                total += added[v[0]]
    if total:
        top = defs.find("Count")
        if top is not None and top.values():
            top.set_props([(top.typecodes()[0], int(top.values()[0]) + total)])
