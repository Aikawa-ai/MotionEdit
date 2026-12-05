"""オブジェクト表・接続・Properties70 の読み書き補助(設計書 §5.2)。"""
from __future__ import annotations

from typing import Any

from .fbx_binary import FbxDocument, FbxNode

NAME_SEP = "\x00\x01"


def split_name(s: str) -> tuple[str, str]:
    """'Hips\\x00\\x01Model' → ('Hips', 'Model')。区切りがなければ (s, '')。"""
    if NAME_SEP in s:
        a, b = s.split(NAME_SEP, 1)
        return a, b
    return s, ""


def get_props70(node: FbxNode | None) -> dict[str, list]:
    """Properties70 の P を 名前 → 5 番目以降の値のリスト にする。"""
    out: dict[str, list] = {}
    if node is None:
        return out
    p70 = node.find("Properties70")
    if p70 is None:
        return out
    for c in p70.children:
        if c.name != "P":
            continue
        v = c.values()
        if v and isinstance(v[0], str):
            out[v[0]] = list(v[4:])
    return out


def prop70_value(props: dict[str, list], name: str, default: Any = None) -> Any:
    """1 値のプロパティは値そのもの、3 値はリストを返す。"""
    v = props.get(name)
    if v is None or len(v) == 0:
        return default
    return v[0] if len(v) == 1 else v


def set_prop70(node: FbxNode | None, name: str, values: list) -> bool:
    """既存の P の 5 番目以降の値だけを差し替える(型コードは保つ)。なければ False。"""
    if node is None:
        return False
    p70 = node.find("Properties70")
    if p70 is None:
        return False
    for c in p70.children:
        if c.name != "P":
            continue
        props = c.props
        if props and props[0][1] == name:
            if len(props) - 4 != len(values):
                raise ValueError(f"Properties70 '{name}' の値の個数が違います: {len(props) - 4} != {len(values)}")
            new = list(props[:4])
            for (tc, _old), val in zip(props[4:], values):
                new.append((tc, _coerce(tc, val)))
            c.set_props(new)
            return True
    return False


def _coerce(tc: str, v: Any) -> Any:
    if tc in ("L", "I", "Y"):
        return int(v)
    if tc in ("D", "F"):
        return float(v)
    if tc == "C":
        return bool(v)
    return v


class Scene:
    """FbxDocument の上のオブジェクト表と接続表。"""

    def __init__(self, doc: FbxDocument):
        self.doc = doc
        self.objects_node = doc.find("Objects")
        self.connections_node = doc.find("Connections")
        self.objects: dict[int, FbxNode] = {}
        self.object_order: list[int] = []
        if self.objects_node is not None:
            for o in self.objects_node.children:
                v = o.values()
                if v and isinstance(v[0], int):
                    self.objects[v[0]] = o
                    self.object_order.append(v[0])
        self.connections: list[tuple] = []
        if self.connections_node is not None:
            for c in self.connections_node.children:
                if c.name != "C":
                    continue
                v = c.values()
                self.connections.append(tuple(v))

    def obj_name(self, oid: int) -> tuple[str, str]:
        o = self.objects.get(oid)
        if o is None:
            return "", ""
        v = o.values()
        return split_name(v[1]) if len(v) > 1 and isinstance(v[1], str) else ("", "")

    def obj_subclass(self, oid: int) -> str:
        o = self.objects.get(oid)
        if o is None:
            return ""
        v = o.values()
        return v[2] if len(v) > 2 and isinstance(v[2], str) else ""

    def global_settings(self) -> dict[str, list]:
        return get_props70(self.doc.find("GlobalSettings"))

    def creator(self) -> str | None:
        hdr = self.doc.find("FBXHeaderExtension")
        cr = hdr.find("Creator") if hdr else None
        if cr is None:
            cr = self.doc.find("Creator")
        if cr is None:
            return None
        v = cr.values()
        return v[0] if v and isinstance(v[0], str) else None

    def of_type(self, type_name: str) -> list[int]:
        return [i for i in self.object_order if self.objects[i].name == type_name]

    def anim_stacks(self) -> list[FbxNode]:
        return [self.objects[i] for i in self.of_type("AnimationStack")]

    def layers_of(self, stack_id: int) -> list[FbxNode]:
        out = []
        for c in self.connections:
            if c[0] == "OO" and c[2] == stack_id and self.objects.get(c[1]) is not None \
                    and self.objects[c[1]].name == "AnimationLayer":
                out.append(self.objects[c[1]])
        return out

    def max_id(self) -> int:
        m = max(self.objects.keys(), default=0)
        for c in self.connections:
            for x in c[1:3]:
                if isinstance(x, int) and x > m:
                    m = x
        return m
