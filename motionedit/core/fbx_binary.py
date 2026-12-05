"""バイナリ FBX の読み書き層(設計書 §3.1〜3.4)。

- 7.4 以前(32bit オフセット)と 7.5 以降(64bit オフセット)の両対応。
- プロパティ列は生バイトのまま保持し、変更しない限りそのまま書き戻す
  (無変更の read→write はバイト完全一致になる)。
- 各ノードの終端ヌルレコードの有無と、フッタのパディング様式を記録して再現する。
"""
from __future__ import annotations

import os
import struct
import zlib
from typing import Any, Iterable

import numpy as np

from .errors import FbxParseError, FbxWriteError, UnsupportedFormatError

MAGIC = b"Kaydara FBX Binary  \x00"  # 21 バイト。続いて 2 バイト、uint32 version
FOOT_MAGIC = bytes.fromhex("f85a8c6adef5d97eece90ce3758f290b")
KTIME_PER_SEC = 46186158000

_SCALAR = {"Y": "<h", "C": "<?", "I": "<i", "F": "<f", "D": "<d", "L": "<q"}
_ARRAY = {"f": "<f4", "d": "<f8", "l": "<i8", "i": "<i4", "b": "|b1"}
_COMPRESS_MIN_BYTES = 128  # 新規ノードの配列: データがこれを超えたら zlib
_ZLIB_LEVEL = 1


class FbxNode:
    """ノードレコード 1 つ。

    raw_props: 元ファイルのプロパティ列(bytes)。読み込んだノードだけが持つ。
    props: (型コード, 値) のリスト。必要になったときに raw_props からデコードする。
    dirty: True なら書き出し時に props から再エンコードする。
    """

    __slots__ = ("name", "raw_props", "nprops", "_props", "children", "sentinel", "dirty", "_enc")

    def __init__(self, name: str, props: Iterable[tuple[str, Any]] | None = None,
                 children: list["FbxNode"] | None = None, sentinel: bool | None = None):
        self.name = name
        self.raw_props: bytes | None = None
        self.nprops = 0
        self._props: list[tuple[str, Any]] | None = list(props) if props is not None else None
        self.children: list[FbxNode] = children if children is not None else []
        self.sentinel = sentinel  # None は「子があれば付ける」
        self.dirty = props is not None
        self._enc: dict[int, int] = {}  # 配列プロパティの元の encoding(添字 → 0/1)

    # ---- プロパティ ----
    @property
    def props(self) -> list[tuple[str, Any]]:
        if self._props is None:
            if self.raw_props is None:
                self._props = []
            else:
                self._props, self._enc = _decode_props(self.raw_props, self.nprops, self.name)
        return self._props

    def values(self) -> list[Any]:
        """デコード済みの値のリスト(読むだけでは dirty にならない)。"""
        return [v for _, v in self.props]

    def typecodes(self) -> str:
        return "".join(t for t, _ in self.props)

    def set_props(self, props: Iterable[tuple[str, Any]]) -> None:
        """プロパティを差し替える。既存の配列は元の encoding を踏襲する。"""
        _ = self.props  # 元の encoding を記録させる
        self._props = list(props)
        self.dirty = True

    def set_array(self, value: np.ndarray, typecode: str | None = None) -> None:
        """単一の配列プロパティを持つノード(KeyTime など)の値を差し替える。"""
        tc = typecode or self.typecodes()[0]
        self.set_props([(tc, value)])

    # ---- 子 ----
    def find(self, name: str) -> "FbxNode | None":
        for c in self.children:
            if c.name == name:
                return c
        return None

    def find_all(self, name: str) -> list["FbxNode"]:
        return [c for c in self.children if c.name == name]

    def __repr__(self) -> str:
        n = self.nprops if self._props is None else len(self._props)
        return f"FbxNode({self.name!r}, {n} props, {len(self.children)} children)"


class FbxDocument:
    def __init__(self) -> None:
        self.version = 7400
        self.header_tail = b"\x1a\x00"
        self.nodes: list[FbxNode] = []
        self.top_sentinel = True
        self.foot_id = b""
        self.foot_style = "standard"  # 'standard' | 'rgbmocap' | 'verbatim'
        self.foot_raw = b""
        self.path = ""

    def find(self, name: str) -> FbxNode | None:
        for n in self.nodes:
            if n.name == name:
                return n
        return None


# ---------------------------------------------------------------- デコード / エンコード

def _decode_props(b: bytes, nprops: int, where: str) -> tuple[list[tuple[str, Any]], dict[int, int]]:
    out: list[tuple[str, Any]] = []
    enc_map: dict[int, int] = {}
    p = 0
    try:
        for k in range(nprops):
            t = chr(b[p])
            p += 1
            if t in _SCALAR:
                fmt = _SCALAR[t]
                (v,) = struct.unpack_from(fmt, b, p)
                p += struct.calcsize(fmt)
            elif t in _ARRAY:
                n, enc, clen = struct.unpack_from("<III", b, p)
                p += 12
                data = b[p:p + clen]
                p += clen
                if enc == 1:
                    data = zlib.decompress(data)
                elif enc != 0:
                    raise FbxParseError(f"ノード {where}: 不明な配列 encoding {enc}")
                v = np.frombuffer(data, dtype=_ARRAY[t], count=n).copy()
                enc_map[k] = enc
            elif t == "S":
                (n,) = struct.unpack_from("<I", b, p)
                p += 4
                v = b[p:p + n].decode("utf-8", "surrogateescape")
                p += n
            elif t == "R":
                (n,) = struct.unpack_from("<I", b, p)
                p += 4
                v = bytes(b[p:p + n])
                p += n
            else:
                raise FbxParseError(f"ノード {where}: 不明なプロパティ型 {t!r}")
            out.append((t, v))
    except (struct.error, zlib.error, IndexError, ValueError) as e:
        if isinstance(e, FbxParseError):
            raise
        raise FbxParseError(f"ノード {where} のプロパティを読めません: {e}") from e
    return out, enc_map


def _encode_props(props: list[tuple[str, Any]], enc_map: dict[int, int]) -> bytes:
    out = bytearray()
    for k, (t, v) in enumerate(props):
        tb = t.encode("ascii")
        if t in _SCALAR:
            out += tb + struct.pack(_SCALAR[t], v)
        elif t in _ARRAY:
            a = np.ascontiguousarray(v, dtype=_ARRAY[t])
            raw = a.tobytes()
            enc = enc_map.get(k)
            if enc is None:
                enc = 1 if len(raw) > _COMPRESS_MIN_BYTES else 0
            if enc == 1:
                z = zlib.compress(raw, _ZLIB_LEVEL)
                out += tb + struct.pack("<III", a.size, 1, len(z)) + z
            else:
                out += tb + struct.pack("<III", a.size, 0, len(raw)) + raw
        elif t == "S":
            raw = v.encode("utf-8", "surrogateescape") if isinstance(v, str) else bytes(v)
            out += tb + struct.pack("<I", len(raw)) + raw
        elif t == "R":
            out += tb + struct.pack("<I", len(v)) + bytes(v)
        else:
            raise FbxWriteError(f"不明なプロパティ型 {t!r}")
    return bytes(out)


# ---------------------------------------------------------------- 読み込み

def _pad_standard(pos_after_id: int) -> int:
    """standard 様式のミドル部の長さ(ゼロ 4 バイト + パディング)。"""
    ofs = pos_after_id + 4
    pad = ((ofs + 15) & ~15) - ofs
    return 4 + (pad or 16)


def _pad_rgbmocap(pos_after_id: int) -> int:
    return (-pos_after_id) % 16


def read(path: str | os.PathLike) -> FbxDocument:
    path = os.fspath(path)
    with open(path, "rb") as f:
        data = f.read()
    return read_bytes(data, path)


def read_bytes(data: bytes, path: str = "<memory>") -> FbxDocument:
    fname = os.path.basename(path)
    if data[:21] != MAGIC:
        if data[:64].lstrip().startswith(b";") or b"FBXHeaderExtension" in data[:2048]:
            raise UnsupportedFormatError(f"バイナリ FBX ではありません(ASCII FBX は未対応): {fname}")
        raise UnsupportedFormatError(f"FBX ファイルではありません: {fname}")
    if len(data) < 27:
        raise FbxParseError(f"ファイルが短すぎます: {fname}")
    doc = FbxDocument()
    doc.path = path
    doc.header_tail = data[21:23]
    (doc.version,) = struct.unpack_from("<I", data, 23)
    wide = doc.version >= 7500
    hfmt, hlen = ("<QQQB", 25) if wide else ("<IIIB", 13)
    mv = memoryview(data)
    size = len(data)

    def read_node(pos: int) -> tuple[FbxNode | None, int]:
        if pos + hlen > size:
            raise FbxParseError(f"{fname}: ノードヘッダが途中で切れています(位置 {pos})")
        end, nprops, plen, nlen = struct.unpack_from(hfmt, data, pos)
        if end == 0:
            if bytes(mv[pos:pos + hlen]) != b"\0" * hlen:
                raise FbxParseError(f"{fname}: 不正なヌルレコード(位置 {pos})")
            return None, pos + hlen
        if end > size or end < pos + hlen:
            raise FbxParseError(f"{fname}: 不正な EndOffset {end}(位置 {pos})")
        p = pos + hlen
        try:
            name = bytes(mv[p:p + nlen]).decode("ascii")
        except UnicodeDecodeError as e:
            raise FbxParseError(f"{fname}: ノード名を読めません(位置 {pos})") from e
        p += nlen
        n = FbxNode(name)
        n.raw_props = bytes(mv[p:p + plen])
        n.nprops = nprops
        n.dirty = False
        p += plen
        if p > end:
            raise FbxParseError(f"{fname}: ノード {name} のプロパティが EndOffset を越えています(位置 {pos})")
        n.sentinel = False
        while p < end:
            c, p = read_node(p)
            if c is None:
                n.sentinel = True
                if p != end:
                    raise FbxParseError(f"{fname}: ノード {name} の終端レコードの後に余分なデータ(位置 {p})")
                break
            n.children.append(c)
        if p != end:
            raise FbxParseError(f"{fname}: ノード {name} の終端が合いません({p} != {end})")
        return n, end

    pos = 27
    doc.top_sentinel = False
    while pos < size:
        n, pos = read_node(pos)
        if n is None:
            doc.top_sentinel = True
            break
        doc.nodes.append(n)
    foot = data[pos:]
    doc.foot_raw = foot
    doc.foot_style = "verbatim"
    ok = (len(foot) >= 16 + 4 + 120 + 16 and foot[-16:] == FOOT_MAGIC
          and foot[-136:-16] == b"\0" * 120
          and struct.unpack("<I", foot[-140:-136])[0] == doc.version)
    if ok:
        mid = foot[16:-140]
        if set(mid) <= {0}:
            doc.foot_id = foot[:16]
            p_after = pos + 16
            std = len(mid) == _pad_standard(p_after)
            rgb = len(mid) == _pad_rgbmocap(p_after)
            is_rgb = _creator(doc) == "RGB MoCap"
            if is_rgb and rgb:
                doc.foot_style = "rgbmocap"
            elif std:
                doc.foot_style = "standard"
            elif rgb:
                doc.foot_style = "rgbmocap"
    return doc


def _creator(doc: FbxDocument) -> str | None:
    hdr = doc.find("FBXHeaderExtension")
    cr = hdr.find("Creator") if hdr else None
    if cr is None:
        return None
    v = cr.values()
    return v[0] if v and isinstance(v[0], str) else None


# ---------------------------------------------------------------- 書き出し

def to_bytes(doc: FbxDocument) -> bytes:
    wide = doc.version >= 7500
    hfmt, hlen = ("<QQQB", 25) if wide else ("<IIIB", 13)
    null = b"\0" * hlen
    chunks: list[bytes] = [MAGIC + doc.header_tail + struct.pack("<I", doc.version)]
    pos = 27

    def emit(b: bytes) -> None:
        nonlocal pos
        chunks.append(b)
        pos += len(b)

    def write_node(n: FbxNode) -> None:
        nonlocal pos
        if n.dirty or n.raw_props is None:
            props = n.props
            raw = _encode_props(props, n._enc)
            nprops = len(props)
        else:
            raw = n.raw_props
            nprops = n.nprops
        name = n.name.encode("ascii")
        if len(name) > 255:
            raise FbxWriteError(f"ノード名が長すぎます: {n.name[:40]}…")
        idx = len(chunks)
        chunks.append(b"")  # ヘッダは後で埋める
        pos += hlen
        emit(name)
        emit(raw)
        for c in n.children:
            write_node(c)
        sentinel = n.sentinel if n.sentinel is not None else bool(n.children)
        if n.children:
            sentinel = True
        if sentinel:
            emit(null)
        if not wide and pos >= 2 ** 32:
            raise FbxWriteError("FBX 7.4 形式の上限(4 GiB)を超えました")
        chunks[idx] = struct.pack(hfmt, pos, nprops, len(raw), len(name))

    for n in doc.nodes:
        write_node(n)
    if doc.top_sentinel:
        emit(null)
    if doc.foot_style == "verbatim":
        emit(doc.foot_raw)
    else:
        emit(doc.foot_id)
        npad = _pad_standard(pos) if doc.foot_style == "standard" else _pad_rgbmocap(pos)
        emit(b"\0" * npad)
        emit(struct.pack("<I", doc.version))
        emit(b"\0" * 120)
        emit(FOOT_MAGIC)
    return b"".join(chunks)


def write(doc: FbxDocument, path: str | os.PathLike) -> None:
    """一時ファイルに書いてから置き換える。失敗したら一時ファイルを消す。"""
    path = os.fspath(path)
    data = to_bytes(doc)
    tmp = f"{path}.tmp-{os.getpid()}"
    try:
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        finally:
            pass
        raise
