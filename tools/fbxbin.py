"""最小バイナリFBXリーダ/ライタ(標準ライブラリ+numpyのみ)。

設計書 docs/design.md の「FBX I/O層」の参照実装(プロトタイプ)。
- 7.4以前(32bitオフセット) / 7.5以降(64bitオフセット) の両対応
- プロパティは生バイト列(raw)を保持し、変更しない限りそのまま書き戻す
  → 無変更の read→write はバイト完全一致になる
- 各ノードの「終端ヌルレコードの有無」を記録して再現する
- フッタのパディング様式(標準 / RGB MoCap独自)を検出して再現する
"""
from __future__ import annotations
import struct
import zlib
import numpy as np

MAGIC = b'Kaydara FBX Binary  \x00'          # 21 bytes, 続いて 0x1A 0x00, uint32 version
FOOT_MAGIC = bytes.fromhex('f85a8c6adef5d97eece90ce3758f290b')
KTIME_PER_SEC = 46186158000

_SCALAR = {b'Y': '<h', b'C': '<?', b'I': '<i', b'F': '<f', b'D': '<d', b'L': '<q'}
_ARRAY = {b'f': '<f4', b'd': '<f8', b'l': '<i8', b'i': '<i4', b'b': '|b1'}


class Node:
    __slots__ = ('name', 'props', 'raw_props', 'nprops', 'children', 'sentinel', 'dirty')

    def __init__(self, name, props=None, children=None, sentinel=None):
        self.name = name                # str (ASCII)
        self.props = props              # list[(typecode:str, value)] or None(未デコード)
        self.raw_props = None           # bytes: 元ファイルのプロパティ列そのまま
        self.nprops = 0
        self.children = children if children is not None else []
        self.sentinel = sentinel        # bool: 終端ヌルレコードを書くか
        self.dirty = props is not None  # True なら props から再エンコードする

    # --- アクセス補助 ---
    def find(self, name):
        for c in self.children:
            if c.name == name:
                return c
        return None

    def find_all(self, name):
        return [c for c in self.children if c.name == name]

    def values(self):
        """デコード済みプロパティ値のリスト。"""
        if self.props is None:
            self.props = _decode_props(self.raw_props, self.nprops)
        return [v for _, v in self.props]

    def typecodes(self):
        if self.props is None:
            self.props = _decode_props(self.raw_props, self.nprops)
        return ''.join(t for t, _ in self.props)

    def array_encodings(self):
        """配列プロパティの (typecode, 要素数, encoding, 圧縮後長) 一覧(解析用)。"""
        out = []; b = self.raw_props; p = 0
        for _ in range(self.nprops):
            t = b[p:p + 1]; p += 1
            if t in _SCALAR:
                p += struct.calcsize(_SCALAR[t])
            elif t in _ARRAY:
                n, enc, clen = struct.unpack_from('<III', b, p); p += 12 + clen
                out.append((t.decode(), n, enc, clen))
            elif t in (b'S', b'R'):
                (n,) = struct.unpack_from('<I', b, p); p += 4 + n
            else:
                raise ValueError('unknown property type %r' % t)
        return out

    def set_props(self, props):
        self.props = list(props); self.dirty = True

    def __repr__(self):
        return 'Node(%s, %d props, %d children)' % (self.name, self.nprops if self.props is None else len(self.props), len(self.children))


def _decode_props(b, nprops):
    out = []; p = 0
    for _ in range(nprops):
        t = b[p:p + 1]; p += 1
        if t in _SCALAR:
            fmt = _SCALAR[t]; (v,) = struct.unpack_from(fmt, b, p); p += struct.calcsize(fmt)
        elif t in _ARRAY:
            n, enc, clen = struct.unpack_from('<III', b, p); p += 12
            data = b[p:p + clen]; p += clen
            if enc == 1:
                data = zlib.decompress(data)
            elif enc != 0:
                raise ValueError('unknown array encoding %d' % enc)
            v = np.frombuffer(data, dtype=_ARRAY[t], count=n).copy()
        elif t == b'S':
            (n,) = struct.unpack_from('<I', b, p); p += 4
            v = b[p:p + n].decode('utf-8', 'replace'); p += n   # 名前は "Name\0\1Class"
        elif t == b'R':
            (n,) = struct.unpack_from('<I', b, p); p += 4
            v = bytes(b[p:p + n]); p += n
        else:
            raise ValueError('unknown property type %r' % t)
        out.append((t.decode(), v))
    return out


def _encode_props(props, compress_min=128, level=1):
    """設計書準拠: 配列は要素数>=compress_min のとき zlib(level) 圧縮、それ未満は非圧縮。"""
    out = bytearray()
    for t, v in props:
        tb = t.encode()
        if tb in _SCALAR:
            out += tb + struct.pack(_SCALAR[tb], v)
        elif tb in _ARRAY:
            a = np.ascontiguousarray(v, dtype=_ARRAY[tb]); raw = a.tobytes()
            if a.size >= compress_min:
                z = zlib.compress(raw, level); out += tb + struct.pack('<III', a.size, 1, len(z)) + z
            else:
                out += tb + struct.pack('<III', a.size, 0, len(raw)) + raw
        elif tb == b'S':
            raw = v.encode('utf-8') if isinstance(v, str) else v
            out += tb + struct.pack('<I', len(raw)) + raw
        elif tb == b'R':
            out += tb + struct.pack('<I', len(v)) + v
        else:
            raise ValueError(t)
    return bytes(out)


class FbxFile:
    def __init__(self):
        self.version = 7400
        self.header_tail = b'\x1a\x00'  # MAGIC直後の2バイト
        self.nodes = []                 # トップレベルノード
        self.top_sentinel = True
        self.foot_id = b''              # 16 bytes
        self.foot_style = 'standard'    # 'standard' | 'rgbmocap' | 'verbatim'
        self.foot_raw = b''             # トップレベル終端以降の全バイト(verbatim用/解析用)
        self.foot_pad = 0

    def find(self, name):
        for n in self.nodes:
            if n.name == name:
                return n
        return None


def read(path) -> FbxFile:
    with open(path, 'rb') as f:
        data = f.read()
    if data[:21] != MAGIC:
        raise ValueError('バイナリFBXではありません(ASCII FBXまたは別形式): %s' % path)
    fb = FbxFile()
    fb.header_tail = data[21:23]
    (fb.version,) = struct.unpack_from('<I', data, 23)
    wide = fb.version >= 7500
    hfmt, hlen = ('<QQQB', 25) if wide else ('<IIIB', 13)
    null = b'\0' * hlen
    mv = memoryview(data)

    def read_node(pos):
        end, nprops, plen, nlen = struct.unpack_from(hfmt, data, pos)
        if end == 0:
            return None, pos + hlen
        p = pos + hlen
        n = Node(data[p:p + nlen].decode('ascii')); p += nlen
        n.raw_props = bytes(mv[p:p + plen]); n.nprops = nprops; n.dirty = False; p += plen
        n.sentinel = False
        while p < end:
            c, p = read_node(p)
            if c is None:
                n.sentinel = True
                if p != end:
                    raise ValueError('ヌルレコード後に余剰データ @%d (%s)' % (p, n.name))
                break
            n.children.append(c)
        if p != end:
            raise ValueError('ノード終端不一致 %s: %d != %d' % (n.name, p, end))
        return n, end

    pos = 27; fb.top_sentinel = False
    while pos < len(data):
        n, pos = read_node(pos)
        if n is None:
            fb.top_sentinel = True
            break
        fb.nodes.append(n)
    foot = data[pos:]
    fb.foot_raw = foot
    # フッタ: foot_id(16) [+ 0000(4)] + pad + version(4) + 0*120 + FOOT_MAGIC(16)
    ok = len(foot) >= 16 + 4 + 120 + 16 and foot[-16:] == FOOT_MAGIC and foot[-136:-16] == b'\0' * 120 \
        and struct.unpack('<I', foot[-140:-136])[0] == fb.version
    fb.foot_style = 'verbatim'
    if ok:
        fb.foot_id = foot[:16]
        mid = foot[16:-140]
        fb.foot_pad = len(mid)
        if set(mid) <= {0}:
            # 両様式はパディング長が5以上のとき同じバイト列になる(判別不能)。
            # Creator が "RGB MoCap" なら rgbmocap 式を優先し、合わなければ標準式、どちらも合わなければ verbatim。
            hdr = fb.find('FBXHeaderExtension'); cr = hdr.find('Creator') if hdr else None
            is_rgb = cr is not None and cr.values()[0] == 'RGB MoCap'
            std = len(mid) == _pad_standard(pos + 16); rgb = len(mid) == (-(pos + 16)) % 16
            if is_rgb and rgb:
                fb.foot_style = 'rgbmocap'
            elif std:
                fb.foot_style = 'standard'
            elif rgb:
                fb.foot_style = 'rgbmocap'
    return fb


def _pad_standard(ofs_after_id):
    ofs = ofs_after_id + 4
    pad = ((ofs + 15) & ~15) - ofs
    return 4 + (pad or 16)


def write(fb: FbxFile, path):
    wide = fb.version >= 7500
    hfmt, hlen = ('<QQQB', 25) if wide else ('<IIIB', 13)
    null = b'\0' * hlen
    chunks = []; pos = 27

    def emit(b):
        nonlocal pos
        chunks.append(b); pos += len(b)

    def write_node(n):
        nonlocal pos
        if n.dirty or n.raw_props is None:
            raw = _encode_props(n.props); nprops = len(n.props)
        else:
            raw = n.raw_props; nprops = n.nprops
        name = n.name.encode('ascii')
        idx = len(chunks); emit(b''); pos += hlen + len(name) + len(raw)
        chunks.append(name); chunks.append(raw)
        for c in n.children:
            write_node(c)
        sentinel = n.sentinel if n.sentinel is not None else bool(n.children)
        if n.children and not sentinel:
            sentinel = True
        if sentinel:
            emit(null)
        if not wide and pos >= 2 ** 32:
            raise ValueError('FBX 7.4 の4GiB上限を超過')
        chunks[idx] = struct.pack(hfmt, pos, nprops, len(raw), len(name))

    for n in fb.nodes:
        write_node(n)
    if fb.top_sentinel:
        emit(null)
    if fb.foot_style == 'verbatim':
        emit(fb.foot_raw)
    else:
        emit(fb.foot_id)
        npad = _pad_standard(pos) if fb.foot_style == 'standard' else (-pos) % 16
        emit(b'\0' * npad)
        emit(struct.pack('<I', fb.version)); emit(b'\0' * 120); emit(FOOT_MAGIC)
    with open(path, 'wb') as f:
        f.write(MAGIC + fb.header_tail + struct.pack('<I', fb.version))
        for c in chunks:
            f.write(c)


if __name__ == '__main__':
    # 自己テスト: 引数のFBXを read→write(メモリ内比較用に一時ファイル) してバイト一致を確認
    import sys, os, tempfile, hashlib
    outdir = sys.argv[1]
    os.makedirs(outdir, exist_ok=True)
    for src in sys.argv[2:]:
        fb = read(src)
        dst = os.path.join(outdir, 'rt_' + hashlib.sha1(src.encode()).hexdigest()[:8] + '.fbx')
        write(fb, dst)
        a = open(src, 'rb').read(); b = open(dst, 'rb').read()
        print('IDENTICAL' if a == b else 'DIFF(%d vs %d)' % (len(a), len(b)), fb.version, fb.foot_style, fb.foot_pad, os.path.basename(src))
