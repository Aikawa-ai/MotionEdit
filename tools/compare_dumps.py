"""2つの npz ダンプ(blender_dump.py / proto_motion.py dump)を比較する。

  python tools/compare_dumps.py a.npz b.npz [--fbx-to-blender] [--a-range s e] [--b-range s e]
--fbx-to-blender: a が自前FK(FBX座標 Y-up)で b が Blender(Z-up) のとき a を (x,-z,y) に変換して比較。
終了コード: 位置最大誤差 > --tol (既定 1e-4 m) なら 1。
"""
import sys
import numpy as np
args = sys.argv[1:]
conv = '--fbx-to-blender' in args
tol = 1e-4
if '--tol' in args: tol = float(args[args.index('--tol') + 1])
def rng(flag):
    if flag in args:
        i = args.index(flag); return int(args[i + 1]), int(args[i + 2])
a = np.load(args[0]); b = np.load(args[1])
an = list(a['names']); bn = list(b['names'])
common = [n for n in an if n in bn]
pa = a['pos'][:, [an.index(n) for n in common]]; pb = b['pos'][:, [bn.index(n) for n in common]]
ra = rng('--a-range'); rb = rng('--b-range')
if ra: pa = pa[ra[0]:ra[1] + 1]
if rb: pb = pb[rb[0]:rb[1] + 1]
if conv:
    pa = np.stack([pa[..., 0], -pa[..., 2], pa[..., 1]], -1)
print('bones a=%d b=%d common=%d frames a=%d b=%d' % (len(an), len(bn), len(common), len(pa), len(pb)))
if len(pa) != len(pb):
    print('FRAME COUNT MISMATCH'); sys.exit(1)
d = np.linalg.norm(pa - pb, axis=-1)
i = np.unravel_index(d.argmax(), d.shape)
print('max pos err %.3g m at frame %d bone %s ; mean %.3g' % (d.max(), i[0], common[i[1]], d.mean()))
sys.exit(0 if d.max() <= tol else 1)
