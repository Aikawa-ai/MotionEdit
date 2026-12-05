"""設計検証用プロトタイプ: FBX → モーション配列(ローカルTRS) → FK(ワールド関節位置)。

docs/design.md の数式(ローカル行列合成・オイラー順・PreRotation)を実ファイルで検証するためのもの。
実装者は motionedit/core に清書すること(このファイルは参照用)。
  python tools/proto_motion.py dump in.fbx out.npz      … 自前FKでワールド関節位置を書き出す
  python tools/proto_motion.py cut in.fbx out.fbx s e   … カーブ配列の差し替えのみでカット(方式検証)
"""
from __future__ import annotations
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fbxbin
from fbxbin import KTIME_PER_SEC

ORDERS = ['XYZ', 'XZY', 'YZX', 'YXZ', 'ZXY', 'ZYX']


def euler_to_mat(deg, order='XYZ'):
    """deg[...,3](X,Y,Z角) → 回転行列[...,3,3]。FBXの順序 'XYZ' は X→Y→Z の順に適用 = Rz·Ry·Rx (列ベクトル)。"""
    r = np.radians(np.asarray(deg, float)); c = np.cos(r); s = np.sin(r)
    o = np.ones(r.shape[:-1]); z = np.zeros(r.shape[:-1])
    m = {
        'X': np.stack([o, z, z, z, c[..., 0], -s[..., 0], z, s[..., 0], c[..., 0]], -1),
        'Y': np.stack([c[..., 1], z, s[..., 1], z, o, z, -s[..., 1], z, c[..., 1]], -1),
        'Z': np.stack([c[..., 2], -s[..., 2], z, s[..., 2], c[..., 2], z, z, z, o], -1),
    }
    m = {k: v.reshape(r.shape[:-1] + (3, 3)) for k, v in m.items()}
    out = m[order[0]]
    for a in order[1:]:
        out = m[a] @ out
    return out


def _name(s):
    return s.split('\x00\x01')[0]


def _p70(node):
    out = {}
    p = node.find('Properties70')
    if p is not None:
        for c in p.children:
            v = c.values(); out[v[0]] = v[4:] if len(v) > 5 else (v[4] if len(v) == 5 else None)
    return out


class Clip:
    pass


def load(path):
    fb = fbxbin.read(path)
    objs = fb.find('Objects')
    by = {o.values()[0]: o for o in objs.children}
    conns = [c.values() for c in fb.find('Connections').children]
    gs = _p70(fb.find('GlobalSettings'))
    models = [i for i, o in by.items() if o.name == 'Model']
    parent = {}
    for c in conns:
        if c[0] == 'OO' and c[1] in by and by[c[1]].name == 'Model' and (c[2] == 0 or (c[2] in by and by[c[2]].name == 'Model')):
            parent[c[1]] = c[2]
    # 親が先に来るよう並べる
    order = []; seen = set()
    def visit(i):
        if i in seen or i == 0: return
        if parent.get(i, 0): visit(parent[i])
        seen.add(i); order.append(i)
    for i in models: visit(i)
    idx = {m: k for k, m in enumerate(order)}
    cl = Clip(); cl.fb = fb; cl.by = by
    cl.ids = order
    cl.names = [_name(by[i].values()[1]) for i in order]
    cl.subs = [by[i].values()[2] for i in order]
    cl.parents = np.array([idx.get(parent.get(i, 0), -1) for i in order])
    P = [_p70(by[i]) for i in order]
    g = lambda p, k, d: np.array(p.get(k, d), float)
    cl.rest_t = np.array([g(p, 'Lcl Translation', [0, 0, 0]) for p in P])
    cl.rest_r = np.array([g(p, 'Lcl Rotation', [0, 0, 0]) for p in P])
    cl.rest_s = np.array([g(p, 'Lcl Scaling', [1, 1, 1]) for p in P])
    active = [bool(p.get('RotationActive', 0)) for p in P]
    cl.order = [ORDERS[p.get('RotationOrder', 0)] if a else 'XYZ' for p, a in zip(P, active)]
    cl.pre = np.array([euler_to_mat(g(p, 'PreRotation', [0, 0, 0])) if a else np.eye(3) for p, a in zip(P, active)])
    cl.post = np.array([euler_to_mat(g(p, 'PostRotation', [0, 0, 0])) if a else np.eye(3) for p, a in zip(P, active)])
    for k in ('RotationOffset', 'RotationPivot', 'ScalingOffset', 'ScalingPivot'):
        if any(np.abs(g(p, k, [0, 0, 0])).max() > 0 for p in P):
            raise ValueError('ピボット/オフセット付きボーンは未対応: ' + k)
    tm = gs.get('TimeMode', 0)
    table = {1: 120, 2: 100, 3: 60, 4: 50, 5: 48, 6: 30, 7: 30, 8: 29.97002997, 9: 29.97002997, 10: 25, 11: 24, 12: 1000, 13: 23.976, 15: 96, 16: 72, 17: 59.94}
    cl.fps = float(gs['CustomFrameRate']) if tm == 14 else float(table.get(tm, 30))
    # カーブ収集: (model, 'Lcl Translation'|...) → {X,Y,Z: curve node}
    cn = {}; curves = {}
    for c in conns:
        if c[0] != 'OP' or c[1] not in by: continue
        if by[c[1]].name == 'AnimationCurveNode' and c[2] in idx: cn[c[1]] = (idx[c[2]], c[3])
    for c in conns:
        if c[0] == 'OP' and c[1] in by and by[c[1]].name == 'AnimationCurve' and c[2] in cn:
            curves[cn[c[2]] + (c[3][-1],)] = by[c[1]]
    cl.curves = curves
    tick = KTIME_PER_SEC / cl.fps
    f0 = min(int(np.rint(c.find('KeyTime').values()[0][0] / tick)) for c in curves.values())
    f1 = max(int(np.rint(c.find('KeyTime').values()[0][-1] / tick)) for c in curves.values())
    n = f1 - f0 + 1; cl.f0 = f0; cl.n = n
    B = len(order)
    cl.T = np.repeat(cl.rest_t[None], n, 0); cl.R = np.repeat(cl.rest_r[None], n, 0); cl.S = np.repeat(cl.rest_s[None], n, 0)
    tgt = {'Lcl Translation': cl.T, 'Lcl Rotation': cl.R, 'Lcl Scaling': cl.S}
    frames = np.arange(f0, f1 + 1)
    for (b, prop, ax), c in curves.items():
        kt = c.find('KeyTime').values()[0] / tick; kv = c.find('KeyValueFloat').values()[0].astype(float)
        tgt[prop][:, b, 'XYZ'.index(ax)] = np.interp(frames, kt, kv)   # 線形補間(ベイク済み前提)
    return cl


def local_rot(cl):
    """親空間でのローカル回転行列 G[F,B,3,3] = Rpre · R(euler) · Rpost^-1"""
    G = np.empty((cl.n, len(cl.ids), 3, 3))
    for b in range(len(cl.ids)):
        G[:, b] = cl.pre[b] @ euler_to_mat(cl.R[:, b], cl.order[b]) @ cl.post[b].T
    return G


def fk(cl):
    G = local_rot(cl); F, B = G.shape[:2]
    WR = np.empty_like(G); WP = np.empty((F, B, 3))
    for b in range(B):
        p = cl.parents[b]
        L = G[:, b] * cl.S[:, b][:, None, :]      # R·S
        if p < 0:
            WR[:, b] = L; WP[:, b] = cl.T[:, b]
        else:
            WR[:, b] = WR[:, p] @ L
            WP[:, b] = WP[:, p] + np.einsum('fij,fj->fi', WR[:, p], cl.T[:, b])
    return WP, WR


def cut_inplace(src, dst, start, end):
    """方式検証: 既存AnimationCurveの配列だけを差し替える(オブジェクト/接続は不変)。"""
    cl = load(src); fb = cl.fb
    tick = KTIME_PER_SEC / cl.fps
    n = end - start + 1
    times = np.rint(np.arange(n) * tick).astype(np.int64)
    frames = np.arange(start, end + 1)
    for o in cl.by.values():
        if o.name != 'AnimationCurve': continue
        kt = o.find('KeyTime'); kv = o.find('KeyValueFloat')
        v = np.interp(frames, kt.values()[0] / tick - 0.0, kv.values()[0].astype(float))
        kt.set_props([('l', times)]); kv.set_props([(kv.typecodes(), v)])
        o.find('KeyAttrRefCount').set_props([('i', np.array([n], np.int32))])
    stop = int(times[-1])
    def setp(node, key, val):
        p = node.find('Properties70')
        for c in (p.children if p else []):
            pr = list(zip(c.typecodes(), c.values()))
            if pr[0][1] == key:
                pr[4] = (pr[4][0], val); c.set_props(pr)
    setp(fb.find('GlobalSettings'), 'TimeSpanStart', 0); setp(fb.find('GlobalSettings'), 'TimeSpanStop', stop)
    for o in cl.by.values():
        if o.name == 'AnimationStack':
            for k in ('LocalStart', 'ReferenceStart'): setp(o, k, 0)
            for k in ('LocalStop', 'ReferenceStop'): setp(o, k, stop)
    tk = fb.find('Takes')
    for t in (tk.find_all('Take') if tk else []):
        for k in ('LocalTime', 'ReferenceTime'):
            if t.find(k): t.find(k).set_props([('L', 0), ('L', stop)])
    fbxbin.write(fb, dst)


if __name__ == '__main__':
    if sys.argv[1] == 'dump':
        cl = load(sys.argv[2]); WP, WR = fk(cl)
        np.savez(sys.argv[3], names=np.array(cl.names), pos=WP, rot=WR, fps=cl.fps, f0=cl.f0, parents=cl.parents)
        print('frames', cl.n, 'bones', len(cl.names), 'fps', cl.fps)
    elif sys.argv[1] == 'cut':
        cut_inplace(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
