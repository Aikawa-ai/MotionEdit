"""FBXファイル群を解析して要約を出力する(標準ライブラリ+numpyのみ)。

使い方:
  python tools/analyze_fbx.py [--json out.json] [--tree] a.fbx b.fbx ...
入力ファイルは読み取り専用で開く。出力は標準出力(UTF-8)と任意のJSONのみ。
"""
from __future__ import annotations
import sys, os, json, hashlib, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fbxbin
from fbxbin import KTIME_PER_SEC

TIME_MODES = {0: 'Default', 1: '120', 2: '100', 3: '60', 4: '50', 5: '48', 6: '30', 7: '30drop', 8: 'NTSC drop',
              9: 'NTSC full(29.97)', 10: 'PAL(25)', 11: '24', 12: '1000', 13: 'Film full(23.976)', 14: 'Custom',
              15: '96', 16: '72', 17: '59.94'}
ROT_ORDERS = ['XYZ', 'XZY', 'YZX', 'YXZ', 'ZXY', 'ZYX', 'SphericXYZ']
PIVOT_PROPS = ['PreRotation', 'PostRotation', 'RotationOffset', 'RotationPivot', 'ScalingOffset', 'ScalingPivot',
               'GeometricTranslation', 'GeometricRotation', 'GeometricScaling']


def split_name(s):
    """'Name\\0\\1Class' → (Name, Class)"""
    if '\x00\x01' in s:
        a, b = s.split('\x00\x01', 1); return a, b
    return s, ''


def props70(node):
    out = collections.OrderedDict()
    p = node.find('Properties70') if node is not None else None
    if p is None:
        return out
    for c in p.children:
        v = c.values()
        out[v[0]] = {'type': v[1], 'sub': v[2], 'flags': v[3], 'value': v[4:] if len(v) != 5 else v[4]}
    return out


def pv(p, key, default=None):
    return p[key]['value'] if key in p else default


def analyze(path):
    r = collections.OrderedDict()
    r['file'] = path
    r['size'] = os.path.getsize(path)
    with open(path, 'rb') as f:
        raw = f.read()
    r['sha1'] = hashlib.sha1(raw).hexdigest()[:12]
    if raw[:21] != fbxbin.MAGIC:
        r['format'] = 'ASCII' if b'FBXHeaderExtension' in raw[:4096] else 'unknown'
        return r
    r['format'] = 'binary'
    fb = fbxbin.read(path)
    r['version'] = fb.version
    r['offset_bits'] = 64 if fb.version >= 7500 else 32
    r['top_nodes'] = [n.name for n in fb.nodes]
    r['footer'] = {'style': fb.foot_style, 'pad': fb.foot_pad, 'len': len(fb.foot_raw), 'foot_id': fb.foot_id.hex()}
    hdr = fb.find('FBXHeaderExtension')
    r['creator'] = hdr.find('Creator').values()[0] if hdr and hdr.find('Creator') else None
    r['header_children'] = [c.name for c in hdr.children] if hdr else []
    hp = props70(hdr.find('SceneInfo')) if hdr and hdr.find('SceneInfo') else {}
    r['app'] = {k: pv(hp, k) for k in hp if 'Application' in k}
    for nm in ('FileId', 'CreationTime', 'Creator'):
        n = fb.find(nm)
        if n is not None:
            v = n.values()[0]
            r['top_' + nm] = v.hex() if isinstance(v, bytes) else v
    gs = props70(fb.find('GlobalSettings'))
    r['global'] = {k: pv(gs, k) for k in gs}
    tm = pv(gs, 'TimeMode')
    r['time_mode'] = '%s(%s)' % (tm, TIME_MODES.get(tm, '?'))
    fps = pv(gs, 'CustomFrameRate') if tm == 14 else None
    r['fps_custom'] = fps
    defs = fb.find('Definitions')
    r['definitions'] = {}
    if defs is not None:
        c = defs.find('Count'); r['definitions_count'] = c.values()[0] if c else None
        for ot in defs.find_all('ObjectType'):
            cn = ot.find('Count'); r['definitions'][ot.values()[0]] = (cn.values()[0] if cn else None, bool(ot.find('PropertyTemplate')))
    objs = fb.find('Objects')
    by_id = {}
    counts = collections.Counter()
    for o in objs.children:
        v = o.values()
        name, cls = split_name(v[1]) if len(v) > 1 else ('', '')
        sub = v[2] if len(v) > 2 else ''
        by_id[v[0]] = (o, name, sub)
        counts['%s/%s' % (o.name, sub)] += 1
    r['object_counts'] = dict(counts)
    r['object_total'] = len(objs.children)
    ids = [k for k in by_id]
    r['id_range'] = [int(min(ids)), int(max(ids))] if ids else None
    # connections
    conns = fb.find('Connections')
    oo = collections.defaultdict(list); op = collections.defaultdict(list); ctypes = collections.Counter()
    parent_of = {}
    for c in conns.children:
        v = c.values(); ctypes[v[0]] += 1
        if v[0] == 'OO':
            oo[v[2]].append(v[1]); parent_of.setdefault(v[1], []).append(v[2])
        elif v[0] == 'OP':
            op[v[2]].append((v[1], v[3]))
    r['connection_types'] = dict(ctypes)
    r['connection_total'] = len(conns.children)
    dangling = [v for c in conns.children for v in c.values()[1:3] if v != 0 and v not in by_id]
    r['dangling_connection_ids'] = len(dangling)
    # models
    models = collections.OrderedDict()
    for oid, (o, name, sub) in by_id.items():
        if o.name != 'Model':
            continue
        p = props70(o)
        par = [x for x in parent_of.get(oid, []) if x == 0 or (x in by_id and by_id[x][0].name == 'Model')]
        models[oid] = {'name': name, 'sub': sub, 'parent': par[0] if par else None, 'props': p}
    def mname(i):
        return 'ROOT' if i == 0 else models[i]['name'] if i in models else str(i)
    r['models'] = []
    for oid, m in models.items():
        p = m['props']
        e = collections.OrderedDict(id=int(oid), name=m['name'], sub=m['sub'], parent=mname(m['parent']) if m['parent'] is not None else None)
        for k in ('Lcl Translation', 'Lcl Rotation', 'Lcl Scaling'):
            e[k] = [round(float(x), 6) for x in pv(p, k)] if k in p else None
        e['RotationOrder'] = pv(p, 'RotationOrder'); e['RotationActive'] = pv(p, 'RotationActive'); e['InheritType'] = pv(p, 'InheritType')
        for k in PIVOT_PROPS:
            if k in p:
                e[k] = [round(float(x), 6) for x in pv(p, k)]
        e['other_props'] = [k for k in p if k not in ('Lcl Translation', 'Lcl Rotation', 'Lcl Scaling', 'RotationOrder', 'RotationActive', 'InheritType') and k not in PIVOT_PROPS]
        e['prop_flags'] = {k: p[k]['flags'] for k in ('Lcl Translation', 'Lcl Rotation', 'Lcl Scaling') if k in p}
        r['models'].append(e)
    # animation
    stacks = []
    for oid, (o, name, sub) in by_id.items():
        if o.name == 'AnimationStack':
            p = props70(o)
            layers = [x for x in oo.get(oid, []) if x in by_id and by_id[x][0].name == 'AnimationLayer']
            stacks.append({'id': int(oid), 'name': name, 'props': {k: pv(p, k) for k in p}, 'layers': [(int(l), by_id[l][1]) for l in layers],
                           'sentinel': o.sentinel, 'children': [c.name for c in o.children]})
    r['stacks'] = stacks
    r['layers'] = [{'id': int(oid), 'name': name, 'sentinel': o.sentinel, 'children': [c.name for c in o.children], 'props': {k: pv(props70(o), k) for k in props70(o)}}
                   for oid, (o, name, sub) in by_id.items() if o.name == 'AnimationLayer']
    takes = fb.find('Takes')
    r['takes'] = None
    if takes is not None:
        t = {'Current': takes.find('Current').values()[0] if takes.find('Current') else None, 'takes': []}
        for tk in takes.find_all('Take'):
            t['takes'].append({'name': tk.values()[0], **{c.name: [x if not isinstance(x, bytes) else x.hex() for x in c.values()] for c in tk.children}})
        r['takes'] = t
    # curve nodes
    cn_target = {}  # curvenode id -> (model id, prop name)
    for dst, lst in op.items():
        for src, prop in lst:
            if src in by_id and by_id[src][0].name == 'AnimationCurveNode':
                cn_target.setdefault(src, []).append((dst, prop))
    curve_of = collections.defaultdict(dict)  # curvenode id -> channel -> curve id
    for dst, lst in op.items():
        for src, prop in lst:
            if src in by_id and by_id[src][0].name == 'AnimationCurve':
                curve_of[dst][prop] = src
    bones = collections.OrderedDict()
    key_stats = collections.Counter(); dt_stats = collections.Counter(); first_last = set()
    attr_flags = collections.Counter(); kv_types = collections.Counter(); kt_enc = collections.Counter(); curve_children = collections.Counter()
    cn_names = collections.Counter(); cn_layers = collections.Counter(); unattached = 0; maxdev = 0.0
    cn_defaults_mismatch = 0
    for cid, (o, name, sub) in by_id.items():
        if o.name != 'AnimationCurveNode':
            continue
        cn_names[name] += 1
        cn_layers[len([x for x in parent_of.get(cid, []) if x in by_id and by_id[x][0].name == 'AnimationLayer'])] += 1
        tg = cn_target.get(cid)
        if not tg:
            unattached += 1; continue
        for mid, prop in tg:
            b = bones.setdefault(mid, {})
            ch = {}
            for chan, cu in sorted(curve_of.get(cid, {}).items()):
                cnode = by_id[cu][0]
                kt = cnode.find('KeyTime').values()[0]; kvn = cnode.find('KeyValueFloat'); kv = kvn.values()[0]
                ch[chan] = len(kt)
                key_stats[len(kt)] += 1
                kv_types[kvn.typecodes()] += 1
                curve_children[','.join(c.name for c in cnode.children)] += 1
                for a in cnode.find('KeyTime').array_encodings() + kvn.array_encodings():
                    kt_enc['%s enc=%d' % (a[0], a[2])] += 1
                if len(kt) > 1:
                    d = np.diff(kt)
                    for x in np.unique(d):
                        dt_stats[int(x)] += int((d == x).sum())
                first_last.add((int(kt[0]), int(kt[-1])))
                fl = cnode.find('KeyAttrFlags'); rc = cnode.find('KeyAttrRefCount'); df = cnode.find('KeyAttrDataFloat')
                if fl is not None:
                    attr_flags['flags=%s data=%s ref=%s' % (list(map(int, fl.values()[0])), [round(float(x), 4) for x in df.values()[0]] if df else None,
                                                             'N' if rc is not None and list(rc.values()[0]) == [len(kt)] else list(map(int, rc.values()[0])) if rc else None)] += 1
            b[prop] = ch
    r['curve_nodes'] = {'count': sum(cn_names.values()), 'names': dict(cn_names), 'layers_per_node': dict(cn_layers), 'unattached': unattached}
    r['key_count_hist'] = {int(k): v for k, v in key_stats.items()}
    r['key_dt_hist'] = {int(k): v for k, v in sorted(dt_stats.items())}
    r['key_first_last'] = sorted(first_last)
    r['key_attr'] = dict(attr_flags)
    r['key_value_types'] = dict(kv_types); r['array_encodings'] = dict(kt_enc); r['curve_children'] = dict(curve_children)
    # fps estimation
    if dt_stats:
        dt = max(dt_stats, key=dt_stats.get)
        r['fps_from_keys'] = KTIME_PER_SEC / dt
    r['animated'] = collections.OrderedDict()
    for mid, b in bones.items():
        r['animated'][mname(mid) if mid in models else '%s#%d' % (by_id[mid][0].name if mid in by_id else '?', mid)] = \
            {p: ''.join(k.replace('d|', '') for k in ch) + ':%s' % (sorted(set(ch.values())) if ch else []) for p, ch in b.items()}
    limb = [m for m in r['models'] if m['sub'] == 'LimbNode']
    r['n_limb'] = len(limb); r['n_limb_animated'] = len([m for m in limb if m['name'] in r['animated']])
    r['limb_not_animated'] = [m['name'] for m in limb if m['name'] not in r['animated']]
    r['has_mesh'] = any(k.startswith('Geometry/') for k in counts); r['has_skin'] = any(k.startswith('Deformer/') for k in counts)
    # sentinel quirks: 子なしでヌル終端を持つノード名
    quirk = collections.Counter()
    def walk(n, depth):
        if n.sentinel and not n.children:
            quirk[n.name] += 1
        for c in n.children:
            walk(c, depth + 1)
    for n in fb.nodes:
        walk(n, 0)
    r['childless_with_sentinel'] = dict(quirk)
    runs = []
    for o in objs.children:
        if runs and runs[-1][0] == o.name:
            runs[-1][1] += 1
        else:
            runs.append([o.name, 1])
    pat = collections.Counter('%s' % n for n, c in runs)
    r['objects_order_runs'] = len(runs); r['objects_first_types'] = [n for n, c in runs[:6]]
    r['anim_objects_contiguous_tail'] = all(o.name.startswith('Animation') for o in objs.children[[i for i, o in enumerate(objs.children) if o.name.startswith('Animation')][0]:]) if any(o.name.startswith('Animation') for o in objs.children) else None
    return r


def tree(path, maxdepth=3, maxchildren=12):
    fb = fbxbin.read(path)
    def show(n, d):
        vals = []
        for t, v in zip(n.typecodes(), n.values()):
            if isinstance(v, np.ndarray):
                vals.append('%s[%d]' % (t, len(v)))
            elif isinstance(v, bytes):
                vals.append('R(%d)' % len(v))
            else:
                vals.append(repr(v)[:60])
        print('  ' * d + n.name + ': ' + ', '.join(vals) + ('  [sentinel,no children]' if n.sentinel and not n.children else ''))
        if d < maxdepth:
            for c in n.children[:maxchildren]:
                show(c, d + 1)
            if len(n.children) > maxchildren:
                print('  ' * (d + 1) + '... (+%d)' % (len(n.children) - maxchildren))
    for n in fb.nodes:
        show(n, 0)


def default(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, bytes): return o.hex()
    return str(o)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    args = sys.argv[1:]; jpath = None; do_tree = False; full = False
    if '--json' in args:
        i = args.index('--json'); jpath = args[i + 1]; del args[i:i + 2]
    if '--tree' in args:
        args.remove('--tree'); do_tree = True
    if '--full' in args:
        args.remove('--full'); full = True
    res = []
    for p in args:
        if do_tree:
            print('=====', p); tree(p); continue
        r = analyze(p); res.append(r)
        print('=====', p)
        for k, v in r.items():
            if k == 'models' and not full:
                print('models: %d (subtypes: %s)' % (len(v), dict(collections.Counter(m['sub'] for m in v)))); continue
            if k == 'animated' and not full:
                kinds = collections.Counter(json.dumps(x, ensure_ascii=False) for x in v.values())
                print('animated: %d models; patterns: %s' % (len(v), dict(kinds))); continue
            print('%s: %s' % (k, json.dumps(v, ensure_ascii=False, default=default)))
    if jpath:
        with open(jpath, 'w', encoding='utf-8') as f:
            json.dump(res, f, ensure_ascii=False, indent=1, default=default)
