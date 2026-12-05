"""Blenderオラクル: FBXをインポートし、全フレームのボーンのワールド位置/回転を npz に書き出す。

  blender -b --factory-startup --python-exit-code 1 --python tools/blender_dump.py -- in.fbx out.npz
出力 npz:
  names[B]            ボーン名
  pos[F,B,3]          ボーンheadのワールド位置 (Blender座標: Z-up, m)
  rot[F,B,3,3]        ボーンのワールド回転行列
  obj_names / obj_pos[F,O,3]  アーマチュア等オブジェクトのワールド位置
  fps, frame_start, frame_end
Blenderは実行時依存ではなくテスト専用。
"""
import sys
import bpy
import numpy as np

argv = sys.argv[sys.argv.index('--') + 1:]
src, dst = argv[0], argv[1]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=src, use_anim=True, automatic_bone_orientation=False,
                         ignore_leaf_bones=False, anim_offset=1.0)
scene = bpy.context.scene
arms = [o for o in scene.objects if o.type == 'ARMATURE']
if len(arms) != 1:
    raise RuntimeError('アーマチュアが1つではありません: %d' % len(arms))
arm = arms[0]
if arm.animation_data is None or arm.animation_data.action is None:
    raise RuntimeError('アニメーションがありません')
ranges = [o.animation_data.action.frame_range for o in scene.objects if o.animation_data and o.animation_data.action]
first = min(r[0] for r in ranges); last = max(r[1] for r in ranges)
f0 = int(round(first)); f1 = int(round(last))
names = [b.name for b in arm.pose.bones]
objs = list(scene.objects)
pos = np.zeros((f1 - f0 + 1, len(names), 3)); rot = np.zeros((f1 - f0 + 1, len(names), 3, 3))
opos = np.zeros((f1 - f0 + 1, len(objs), 3))
for k, f in enumerate(range(f0, f1 + 1)):
    scene.frame_set(f)
    bpy.context.view_layer.update()
    mw = arm.matrix_world
    for j, b in enumerate(arm.pose.bones):
        m = mw @ b.matrix
        pos[k, j] = m.translation
        rot[k, j] = np.array(m.to_3x3().normalized())
    for j, o in enumerate(objs):
        opos[k, j] = o.matrix_world.translation
actions = sorted({o.animation_data.action.name for o in scene.objects
                  if o.animation_data and o.animation_data.action})
np.savez(dst, names=np.array(names), pos=pos, rot=rot, actions=np.array(actions), obj_names=np.array([o.name for o in objs]), obj_pos=opos,
         fps=scene.render.fps / scene.render.fps_base, frame_start=f0, frame_end=f1,
         first=float(first), last=float(last))
print('DUMP_OK frames=%d bones=%d fps=%s range=%s..%s' % (len(pos), len(names), scene.render.fps / scene.render.fps_base, first, last))
