"""1対N 一括つなぎモーション生成(batch_transition.py)の単体テスト。

外部ファイル・GPU 不要(合成 SOMA 骨格 + モック生成器 + 一時 BVH ファイル)で完結する。
"""
from __future__ import annotations

import dataclasses
import os
import tempfile
import unittest

import numpy as np

from motionedit.core import anim_writer, bvh, ops, soma
from motionedit.core import batch_transition as bt
from motionedit.core import sequence as sq
from motionedit.core.errors import OutputPathError
from motionedit.core.gen import GapRequest, GenResult, GenStore
from motionedit.core.motion import MotionClip, fk, load_clip
from motionedit.core.rotation import axis_angle_quat, euler_to_quat, quat_conj, quat_mul, quat_to_euler
from motionedit.core.skeleton import Skeleton
from motionedit.core.soma import SOMA_MODEL_JOINTS, SomaRef


# ---------------------------------------------------------------- 合成 SOMA フィクスチャ

# SOMA_MODEL_JOINTS 全 30 関節を現実的な人体階層で定義: (name, parent_name, local_pos_m, rest_axis_deg)
_SYNTH_SOMA_TREE: tuple[tuple[str, str | None, tuple[float, float, float], tuple[float, float, float]], ...] = (
    ("Hips", None, (0.0, 0.95, 0.0), (0.0, 0.0, 0.0)),
    ("Spine1", "Hips", (0.0, 0.12, 0.0), (5.0, 0.0, 0.0)),
    ("Spine2", "Spine1", (0.0, 0.14, 0.0), (-3.0, 0.0, 0.0)),
    ("Chest", "Spine2", (0.0, 0.15, 0.0), (0.0, 0.0, 0.0)),
    ("Neck1", "Chest", (0.0, 0.14, 0.0), (0.0, 0.0, 0.0)),
    ("Neck2", "Neck1", (0.0, 0.06, 0.0), (0.0, 0.0, 0.0)),
    ("Head", "Neck2", (0.0, 0.08, 0.0), (0.0, 0.0, 0.0)),
    ("Jaw", "Head", (0.0, -0.04, 0.05), (0.0, 0.0, 0.0)),
    ("LeftEye", "Head", (0.03, 0.05, 0.07), (0.0, 0.0, 0.0)),
    ("RightEye", "Head", (-0.03, 0.05, 0.07), (0.0, 0.0, 0.0)),
    ("LeftShoulder", "Chest", (0.08, 0.10, 0.0), (0.0, 0.0, -15.0)),
    ("LeftArm", "LeftShoulder", (0.12, 0.0, 0.0), (0.0, 0.0, -10.0)),
    ("LeftForeArm", "LeftArm", (0.26, 0.0, 0.0), (0.0, 10.0, 0.0)),
    ("LeftHand", "LeftForeArm", (0.24, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ("LeftHandThumbEnd", "LeftHand", (0.05, -0.02, 0.04), (0.0, 0.0, 0.0)),
    ("LeftHandMiddleEnd", "LeftHand", (0.10, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ("RightShoulder", "Chest", (-0.08, 0.10, 0.0), (0.0, 0.0, 15.0)),
    ("RightArm", "RightShoulder", (-0.12, 0.0, 0.0), (0.0, 0.0, 10.0)),
    ("RightForeArm", "RightArm", (-0.26, 0.0, 0.0), (0.0, -10.0, 0.0)),
    ("RightHand", "RightForeArm", (-0.24, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ("RightHandThumbEnd", "RightHand", (-0.05, -0.02, 0.04), (0.0, 0.0, 0.0)),
    ("RightHandMiddleEnd", "RightHand", (-0.10, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ("LeftLeg", "Hips", (0.10, -0.06, 0.0), (0.0, 0.0, 2.0)),
    ("LeftShin", "LeftLeg", (0.0, -0.42, 0.0), (0.0, 0.0, 0.0)),
    ("LeftFoot", "LeftShin", (0.0, -0.40, 0.0), (0.0, 0.0, 0.0)),
    ("LeftToeBase", "LeftFoot", (0.0, -0.07, 0.14), (0.0, 0.0, 0.0)),
    ("RightLeg", "Hips", (-0.10, -0.06, 0.0), (0.0, 0.0, -2.0)),
    ("RightShin", "RightLeg", (0.0, -0.42, 0.0), (0.0, 0.0, 0.0)),
    ("RightFoot", "RightShin", (0.0, -0.40, 0.0), (0.0, 0.0, 0.0)),
    ("RightToeBase", "RightFoot", (0.0, -0.07, 0.14), (0.0, 0.0, 0.0)),
)


def make_synth_soma_ref(model: str = "synth_v1") -> SomaRef:
    names = [row[0] for row in _SYNTH_SOMA_TREE]
    assert set(SOMA_MODEL_JOINTS).issubset(set(names))
    idx_map = {n: i for i, n in enumerate(names)}
    parents = [(-1 if row[1] is None else idx_map[row[1]]) for row in _SYNTH_SOMA_TREE]
    J = len(names)
    local7 = np.zeros((J, 7), dtype=np.float64)
    for j, (_, _, pos, euler_deg) in enumerate(_SYNTH_SOMA_TREE):
        q_wxyz = euler_to_quat(np.array(euler_deg, dtype=np.float64), "XYZ")
        local7[j, :3] = pos
        local7[j, 3:6] = q_wxyz[1:]
        local7[j, 6] = q_wxyz[0]
    return SomaRef.from_arrays(names, parents, local7, model=model)


def make_soma_clip(
    ref: SomaRef,
    path: str,
    *,
    n_frames: int = 20,
    fps: float = 30.0,
    unit_scale: float = 1.0,
    vel_xz: tuple[float, float] = (0.0, 0.04),
    start_xz: tuple[float, float] = (0.0, 0.0),
    yaw_deg: float = 0.0,
    yaw_rate_deg: float = 0.0,
    arm_amp_deg: float = 12.0,
    style: str = "bvh",
    with_root_null: bool = False,
) -> MotionClip:
    """合成 SOMA クリップを作る。

    style='bvh': W_rest == I (BVH と同じ零休止回転、OFFSET が world 差分)
    style='fbx': PreRotation 付き (W_rest == Ws_ref、FBX と同じボーン軸)
    """
    Pr, Wr = ref.world()
    sigma = float(unit_scale) / 100.0  # m per file unit
    inv_sigma = 1.0 / sigma

    names: list[str] = []
    kinds: list[str] = []
    parents: list[int] = []
    offset_idx = 0
    if with_root_null:
        names.append("Root")
        kinds.append("Null")
        parents.append(-1)
        offset_idx = 1

    for j, nm in enumerate(ref.names):
        names.append(nm)
        kinds.append("LimbNode")
        p = ref.parents[j]
        parents.append(0 if (p < 0 and with_root_null) else (-1 if p < 0 else p + offset_idx))

    B = len(names)
    rest_t = np.zeros((B, 3), dtype=np.float64)
    rest_r = np.zeros((B, 3), dtype=np.float64)
    rest_s = np.ones((B, 3), dtype=np.float64)
    pre_q = np.tile([1.0, 0.0, 0.0, 0.0], (B, 1))
    post_q = np.tile([1.0, 0.0, 0.0, 0.0], (B, 1))
    rot_orders = ["XYZ"] * B

    for j in range(ref.n_joints):
        bi = j + offset_idx
        p = ref.parents[j]
        if style == "bvh":
            # W_rest == I なので親からのワールド位置差分がそのまま OFFSET
            diff_m = Pr[j] if p < 0 else (Pr[j] - Pr[p])
            rest_t[bi] = diff_m * inv_sigma
        elif style == "fbx":
            # SOMA の local_pos / local_quat をそのまま FBX の rest_t / pre_q に入れる
            rest_t[bi] = ref.local_pos[j] * inv_sigma
            pre_q[bi] = ref.local_quat[j].copy()
            if j % 3 == 1:
                rot_orders[bi] = "ZXY"
        else:
            raise ValueError(style)

    sk = Skeleton(
        names=tuple(names),
        kinds=tuple(kinds),
        model_ids=tuple(range(1, B + 1)),
        parents=np.array(parents, dtype=np.int32),
        rest_t=rest_t,
        rest_r=rest_r,
        rest_s=rest_s,
        rot_order=tuple(rot_orders),
        pre_q=pre_q,
        post_q=post_q,
        has_pivot=np.zeros(B, dtype=bool),
        inherit_type=tuple(1 for _ in range(B)),
        up_axis=1,
        up_sign=1,
        front_axis=2,
        front_sign=1,
        coord_axis=0,
        coord_sign=1,
        unit_scale=float(unit_scale),
    )

    t = np.repeat(rest_t[None], n_frames, axis=0)
    r = np.repeat(rest_r[None], n_frames, axis=0)
    s = np.repeat(rest_s[None], n_frames, axis=0)
    animated = np.zeros((B, 3, 3), dtype=bool)
    curve_ids = np.zeros((B, 3, 3), dtype=np.int64)

    hips_i = offset_idx
    frames_f = np.arange(n_frames, dtype=np.float64)
    # ルート水平移動 + わずかな上下揺れ + ヨー回転
    t[:, hips_i, 0] = (start_xz[0] + frames_f * vel_xz[0]) * inv_sigma
    t[:, hips_i, 1] = (Pr[0, 1] + 0.02 * np.sin(frames_f * 0.3)) * inv_sigma
    t[:, hips_i, 2] = (start_xz[1] + frames_f * vel_xz[1]) * inv_sigma
    animated[hips_i, 0, :] = True

    yaw_rad = np.radians(yaw_deg + frames_f * yaw_rate_deg)
    for f in range(n_frames):
        qy = axis_angle_quat(np.array([0.0, 1.0, 0.0]), float(yaw_rad[f]))
        # Hips のローカル回転: style='fbx' でも pre_q[Hips] == I なのでそのまま適用
        q_loc = quat_mul(quat_conj(pre_q[hips_i]), qy)
        r[f, hips_i] = quat_to_euler(q_loc, rot_orders[hips_i])
    animated[hips_i, 1, :] = True

    # 腕・背骨を軽く振る
    im = sk.index_map()
    for bname, phase in (("Spine1", 0.0), ("LeftArm", 0.5), ("RightArm", 3.6), ("LeftLeg", 1.0), ("RightLeg", 4.1)):
        bi = im[bname]
        ang = arm_amp_deg * np.sin(frames_f * 0.25 + phase)
        r[:, bi, 0] = ang
        r[:, bi, 1] = 0.5 * ang
        animated[bi, 1, :] = True

    ap = os.path.abspath(path)
    return MotionClip(
        skeleton=sk,
        fps=float(fps),
        t=t,
        r=r,
        s=s,
        animated=animated,
        curve_ids=curve_ids,
        extras=[],
        source_path=ap,
        root_index=hips_i,
        warnings=[],
        input_paths=[ap],
    )


def make_non_soma_clip(path: str, n_frames: int = 20, fps: float = 30.0) -> MotionClip:
    """RGB MoCap / Mixamo 風の非 SOMA 骨格合成クリップ。"""
    sk = Skeleton(
        names=("mixamorig:Hips", "mixamorig:Spine"),
        kinds=("LimbNode", "LimbNode"),
        model_ids=(1, 2),
        parents=np.array([-1, 0], dtype=np.int32),
        rest_t=np.array([[0.0, 95.0, 0.0], [0.0, 20.0, 0.0]], dtype=np.float64),
        rest_r=np.zeros((2, 3), dtype=np.float64),
        rest_s=np.ones((2, 3), dtype=np.float64),
        rot_order=("XYZ", "XYZ"),
        pre_q=np.tile([1.0, 0.0, 0.0, 0.0], (2, 1)),
        post_q=np.tile([1.0, 0.0, 0.0, 0.0], (2, 1)),
        has_pivot=np.zeros(2, dtype=bool),
        inherit_type=(1, 1),
        up_axis=1, up_sign=1, front_axis=2, front_sign=1, coord_axis=0, coord_sign=1,
        unit_scale=1.0,
    )
    t = np.repeat(sk.rest_t[None], n_frames, axis=0)
    r = np.zeros((n_frames, 2, 3), dtype=np.float64)
    s = np.ones((n_frames, 2, 3), dtype=np.float64)
    return MotionClip(
        skeleton=sk, fps=fps, t=t, r=r, s=s,
        animated=np.ones((2, 3, 3), dtype=bool),
        curve_ids=np.zeros((2, 3, 3), dtype=np.int64),
        extras=[], source_path=os.path.abspath(path), root_index=0,
        input_paths=[os.path.abspath(path)],
    )


def mock_generate(req: GapRequest) -> GenResult:
    """モック生成器: context[-1] から target[0] へ V フレーム滑らかに補間(端点誤差 ≈ 0)。"""
    V = req.frames
    a = req.context[-1].astype(np.float64)
    b = req.target[0].astype(np.float64)
    qb = b[:, 3:].copy()
    flip = (a[:, 3:] * qb).sum(-1) < 0
    qb[flip] *= -1.0
    b2 = np.concatenate([b[:, :3], qb], axis=1)
    w = np.linspace(0.0, 1.0, V)[:, None, None]
    poses = (1.0 - w) * a[None] + w * b2[None]
    poses[..., 3:] /= np.linalg.norm(poses[..., 3:], axis=-1, keepdims=True)
    return GenResult(req, poses.astype(np.float32), np.zeros((V, 4), dtype=np.float32), {"mock": True})


def _rot_deg(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    d = np.linalg.norm(np.asarray(Ra, float) - np.asarray(Rb, float), axis=(-2, -1)) / (2.0 * np.sqrt(2.0))
    return np.degrees(2.0 * np.arcsin(np.clip(d, 0.0, 1.0)))


# ---------------------------------------------------------------- テスト本体

class TestValidateAndPaths(unittest.TestCase):
    def test_validate_config_valid_and_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = os.path.join(td, "out")
            mb_dir = os.path.join(td, "fake_mb")
            os.makedirs(mb_dir, exist_ok=True)
            base = bt.BatchConfig(
                src_path=os.path.join(td, "src.fbx"),
                targets=(bt.BatchTarget(os.path.join(td, "dst.fbx")),),
                out_dir=out_dir,
            )
            # 正常系
            bt.validate_config(base, mb_root=mb_dir)
            # BVH 元 + BVH 出力は OK
            bt.validate_config(
                bt.BatchConfig(
                    src_path=os.path.join(td, "src.bvh"),
                    targets=(bt.BatchTarget(os.path.join(td, "dst.bvh")),),
                    out_dir=out_dir,
                    output_ext=".bvh",
                ),
                mb_root=mb_dir,
            )
            # BVH 元 + FBX 出力は NG
            with self.assertRaises(ValueError):
                bt.validate_config(
                    bt.BatchConfig(
                        src_path=os.path.join(td, "src.bvh"),
                        targets=(bt.BatchTarget(os.path.join(td, "dst.bvh")),),
                        out_dir=out_dir,
                        output_ext=".fbx",
                    )
                )

            bad_cases = [
                {"gap": 0},
                {"gap": 18},
                {"gap": 60},
                {"gap": True},
                {"align": "yaw_only"},
                {"gap_targets": 0},
                {"gap_targets": 5},
                {"gap_targets": False},
                {"gap_travel": -0.1},
                {"gap_travel": 3.5},
                {"gap_travel": float("nan")},
                {"gap_travel": float("inf")},
                {"gap_travel": True},
                {"gap_variation": -1},
                {"gap_variation": 12},
                {"output_mode": "invalid_mode"},
                {"output_ext": ".obj"},
                {"output_ext": "fbx"},
                {"easing": "cubic"},
                {"targets": ()},
                {"targets": (bt.BatchTarget(os.path.join(td, "dst.fbx"), entry_frame=-1),)},
                {"targets": (bt.BatchTarget(os.path.join(td, "dst.txt")),)},
                {"src_exit_frame": -1},
                {"src_exit_frame": True},
                {"src_path": ""},
                {"src_path": os.path.join(td, "src.txt")},
                {"out_dir": ""},
                {"name_template": "{src}_{unknown}"},
                {"name_template": "{src"},
            ]
            for kw in bad_cases:
                with self.subTest(bad=kw):
                    cfg = bt.BatchConfig(**{**base.__dict__, **kw})
                    with self.assertRaises(ValueError):
                        bt.validate_config(cfg, mb_root=mb_dir)

            # out_dir がファイルそのもの
            existing_file = os.path.join(td, "not_a_dir.txt")
            with open(existing_file, "w", encoding="utf-8") as f:
                f.write("x")
            with self.assertRaises(ValueError):
                bt.validate_config(bt.BatchConfig(**{**base.__dict__, "out_dir": existing_file}))

            # MotionBricks フォルダ内への書き出し禁止 (引数指定)
            for forbidden in (mb_dir, os.path.join(mb_dir, "sub", "out")):
                with self.assertRaises(ValueError):
                    bt.validate_config(
                        bt.BatchConfig(**{**base.__dict__, "out_dir": forbidden}),
                        mb_root=mb_dir,
                    )

            # MotionBricks フォルダ内への書き出し禁止 (環境変数経由)
            old_env = os.environ.get("MOTIONEDIT_MB_ROOT")
            try:
                os.environ["MOTIONEDIT_MB_ROOT"] = mb_dir
                with self.assertRaises(ValueError):
                    bt.validate_config(bt.BatchConfig(**{**base.__dict__, "out_dir": os.path.join(mb_dir, "exports")}))
            finally:
                if old_env is None:
                    os.environ.pop("MOTIONEDIT_MB_ROOT", None)
                else:
                    os.environ["MOTIONEDIT_MB_ROOT"] = old_env

    def test_resolve_output_path_sanitize_dedup_and_input_protection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "idle.fbx")
            dst1 = os.path.join(td, "dir1", "walk.fbx")
            dst2 = os.path.join(td, "dir2", "walk.fbx")
            out_dir = os.path.join(td, "out")
            t1 = bt.BatchTarget(dst1, entry_frame=0)
            t2 = bt.BatchTarget(dst2, entry_frame=10)
            cfg = bt.BatchConfig(
                src_path=src,
                targets=(t1, t2),
                out_dir=out_dir,
                output_ext=".fbx",
                name_template="{src}_to_{dst}",
            )
            used: set[str] = set()
            p1 = bt.resolve_output_path(cfg, t1, used)
            p2 = bt.resolve_output_path(cfg, t2, used)
            self.assertEqual(os.path.basename(p1), "idle_to_walk.fbx")
            self.assertEqual(os.path.basename(p2), "idle_to_walk_2.fbx")
            self.assertNotEqual(os.path.normcase(p1), os.path.normcase(p2))

            # 禁止文字・予約名・拡張子重複・ドット入り名前のサニタイズ
            for raw, expected in (
                ("bad:name/with*chars?.fbx", "bad_name_with_chars_.fbx"),
                ("CON", "CON_.fbx"),
                ("nul.v1", "nul_.v1.fbx"),
                ("walk.v2", "walk.v2.fbx"),
                ("  ...  ", "transition.fbx"),
                ("../escape/clip.bvh", ".._escape_clip.fbx"),
            ):
                t_custom = bt.BatchTarget(dst1, out_name=raw)
                p = bt.resolve_output_path(cfg, t_custom, set())
                self.assertEqual(os.path.basename(p), expected)
                self.assertEqual(os.path.dirname(p), os.path.abspath(out_dir))

            # 出力先 == 入力フォルダかつテンプレート == {dst} / {src} でも絶対に入力パスと一致しない(overwrite=True でも)
            same_dir_dst = os.path.join(td, "walk.fbx")
            t_same = bt.BatchTarget(same_dir_dst)
            cfg_danger = bt.BatchConfig(
                src_path=src,
                targets=(t_same,),
                out_dir=td,
                output_ext=".fbx",
                name_template="{dst}",
                overwrite=True,
            )
            p_safe = bt.resolve_output_path(cfg_danger, t_same, set())
            self.assertNotEqual(os.path.normcase(p_safe), os.path.normcase(same_dir_dst))
            self.assertEqual(os.path.basename(p_safe), "walk_2.fbx")

            cfg_danger_src = bt.BatchConfig(
                src_path=src,
                targets=(t_same,),
                out_dir=td,
                output_ext=".fbx",
                name_template="{src}",
                overwrite=True,
            )
            p_safe_src = bt.resolve_output_path(cfg_danger_src, t_same, set())
            self.assertNotEqual(os.path.normcase(p_safe_src), os.path.normcase(src))
            self.assertEqual(os.path.basename(p_safe_src), "idle_2.fbx")


class TestPrepareAndFinalize(unittest.TestCase):
    def setUp(self) -> None:
        self.ref = make_synth_soma_ref()

    def test_prepare_transition_matches_sequence_gap_step(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src_p = os.path.join(td, "src.bvh")
            dst_p = os.path.join(td, "dst.bvh")
            out_dir = os.path.join(td, "out")
            src_clip = make_soma_clip(
                self.ref, src_p, n_frames=24, vel_xz=(0.01, 0.05), yaw_deg=15.0, yaw_rate_deg=1.0, style="fbx"
            )
            dst_clip = make_soma_clip(
                self.ref, dst_p, n_frames=22, vel_xz=(-0.02, 0.04), start_xz=(1.5, -0.7), yaw_deg=-40.0, style="fbx"
            )
            media = {os.path.abspath(src_p): src_clip, os.path.abspath(dst_p): dst_clip}

            cases = [
                dict(gap=16, align="position", gap_targets=4, gap_travel=1.0, gap_variation=0, exit_f=18, entry_f=3),
                dict(gap=24, align="position+yaw", gap_targets=2, gap_travel=1.5, gap_variation=5, exit_f=23, entry_f=0),
                dict(gap=40, align="none", gap_targets=1, gap_travel=0.0, gap_variation=11, exit_f=10, entry_f=6),
            ]
            for kw in cases:
                with self.subTest(**kw):
                    target = bt.BatchTarget(dst_p, entry_frame=kw["entry_f"])
                    cfg = bt.BatchConfig(
                        src_path=src_p,
                        targets=(target,),
                        out_dir=out_dir,
                        src_exit_frame=kw["exit_f"],
                        gap=kw["gap"],
                        align=kw["align"],
                        gap_targets=kw["gap_targets"],
                        gap_travel=kw["gap_travel"],
                        gap_variation=kw["gap_variation"],
                        output_ext=".bvh",
                    )
                    prep = bt.prepare_transition(
                        src_clip, dst_clip, cfg, target, self.ref, out_path=os.path.join(out_dir, "o.bvh")
                    )

                    seg_a = sq.Seg(1, os.path.abspath(src_p), 0, kw["exit_f"], src_clip.n_frames)
                    seg_b = sq.Seg(2, os.path.abspath(dst_p), kw["entry_f"], dst_clip.n_frames - 1, dst_clip.n_frames)
                    junc = sq.Junction(
                        gap=kw["gap"],
                        align=kw["align"],
                        gap_targets=kw["gap_targets"],
                        gap_travel=kw["gap_travel"],
                        gap_variation=kw["gap_variation"],
                    )
                    ares = sq.assemble(sq.SeqSpec((seg_a, seg_b), (junc,)), media, gens=GenStore(), soma_ref=self.ref)
                    ginfo = ares.gaps[0]
                    self.assertEqual(ginfo.status, "needed")
                    self.assertEqual(prep.request.key, ginfo.request.key)
                    np.testing.assert_allclose(prep.request.context, ginfo.request.context, atol=1e-6)
                    np.testing.assert_allclose(prep.request.target, ginfo.request.target, atol=1e-6)
                    self.assertAlmostEqual(prep.pinfo["distance_m"], ginfo.placement["distance_m"], places=6)
                    self.assertAlmostEqual(prep.pinfo["yaw_deg"], ginfo.placement["yaw_deg"], places=6)

    def test_unit_and_fps_auto_matching_and_soma_rejections(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src_p = os.path.join(td, "src_cm_30.bvh")
            dst_p = os.path.join(td, "dst_m_60.bvh")
            out_dir = os.path.join(td, "out")
            src_clip = make_soma_clip(self.ref, src_p, n_frames=16, fps=30.0, unit_scale=1.0, style="bvh")
            dst_clip = make_soma_clip(self.ref, dst_p, n_frames=31, fps=60.0, unit_scale=100.0, style="bvh")
            target = bt.BatchTarget(dst_p, entry_frame=4)
            cfg = bt.BatchConfig(src_path=src_p, targets=(target,), out_dir=out_dir, gap=20, output_ext=".bvh")

            prep = bt.prepare_transition(
                src_clip, dst_clip, cfg, target, self.ref, out_path=os.path.join(out_dir, "o.bvh")
            )
            self.assertAlmostEqual(prep.dst_aligned_clip.fps, 30.0, places=5)
            self.assertAlmostEqual(prep.dst_aligned_clip.skeleton.unit_scale, 1.0, places=5)
            self.assertTrue(len(prep.warnings) >= 2)
            self.assertTrue(np.isfinite(prep.request.context).all())
            self.assertTrue(np.isfinite(prep.request.target).all())

            # soma_ref=None は拒否
            with self.assertRaises(ValueError):
                bt.prepare_transition(src_clip, dst_clip, cfg, target, None, out_path=os.path.join(out_dir, "o.bvh"))

            # 元が 60fps / 120fps の SOMA BVH でも自動で 30 fps へリサンプリングして準備できる
            src_120 = make_soma_clip(self.ref, src_p, n_frames=61, fps=120.0, unit_scale=1.0, style="bvh")
            prep_120 = bt.prepare_transition(
                src_120, dst_clip, cfg, target, self.ref, out_path=os.path.join(out_dir, "o120.bvh")
            )
            self.assertAlmostEqual(prep_120.src_clip.fps, 30.0, places=5)
            self.assertEqual(prep_120.src_clip.n_frames, 16)

            # 休止姿勢の異なる FBX ターゲットは SOMA 非対応で拒否
            bad_dst_p = os.path.join(td, "bad_dst.fbx")
            bad_dst = make_soma_clip(self.ref, bad_dst_p, n_frames=16, fps=30.0, unit_scale=1.0, style="fbx")
            bad_dst.skeleton.rest_t[1] += np.array([0.0, 20.0, 0.0])  # 20 cm ずれ
            with self.assertRaises(ValueError):
                bt.prepare_transition(src_clip, bad_dst, cfg, bt.BatchTarget(bad_dst_p), self.ref, out_path=os.path.join(out_dir, "o.bvh"))

            # 範囲外の exit / entry フレームは拒否
            with self.assertRaises(ValueError):
                bt.prepare_transition(
                    src_clip, dst_clip,
                    bt.BatchConfig(**{**cfg.__dict__, "src_exit_frame": 99}),
                    target, self.ref, out_path=os.path.join(out_dir, "o.bvh"),
                )
            with self.assertRaises(ValueError):
                bt.prepare_transition(
                    src_clip, dst_clip, cfg,
                    bt.BatchTarget(dst_p, entry_frame=99),
                    self.ref, out_path=os.path.join(out_dir, "o.bvh"),
                )

    def test_soma_bvh_roundtrip_and_mixed_fbx_bvh(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 1) Root Null 付き & 直接 Hips ルートの SOMA BVH を実ファイル経由で往復検証
            for idx, (with_root, u_scale) in enumerate(((False, 1.0), (True, 1.0), (False, 100.0))):
                p = os.path.join(td, f"soma_{idx}.bvh")
                c = make_soma_clip(
                    self.ref, p, n_frames=14, unit_scale=u_scale,
                    vel_xz=(0.02, 0.03), yaw_deg=25.0, style="bvh", with_root_null=with_root,
                )
                bvh.save_bvh(c, p, overwrite=True)
                loaded = load_clip(p)
                self.assertIsNone(soma.soma_check(loaded, self.ref))
                poses = soma.fbx_to_soma(loaded, self.ref)
                back = soma.soma_to_clip(poses, loaded, self.ref)
                pa, Ra = soma.soma_world_of_clip(loaded, self.ref)
                pb, Rb = soma.soma_world_of_clip(back, self.ref)
                self.assertLessEqual(float(np.abs(pa - pb).max()), 1e-4)
                self.assertLessEqual(float(_rot_deg(Ra, Rb).max()), 0.05)

            # 2) FBX スタイル(PreRotation あり, W_rest != I) × BVH スタイル(W_rest == I) の混在連結
            src_fbx_like = make_soma_clip(
                self.ref, os.path.join(td, "src.fbx"), n_frames=15, style="fbx", vel_xz=(0.0, 0.04)
            )
            dst_bvh_p = os.path.join(td, "dst.bvh")
            bvh.save_bvh(
                make_soma_clip(self.ref, dst_bvh_p, n_frames=15, style="bvh", vel_xz=(0.02, 0.03), yaw_deg=-30.0),
                dst_bvh_p, overwrite=True,
            )
            dst_bvh = load_clip(dst_bvh_p)
            target = bt.BatchTarget(dst_bvh_p, entry_frame=2)

            for mode in bt.OUTPUT_MODES:
                cfg = bt.BatchConfig(
                    src_path=src_fbx_like.source_path,
                    targets=(target,),
                    out_dir=os.path.join(td, "out"),
                    gap=20,
                    output_mode=mode,
                    output_ext=".bvh",
                )
                prep = bt.prepare_transition(
                    src_fbx_like, dst_bvh, cfg, target, self.ref,
                    out_path=os.path.join(td, "out", f"mix_{mode}.bvh"),
                )
                res = mock_generate(prep.request)
                out_clip, ep_mm, ep_deg = bt.finalize_transition(prep, res, cfg, self.ref, save=False)
                self.assertTrue(np.isfinite(out_clip.t).all())
                self.assertTrue(np.isfinite(out_clip.r).all())
                self.assertLess(ep_mm, 1e-2)
                self.assertLess(ep_deg, 1e-2)
                if mode == "full_concat":
                    # ターゲット区間先頭のワールド座標が dst_aligned_clip[0] と一致する(軸ズレなし)
                    p_out, R_out = soma.soma_world_of_clip(out_clip, self.ref, frames=[15 + 20])
                    p_dst, R_dst = soma.soma_world_of_clip(prep.dst_aligned_clip, self.ref, frames=[0])
                    self.assertLessEqual(float(np.abs(p_out - p_dst).max()), 2e-4)
                    self.assertLessEqual(float(_rot_deg(R_out, R_dst).max()), 0.1)

    def test_finalize_all_three_output_modes_and_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src_p = os.path.join(td, "src.bvh")
            dst_p = os.path.join(td, "dst.bvh")
            out_dir = os.path.join(td, "out")
            mb_dir = os.path.join(td, "fake_mb")
            os.makedirs(mb_dir, exist_ok=True)

            src_raw = make_soma_clip(self.ref, src_p, n_frames=20, vel_xz=(0.0, 0.05), style="bvh")
            dst_raw = make_soma_clip(self.ref, dst_p, n_frames=20, vel_xz=(0.03, 0.02), yaw_deg=45.0, style="bvh")
            bvh.save_bvh(src_raw, src_p, overwrite=True)
            bvh.save_bvh(dst_raw, dst_p, overwrite=True)
            src_clip = load_clip(src_p)
            dst_clip = load_clip(dst_p)

            target = bt.BatchTarget(dst_p, entry_frame=5)  # 残 15 フレーム
            expected_frames = {
                "transition_only": 24,
                "with_anchors": 4 + 24 + 4,
                "full_concat": 16 + 24 + 15,
            }
            for mode, exp_n in expected_frames.items():
                with self.subTest(mode=mode):
                    cfg = bt.BatchConfig(
                        src_path=src_p,
                        targets=(target,),
                        out_dir=out_dir,
                        src_exit_frame=15,  # 16 フレーム (0..15)
                        gap=24,
                        gap_targets=4,
                        output_mode=mode,
                        output_ext=".bvh",
                    )
                    out_p = os.path.join(out_dir, f"{mode}.bvh")
                    prep = bt.prepare_transition(src_clip, dst_clip, cfg, target, self.ref, out_path=out_p)
                    res = mock_generate(prep.request)
                    clip, ep_mm, ep_deg = bt.finalize_transition(prep, res, cfg, self.ref, save=True, mb_root=mb_dir)

                    self.assertEqual(clip.n_frames, exp_n)
                    self.assertTrue(os.path.isfile(out_p))
                    self.assertTrue(np.isfinite(clip.t).all())
                    self.assertTrue(np.isfinite(clip.r).all())
                    self.assertTrue(np.isfinite(clip.s).all())
                    # 端点誤差が sequence._endpoint_error と一致
                    sq_m, sq_deg = sq._endpoint_error(res, self.ref)
                    self.assertAlmostEqual(ep_mm, sq_m * 1000.0, places=5)
                    self.assertAlmostEqual(ep_deg, sq_deg, places=5)

                    # 保存した BVH が再読込でき、フレーム数が一致
                    reloaded = load_clip(out_p)
                    self.assertEqual(reloaded.n_frames, exp_n)

                    # 入力ファイル保護: 全モードで src_p / dst_p が input_paths に含まれる
                    norm_in = {os.path.normcase(os.path.abspath(p)) for p in clip.input_paths}
                    self.assertIn(os.path.normcase(os.path.abspath(src_p)), norm_in)
                    self.assertIn(os.path.normcase(os.path.abspath(dst_p)), norm_in)

                    # overwrite=False で既存出力への再保存を拒否
                    with self.assertRaises(OutputPathError):
                        bt.finalize_transition(prep, res, cfg, self.ref, save=True, mb_root=mb_dir)

                    # overwrite=True で再保存成功
                    cfg_ow = bt.BatchConfig(**{**cfg.__dict__, "overwrite": True})
                    bt.finalize_transition(prep, res, cfg_ow, self.ref, save=True, mb_root=mb_dir)

                    # full_concat は sequence.assemble とワールド座標が一致
                    if mode == "full_concat":
                        gens = GenStore()
                        gens.put(res)
                        seg_a = sq.Seg(1, os.path.abspath(src_p), 0, 15, src_clip.n_frames)
                        seg_b = sq.Seg(2, os.path.abspath(dst_p), 5, dst_clip.n_frames - 1, dst_clip.n_frames)
                        ares = sq.assemble(
                            sq.SeqSpec((seg_a, seg_b), (sq.Junction(gap=24),)),
                            {os.path.abspath(src_p): src_clip, os.path.abspath(dst_p): dst_clip},
                            gens=gens,
                            soma_ref=self.ref,
                        )
                        self.assertEqual(ares.clip.n_frames, clip.n_frames)
                        pa, _ = fk(ares.clip)
                        pb, _ = fk(clip)
                        np.testing.assert_allclose(pa, pb, atol=1e-4)

            # 短いクリップ (src 2f, dst 2f) でも with_anchors が安全に動作
            short_src = ops.cut(src_clip, 0, 1)
            short_dst = ops.cut(dst_clip, 0, 1)
            cfg_short = bt.BatchConfig(
                src_path=src_p,
                targets=(bt.BatchTarget(dst_p, entry_frame=0),),
                out_dir=out_dir,
                gap=16,
                gap_targets=4,
                output_mode="with_anchors",
                output_ext=".bvh",
            )
            prep_s = bt.prepare_transition(
                short_src, short_dst, cfg_short, cfg_short.targets[0], self.ref,
                out_path=os.path.join(out_dir, "short.bvh"),
            )
            clip_s, _, _ = bt.finalize_transition(
                prep_s, mock_generate(prep_s.request), cfg_short, self.ref, save=False
            )
            self.assertEqual(clip_s.n_frames, 2 + 16 + 2)

            # 端点誤差が大きい場合は警告が付く
            bad_res = mock_generate(prep_s.request)
            bad_poses = bad_res.poses.copy()
            bad_poses[0, 0, 0] += 0.05  # 50 mm ずれ
            bad_res = GenResult(bad_res.request, bad_poses, bad_res.foot_contacts, {})
            clip_warn, ep_mm_w, _ = bt.finalize_transition(prep_s, bad_res, cfg_short, self.ref, save=False)
            self.assertGreater(ep_mm_w, 40.0)
            self.assertTrue(any("端点" in w for w in clip_warn.warnings))

            # NaN や形状不正の生成結果は ValueError
            nan_poses = bad_res.poses.copy()
            nan_poses[1, 0, 0] = np.nan
            with self.assertRaises(ValueError):
                bt.finalize_transition(
                    prep_s, GenResult(bad_res.request, nan_poses, bad_res.foot_contacts, {}),
                    cfg_short, self.ref, save=False,
                )
            with self.assertRaises(ValueError):
                bt.finalize_transition(
                    prep_s, GenResult(bad_res.request, bad_res.poses[:-1], bad_res.foot_contacts, {}),
                    cfg_short, self.ref, save=False,
                )

            # finalize_transition 単体でも MotionBricks フォルダ内への書き出しを拒否
            prep_mb = bt.prepare_transition(
                src_clip, dst_clip, cfg_short, cfg_short.targets[0], self.ref,
                out_path=os.path.join(mb_dir, "leak.bvh"),
            )
            with self.assertRaises(ValueError):
                bt.finalize_transition(
                    prep_mb, mock_generate(prep_mb.request), cfg_short, self.ref, save=True, mb_root=mb_dir
                )
            self.assertFalse(os.path.exists(os.path.join(mb_dir, "leak.bvh")))

            # 入力ファイルパスへ直接保存しようとしても anim_writer が拒否
            prep_in = bt.prepare_transition(
                src_clip, dst_clip, cfg_short, cfg_short.targets[0], self.ref, out_path=dst_p
            )
            with self.assertRaises(OutputPathError):
                bt.finalize_transition(
                    prep_in, mock_generate(prep_in.request),
                    bt.BatchConfig(**{**cfg_short.__dict__, "overwrite": True}),
                    self.ref, save=True, mb_root=mb_dir,
                )


class TestRunBatch(unittest.TestCase):
    def setUp(self) -> None:
        self.ref = make_synth_soma_ref()

    def test_run_batch_error_isolation_cache_and_engine_object(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src_p = os.path.join(td, "src_a.bvh")
            dst_b = os.path.join(td, "target_b.bvh")
            dst_c = os.path.join(td, "target_c.bvh")
            missing_p = os.path.join(td, "missing_x.bvh")
            out_dir = os.path.join(td, "out")

            bvh.save_bvh(make_soma_clip(self.ref, src_p, n_frames=16, vel_xz=(0.0, 0.04)), src_p, overwrite=True)
            bvh.save_bvh(make_soma_clip(self.ref, dst_b, n_frames=18, vel_xz=(0.02, 0.03)), dst_b, overwrite=True)
            bvh.save_bvh(make_soma_clip(self.ref, dst_c, n_frames=12, vel_xz=(-0.02, 0.05)), dst_c, overwrite=True)

            targets = (
                bt.BatchTarget(dst_b, entry_frame=0),
                bt.BatchTarget(missing_p, entry_frame=0),       # 存在しないファイル -> error
                bt.BatchTarget(dst_c, entry_frame=50),          # 範囲外 entry_frame -> error
                bt.BatchTarget(dst_c, entry_frame=3),           # 正常 -> done (直前のエラーで中断されない)
            )
            cfg = bt.BatchConfig(
                src_path=src_p,
                targets=targets,
                out_dir=out_dir,
                gap=24,
                output_mode="with_anchors",
                output_ext=".bvh",
            )

            class _CountingEngine:
                def __init__(self) -> None:
                    self.calls = 0

                def generate(self, req: GapRequest) -> GenResult:
                    self.calls += 1
                    return mock_generate(req)

            eng = _CountingEngine()
            gens = GenStore()
            events: list[tuple[int, int, str]] = []

            results = bt.run_batch(
                cfg, eng, self.ref, gens=gens,
                on_progress=lambda i, n, r: events.append((i, n, r.status)),
            )

            self.assertEqual(len(results), 4)
            self.assertEqual([r.status for r in results], ["done", "error", "error", "done"])
            self.assertEqual(events, [(0, 4, "done"), (1, 4, "error"), (2, 4, "error"), (3, 4, "done")])
            self.assertEqual(eng.calls, 2)
            self.assertEqual(results[0].n_frames, 4 + 24 + 4)
            self.assertEqual(results[3].n_frames, 4 + 24 + 4)
            self.assertTrue(os.path.isfile(results[0].out_path))
            self.assertTrue(os.path.isfile(results[3].out_path))
            self.assertEqual(load_clip(results[0].out_path).n_frames, 32)
            self.assertEqual(load_clip(results[3].out_path).n_frames, 32)

            # 同じ GenStore + overwrite=True で再実行するとキャッシュヒットし generator は呼ばれない
            cfg_ow = bt.BatchConfig(**{**cfg.__dict__, "targets": (targets[0], targets[3]), "overwrite": True})
            results2 = bt.run_batch(cfg_ow, eng, self.ref, gens=gens)
            self.assertEqual([r.status for r in results2], ["done", "done"])
            self.assertEqual(eng.calls, 2)  # 追加呼び出し 0 回

            # overwrite=False で既存ファイルは status='error' になるが他は続行する
            dst_d = os.path.join(td, "target_d.bvh")
            bvh.save_bvh(make_soma_clip(self.ref, dst_d, n_frames=14), dst_d, overwrite=True)
            cfg_no_ow = bt.BatchConfig(
                **{**cfg.__dict__, "targets": (targets[0], bt.BatchTarget(dst_d)), "overwrite": False}
            )
            results3 = bt.run_batch(cfg_no_ow, mock_generate, self.ref, gens=gens)
            self.assertEqual([r.status for r in results3], ["error", "done"])
            self.assertTrue(os.path.isfile(results3[1].out_path))

    def test_run_batch_cancellation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src_p = os.path.join(td, "a.bvh")
            dst1 = os.path.join(td, "b1.bvh")
            dst2 = os.path.join(td, "b2.bvh")
            dst3 = os.path.join(td, "b3.bvh")
            out_dir = os.path.join(td, "out")
            for p in (src_p, dst1, dst2, dst3):
                bvh.save_bvh(make_soma_clip(self.ref, p, n_frames=12), p, overwrite=True)

            cfg = bt.BatchConfig(
                src_path=src_p,
                targets=(bt.BatchTarget(dst1), bt.BatchTarget(dst2), bt.BatchTarget(dst3)),
                out_dir=out_dir,
                gap=16,
                output_ext=".bvh",
            )
            done_count = 0
            gen_calls = 0

            def _gen(req: GapRequest) -> GenResult:
                nonlocal gen_calls
                gen_calls += 1
                return mock_generate(req)

            def _on_prog(_i: int, _n: int, r: bt.BatchItemResult) -> None:
                nonlocal done_count
                if r.status == "done":
                    done_count += 1

            results = bt.run_batch(
                cfg, _gen, self.ref, on_progress=_on_prog, cancel_check=lambda: done_count >= 1
            )
            self.assertEqual([r.status for r in results], ["done", "cancelled", "cancelled"])
            self.assertEqual(gen_calls, 1)
            self.assertTrue(os.path.isfile(results[0].out_path))
            self.assertEqual(len(os.listdir(out_dir)), 1)

            # 生成直後にキャンセルされた場合はディスクへ書き出さない
            out_dir2 = os.path.join(td, "out2")
            cfg2 = bt.BatchConfig(**{**cfg.__dict__, "out_dir": out_dir2})
            flag = {"cancel": False}

            def _gen_then_cancel(req: GapRequest) -> GenResult:
                flag["cancel"] = True
                return mock_generate(req)

            results2 = bt.run_batch(cfg2, _gen_then_cancel, self.ref, cancel_check=lambda: flag["cancel"])
            self.assertEqual([r.status for r in results2], ["cancelled", "cancelled", "cancelled"])
            self.assertFalse(os.path.exists(out_dir2))

    def test_run_batch_generator_error_isolation_self_transition_and_media_cache(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src_p = os.path.join(td, "loop_src.bvh")
            dst_b = os.path.join(td, "target_b.bvh")
            out_dir = os.path.join(td, "out")

            src_clip = make_soma_clip(self.ref, src_p, n_frames=18, vel_xz=(0.0, 0.04))
            dst_clip = make_soma_clip(self.ref, dst_b, n_frames=16, vel_xz=(0.02, 0.03))
            src_t_before = src_clip.t.copy()
            src_r_before = src_clip.r.copy()
            dst_t_before = dst_clip.t.copy()
            dst_r_before = dst_clip.r.copy()

            # ディスクに存在しないパスでも media_cache 経由で実行できる(自己遷移 A->A も含む)
            cache = {os.path.abspath(src_p): src_clip, os.path.abspath(dst_b): dst_clip}
            cfg = bt.BatchConfig(
                src_path=src_p,
                targets=(
                    bt.BatchTarget(src_p, entry_frame=0),   # 自己遷移 (generator エラーを発生させる)
                    bt.BatchTarget(dst_b, entry_frame=2),   # 正常に続行
                    bt.BatchTarget(src_p, entry_frame=4),   # 2 回目の自己遷移 (正常)
                ),
                out_dir=out_dir,
                src_exit_frame=15,
                gap=20,
                output_mode="transition_only",
                output_ext=".bvh",
            )
            call_idx = {"n": 0}

            def _flaky_gen(req: GapRequest) -> GenResult:
                call_idx["n"] += 1
                if call_idx["n"] == 1:
                    raise RuntimeError("mock GPU failure")
                return mock_generate(req)

            results = bt.run_batch(cfg, _flaky_gen, self.ref, media_cache=cache)
            self.assertEqual([r.status for r in results], ["error", "done", "done"])
            self.assertIn("mock GPU failure", results[0].message)
            self.assertEqual(results[1].n_frames, 20)
            self.assertEqual(results[2].n_frames, 20)
            self.assertTrue(os.path.isfile(results[1].out_path))
            self.assertTrue(os.path.isfile(results[2].out_path))
            # 入力クリップが書き換えられていないこと
            np.testing.assert_array_equal(src_clip.t, src_t_before)
            np.testing.assert_array_equal(src_clip.r, src_r_before)
            np.testing.assert_array_equal(dst_clip.t, dst_t_before)
            np.testing.assert_array_equal(dst_clip.r, dst_r_before)

    def test_auto_retarget_non_soma_fbx_in_run_batch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            raw_a = os.path.join(td, "raw_idle.fbx")
            raw_b = os.path.join(td, "raw_walk.fbx")
            conv_a = os.path.join(td, "raw_idle_SOMA.bvh")
            conv_b = os.path.join(td, "raw_walk_SOMA.bvh")
            out_dir = os.path.join(td, "out")

            non_soma_a = make_non_soma_clip(raw_a, n_frames=20)
            non_soma_b = make_non_soma_clip(raw_b, n_frames=20)
            soma_a = make_soma_clip(self.ref, conv_a, n_frames=20, vel_xz=(0.0, 0.02))
            soma_b = make_soma_clip(self.ref, conv_b, n_frames=20, vel_xz=(0.02, 0.04))

            self.assertTrue(bt.needs_soma_retarget(non_soma_a, self.ref))
            self.assertTrue(bt.needs_soma_retarget(non_soma_b, self.ref))
            self.assertFalse(bt.needs_soma_retarget(soma_a, self.ref))

            cache = {
                os.path.abspath(raw_a): non_soma_a,
                os.path.abspath(raw_b): non_soma_b,
                os.path.abspath(conv_a): soma_a,
                os.path.abspath(conv_b): soma_b,
            }
            retarget_calls: list[str] = []

            def _mock_retarget(p: str) -> str:
                retarget_calls.append(os.path.basename(p))
                return conv_a if os.path.basename(p) == "raw_idle.fbx" else conv_b

            cfg = bt.BatchConfig(
                src_path=raw_a,
                targets=(bt.BatchTarget(raw_b, entry_frame=2),),
                out_dir=out_dir,
                src_exit_frame=18,
                gap=20,
                output_mode="transition_only",
                output_ext=".bvh",
                auto_retarget=True,
            )
            results = bt.run_batch(cfg, mock_generate, self.ref, media_cache=cache, retarget_fn=_mock_retarget)
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].status, "done", results[0].message)
            self.assertEqual(retarget_calls, ["raw_idle.fbx", "raw_walk.fbx"])
            # 出力ファイル名は変換前の元ファイル名ベースを維持すること
            self.assertEqual(os.path.basename(results[0].out_path), "raw_idle_to_raw_walk.bvh")
            self.assertTrue(os.path.isfile(results[0].out_path))

            # auto_retarget=False なら非 SOMA FBX は拒否されること
            cfg_off = dataclasses.replace(cfg, auto_retarget=False)
            with self.assertRaises(ValueError):
                bt.run_batch(cfg_off, mock_generate, self.ref, media_cache=cache, retarget_fn=_mock_retarget)

    def test_gui_dialog_async_auto_retarget(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import QEventLoop, QTimer
        from PySide6.QtWidgets import QApplication

        from motionedit.gui import i18n
        from motionedit.gui.batch_transition_dialog import BatchTransitionDialog
        from motionedit.gui.main_window import MainWindow

        # 全言語辞書キーの網羅チェック
        for k, entry in i18n._DICT.items():
            for lang in i18n.LANGS:
                self.assertIn(lang, entry, f"missing {lang} for {k}")
                self.assertTrue(str(entry[lang]).strip(), f"empty {lang} for {k}")

        app = QApplication.instance() or QApplication([])
        win = MainWindow()
        win.quiet = True
        win.soma_ref = self.ref
        try:
            with tempfile.TemporaryDirectory() as td:
                raw_a = os.path.join(td, "mocap_a.fbx")
                raw_b = os.path.join(td, "mocap_b.fbx")
                conv_a = os.path.join(td, "mocap_a_SOMA.bvh")
                conv_b = os.path.join(td, "mocap_b_SOMA.bvh")
                out_dir = os.path.join(td, "out")

                non_soma_a = make_non_soma_clip(raw_a, n_frames=16)
                non_soma_b = make_non_soma_clip(raw_b, n_frames=16)
                soma_a = make_soma_clip(self.ref, conv_a, n_frames=16)
                soma_b = make_soma_clip(self.ref, conv_b, n_frames=16)
                bvh.save_bvh(soma_a, conv_a, overwrite=True)
                bvh.save_bvh(soma_b, conv_b, overwrite=True)
                with open(raw_a, "wb") as f:
                    f.write(b"dummy")
                with open(raw_b, "wb") as f:
                    f.write(b"dummy")

                win.media[os.path.abspath(raw_a)] = non_soma_a
                win.media[os.path.abspath(raw_b)] = non_soma_b

                # 事前に GenStore へキャッシュを入れてエンジン起動なしで完了まで検証
                cfg_pre = bt.BatchConfig(
                    src_path=conv_a, targets=(bt.BatchTarget(conv_b),), out_dir=out_dir,
                    gap=20, output_ext=".bvh",
                )
                prep_pre = bt.prepare_transition(
                    soma_a, soma_b, cfg_pre, bt.BatchTarget(conv_b), self.ref, out_path=os.path.join(out_dir, "x.bvh")
                )
                win.gens.put(mock_generate(prep_pre.request))

                dlg = BatchTransitionDialog(win)
                dlg._retarget_fn = lambda p: conv_a if os.path.basename(p) == "mocap_a.fbx" else conv_b
                dlg.set_source_path(raw_a)
                dlg.add_target_paths([raw_b])
                dlg.out_dir_edit.setText(out_dir)
                dlg._set_combo_data(dlg.gap_combo, 20)
                dlg._set_combo_data(dlg.format_combo, ".bvh")
                dlg.auto_retarget_chk.setChecked(True)
                dlg.add_to_bin_chk.setChecked(False)

                self.assertTrue(dlg.start_batch())
                loop = QEventLoop()
                timer = QTimer()
                timer.setInterval(20)
                ticks = {"n": 0}

                def _poll() -> None:
                    ticks["n"] += 1
                    if not dlg._running or ticks["n"] > 200:
                        timer.stop()
                        loop.quit()

                timer.timeout.connect(_poll)
                timer.start()
                loop.exec()

                self.assertFalse(dlg._running)
                self.assertEqual(dlg._ok_count, 1)
                self.assertEqual(dlg._err_count, 0)
                self.assertTrue(os.path.isfile(os.path.join(out_dir, "mocap_a_to_mocap_b.bvh")))
                dlg.close()
        finally:
            win.audio_player.stop()
            win.undo_stack.setClean()
            win.close()


if __name__ == "__main__":
    unittest.main()
