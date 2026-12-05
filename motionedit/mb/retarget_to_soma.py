"""RGB MoCap(Mixamo 風)の FBX を MotionBricks のエンジンで SOMA 骨格 FBX に変換するワーカー。

MotionBricks の .venv の Python(-B)で実行する。motionedit は import しない。
MotionBricks フォルダおよび入力 FBX には一切書き込まず、指定された出力先のみへ書く。
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def retarget_one(src: Path, dst: Path) -> tuple[int, float]:
    import numpy as np
    import warp as wp

    import motionbricks
    import motionbricks.io.utils as io_utils
    from motionbricks.io.fbx import load_fbx, save_fbx
    from motionbricks.utils.space_conversion_utils import FacingDirectionType, SpaceConverter

    mb_root = os.path.normcase(os.path.dirname(os.path.dirname(os.path.abspath(motionbricks.__file__))))
    dst_abs = os.path.normcase(os.path.abspath(str(dst)))
    if dst_abs == mb_root or dst_abs.startswith(mb_root + os.sep):
        raise RuntimeError(f"出力先が MotionBricks フォルダの中です: {dst}")

    try:
        wp.config.log_level = wp.LOG_WARNING
    except Exception:  # noqa: BLE001
        wp.config.quiet = True

    skeleton = io_utils.get_soma_human_model().skeleton
    model_to_runtime = SpaceConverter(FacingDirectionType.MUJOCO).convert_transform(wp.transform_identity())
    parents = tuple(skeleton.joint_parent(j) for j in range(skeleton.num_joints))

    motion = load_fbx(src, skeleton)
    poses = motion.poses.numpy()
    rest = skeleton.reference_local_transforms.numpy().copy()
    for pose in (*poses, rest):
        pose[0] = np.asarray(wp.mul(model_to_runtime, wp.transform(*pose[0])))

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp.fbx")
    save_fbx(
        tmp,
        poses=poses,
        rest_pose=rest,
        joint_names=list(skeleton.joint_names),
        parents=parents,
        sample_rate=motion.sample_rate,
    )
    os.replace(tmp, dst)
    return int(motion.num_frames), float(motion.sample_rate)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    n, fps = retarget_one(Path(a.input), Path(a.output))
    print(f"OK {n} {fps:g}", flush=True)
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    sys.exit(main())
