"""オーディオトラック・3D Transform キーフレーム・タイムリマップの単体テスト。"""
from __future__ import annotations

import os
import struct
import tempfile
import unittest
import wave

import numpy as np

from motionedit.core import audio as aud
from motionedit.core import keyframes as kf
from motionedit.core import ops
from motionedit.core import project as proj
from motionedit.core import sequence as sq
from motionedit.core.motion import MotionClip
from motionedit.core.skeleton import Skeleton


def _make_dummy_clip(n_frames: int = 30, fps: float = 30.0) -> MotionClip:
    sk = Skeleton(
        names=("Hips", "Spine"),
        kinds=("LimbNode", "LimbNode"),
        model_ids=(1, 2),
        parents=np.array([-1, 0], dtype=np.int32),
        rest_t=np.array([[0.0, 100.0, 0.0], [0.0, 20.0, 0.0]], dtype=np.float64),
        rest_r=np.zeros((2, 3), dtype=np.float64),
        rest_s=np.ones((2, 3), dtype=np.float64),
        rot_order=("XYZ", "XYZ"),
        pre_q=np.tile([1.0, 0.0, 0.0, 0.0], (2, 1)),
        post_q=np.tile([1.0, 0.0, 0.0, 0.0], (2, 1)),
        has_pivot=np.zeros(2, dtype=bool),
        inherit_type=(1, 1),
        up_axis=1,
        up_sign=1,
        front_axis=2,
        front_sign=1,
        coord_axis=0,
        coord_sign=1,
        unit_scale=1.0,
    )
    t = np.repeat(sk.rest_t[None], n_frames, axis=0)
    # ルートが X 軸に沿って 1 フレームあたり 1 cm 進む
    t[:, 0, 0] = np.arange(n_frames, dtype=np.float64)
    r = np.zeros((n_frames, 2, 3), dtype=np.float64)
    r[:, 1, 1] = np.linspace(0.0, 60.0, n_frames)
    s = np.ones((n_frames, 2, 3), dtype=np.float64)
    animated = np.ones((2, 3, 3), dtype=bool)
    curve_ids = np.zeros((2, 3, 3), dtype=np.int64)
    return MotionClip(
        skeleton=sk, fps=fps, t=t, r=r, s=s,
        animated=animated, curve_ids=curve_ids, extras=[],
        source_path="dummy.fbx", root_index=0,
    )


def _write_pcm16_wav(path: str, sr: int = 16000, dur_sec: float = 0.5, freq: float = 440.0) -> None:
    n = int(sr * dur_sec)
    t = np.arange(n, dtype=np.float64) / sr
    sig = (0.5 * np.sin(2.0 * np.pi * freq * t) * 32767.0).astype("<i2")
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(sig.tobytes())


def _write_float32_wav(path: str, sr: int = 16000, dur_sec: float = 0.25) -> None:
    n = int(sr * dur_sec)
    data = (0.4 * np.sin(2.0 * np.pi * 220.0 * np.arange(n, dtype=np.float32) / sr)).astype("<f4")
    pcm = data.tobytes()
    fmt = struct.pack("<HHIIHH", 3, 1, sr, sr * 4, 4, 32)
    riff = b"RIFF" + struct.pack("<I", 4 + (8 + len(fmt)) + (8 + len(pcm))) + b"WAVE"
    with open(path, "wb") as f:
        f.write(riff + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(pcm)) + pcm)


class TestKeyframesAndTimeRemap(unittest.TestCase):
    def test_transform_keyframe_curve_and_assemble(self) -> None:
        clip = _make_dummy_clip(20)
        seg = sq.make_seg(1, "dummy.fbx", 20)
        spec = sq.SeqSpec((seg,), ())
        spec = sq.upsert_xf_key(spec, 0, kf.TransformKey(0, tx=0.0, ry=0.0, easing="linear"))
        spec = sq.upsert_xf_key(spec, 0, kf.TransformKey(19, tx=1.0, ry=90.0, easing="linear"))

        res = sq.assemble(spec, {seg.path: clip})
        self.assertIsNotNone(res.clip)
        self.assertEqual(res.clip.n_frames, 20)
        # フレーム 0 は tx=0m, フレーム 19 は tx=1m (= +100cm) かつ回転により大きく移動
        self.assertAlmostEqual(float(res.clip.t[0, 0, 0]), 0.0, places=4)
        self.assertAlmostEqual(float(res.clip.t[19, 0, 0]), 100.0, delta=2.0)

    def test_transform_keyframe_step_and_ease(self) -> None:
        keys = (
            kf.TransformKey(0, ty=0.0, easing="step"),
            kf.TransformKey(10, ty=2.0, easing="ease_in_out"),
            kf.TransformKey(20, ty=4.0, easing="linear"),
        )
        c = kf.eval_transform_curve(keys, (0, 0, 0, 0, 0, 0), 21)
        self.assertAlmostEqual(float(c[5, 1]), 0.0, places=6)   # step holds 0 until frame 10
        self.assertAlmostEqual(float(c[10, 1]), 2.0, places=6)
        self.assertAlmostEqual(float(c[15, 1]), 3.0, places=6)  # smoothstep midpoint
        self.assertAlmostEqual(float(c[20, 1]), 4.0, places=6)

    def test_split_partitions_xf_keys(self) -> None:
        seg = sq.make_seg(1, "dummy.fbx", 20)
        spec = sq.SeqSpec((seg,), ())
        spec = sq.set_xf_keys(spec, 0, [
            kf.TransformKey(2, tx=0.5),
            kf.TransformKey(14, tx=1.5),
        ])
        out = sq.split(spec, 10, new_uid=2)
        self.assertEqual([k.frame for k in out.segs[0].xf_keys], [2])
        self.assertEqual([k.frame for k in out.segs[1].xf_keys], [4])

    def test_time_remap_speed_and_freeze(self) -> None:
        clip = _make_dummy_clip(20)
        seg = sq.make_seg(1, "dummy.fbx", 20)
        spec = sq.SeqSpec((seg,), ())

        # 0.5x 速度 -> 40 フレーム
        spec_slow = sq.set_speed(spec, 0, 0.5)
        self.assertEqual(sq.seg_len(spec_slow.segs[0]), 40)
        res = sq.assemble(spec_slow, {seg.path: clip})
        self.assertEqual(res.clip.n_frames, 40)
        self.assertAlmostEqual(float(res.clip.t[0, 0, 0]), 0.0, places=4)
        self.assertAlmostEqual(float(res.clip.t[-1, 0, 0]), 19.0, places=4)

        # フリーズフレーム (出力 5..15 の間、素材 5.0 を保持)
        tkeys = [
            kf.TimeKey(0, 0.0),
            kf.TimeKey(5, 5.0),
            kf.TimeKey(15, 5.0),
            kf.TimeKey(29, 19.0),
        ]
        spec_frz = sq.set_time_keys(spec, 0, tkeys)
        res_f = sq.assemble(spec_frz, {seg.path: clip})
        self.assertEqual(res_f.clip.n_frames, 30)
        for f in range(5, 16):
            self.assertAlmostEqual(float(res_f.clip.t[f, 0, 0]), 5.0, places=4)


class TestAudioTrackAndProject(unittest.TestCase):
    def test_load_wav_peaks_and_mix(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p16 = os.path.join(td, "tone16.wav")
            p32 = os.path.join(td, "tone32.wav")
            _write_pcm16_wav(p16, sr=16000, dur_sec=0.5)
            _write_float32_wav(p32, sr=16000, dur_sec=0.25)

            d16 = aud.load_audio(p16)
            self.assertEqual(d16.sample_rate, 16000)
            self.assertAlmostEqual(d16.duration_sec, 0.5, places=2)
            pks = d16.peaks(0.0, 0.5, 20)
            self.assertEqual(pks.shape, (20,))
            self.assertGreater(float(pks.mean()), 0.3)

            d32 = aud.load_audio(p32)
            self.assertAlmostEqual(d32.duration_sec, 0.25, places=2)

            ac = sq.AudioClipSpec(uid=1, path=p16, offset_frame=15, volume=1.0, muted=False)
            # 30fps で offset=15f = 0.5s なので 0.0..0.4s は無音、0.5..0.9s は音が出る
            buf_early = aud.mix_audio_buffer([(ac, d16)], 0.0, 0.4, fps=30.0, sample_rate=16000)
            self.assertEqual(int(np.abs(buf_early).max()), 0)
            buf_on = aud.mix_audio_buffer([(ac, d16)], 0.5, 0.4, fps=30.0, sample_rate=16000)
            self.assertGreater(int(np.abs(buf_on).max()), 5000)

            ac_muted = sq.AudioClipSpec(uid=1, path=p16, offset_frame=0, muted=True)
            buf_m = aud.mix_audio_buffer([(ac_muted, d16)], 0.0, 0.4, fps=30.0, sample_rate=16000)
            self.assertEqual(int(np.abs(buf_m).max()), 0)

    def test_project_roundtrip_with_keyframes_and_audio(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wav_p = os.path.join(td, "bgm.wav")
            _write_pcm16_wav(wav_p, sr=16000, dur_sec=0.2)
            fbx_p = os.path.join(td, "walk.fbx")
            with open(fbx_p, "wb") as f:
                f.write(b"dummy")

            seg = sq.make_seg(1, fbx_p, 40)
            spec = sq.SeqSpec((seg,), ())
            spec = sq.set_xf_keys(spec, 0, [kf.TransformKey(0, tx=0.1, easing="ease_in_out"), kf.TransformKey(20, ry=45.0)])
            spec = sq.set_time_keys(spec, 0, [kf.TimeKey(0, 0.0), kf.TimeKey(30, 39.0, "ease_out")])
            spec = sq.add_audio_clip(spec, sq.AudioClipSpec(uid=1, path=wav_p, offset_frame=12, volume=0.8))

            meproj = os.path.join(td, "test.meproj")
            proj.save_project(meproj, spec)
            loaded = proj.load_project(meproj)
            self.assertEqual(len(loaded.spec.segs), 1)
            self.assertEqual(len(loaded.spec.segs[0].xf_keys), 2)
            self.assertEqual(loaded.spec.segs[0].xf_keys[0].easing, "ease_in_out")
            self.assertEqual(len(loaded.spec.segs[0].time_keys), 2)
            self.assertEqual(len(loaded.spec.audio_clips), 1)
            self.assertEqual(loaded.spec.audio_clips[0].offset_frame, 12)
            self.assertAlmostEqual(loaded.spec.audio_clips[0].volume, 0.8, places=4)


class TestAudioAndKeyframeGui(unittest.TestCase):
    def test_gui_audio_and_keyframes_smoke(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from motionedit.gui.main_window import MainWindow

        app = QApplication.instance() or QApplication([])
        w = MainWindow()
        w.quiet = True
        try:
            clip = _make_dummy_clip(30)
            p = os.path.abspath("dummy_gui.fbx")
            w.media[p] = clip
            seg = sq.make_seg(1, p, 30)
            w.commit(sq.SeqSpec((seg,), ()), "add")
            w._timeline_selected("seg", 0)
            w.set_frame(5)

            # Transform キーフレーム追加 & 言語切替
            w.clip_inspector.pos_x.spin.setValue(0.5)
            w.clip_inspector.xf_kf_toggle.click()
            self.assertEqual(len(w.spec.segs[0].xf_keys), 1)
            w.set_frame(15)
            w.clip_inspector.pos_x.spin.setValue(1.5)
            self.assertEqual(len(w.spec.segs[0].xf_keys), 2)

            # Time Remap プリセット (Slow Ramp & Freeze & Reset)
            w.clip_inspector.btn_ramp_slow.click()
            self.assertGreater(len(w.spec.segs[0].time_keys), 2)
            w.clip_inspector.btn_freeze.click()
            w.clip_inspector.reset_time_btn.click()
            self.assertEqual(len(w.spec.segs[0].time_keys), 0)

            # オーディオトラック追加 + 描画
            with tempfile.TemporaryDirectory() as td:
                wav_p = os.path.join(td, "beat.wav")
                _write_pcm16_wav(wav_p, sr=16000, dur_sec=0.5)
                ok = w.add_audio_file(wav_p, offset_frame=6)
                self.assertTrue(ok)
                self.assertEqual(len(w.spec.audio_clips), 1)
                self.assertTrue(w.seq_timeline.geom().has_audio)
                w.seq_timeline.grab()
                w.clip_inspector.grab()

            for lang in ("en", "zh", "ja"):
                w.set_language(lang, save=False)
                app.processEvents()
        finally:
            w.audio_player.stop()
            w.undo_stack.setClean()
            w.close()


if __name__ == "__main__":
    unittest.main()
