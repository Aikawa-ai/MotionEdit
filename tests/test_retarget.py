"""RGB MoCap FBX → SOMA 骨格変換のキャッシュ・安全ガード・実変換・GUI メニュー統合テスト。"""
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from motionedit.core.motion import load_clip
from motionedit.core.soma import soma_precheck
from motionedit.mb import paths as mbpaths
from motionedit.mb.retarget import cached_soma_path, retarget_cache_dir, retarget_fbx_to_soma

from .samples import MB, WALK, need
from .test_timeline_gui import app, window


class TestRetarget(unittest.TestCase):
    @need(WALK)
    def test_cache_path_and_safety_guards(self):
        c1 = cached_soma_path(WALK)
        c2 = cached_soma_path(WALK)
        self.assertEqual(c1, c2)
        self.assertTrue(c1.endswith("_SOMA.fbx"))
        self.assertTrue(mbpaths.is_inside(c1, retarget_cache_dir()))
        self.assertNotEqual(os.path.normcase(c1), os.path.normcase(os.path.abspath(WALK)))

        # 存在しない入力ファイル
        with self.assertRaises(FileNotFoundError):
            retarget_fbx_to_soma(os.path.join(retarget_cache_dir(), "definitely_missing_xyz.fbx"))

        # MotionBricks フォルダ内への書き出し禁止 & 入力ファイル上書き禁止
        mb_root = mbpaths.mb_root()
        if mbpaths.check_installation(mb_root) is None:
            with self.assertRaises(ValueError):
                retarget_fbx_to_soma(WALK, root=mb_root, out_path=os.path.join(mb_root, "bad_out.fbx"))
            with self.assertRaises(ValueError):
                retarget_fbx_to_soma(WALK, root=mb_root, out_path=WALK)

    @need(WALK)
    def test_real_retarget_produces_valid_soma_clip(self):
        mb_root = mbpaths.mb_root()
        if mbpaths.check_installation(mb_root) is not None:
            self.skipTest("MotionBricks 環境が利用できません")
        out = retarget_fbx_to_soma(WALK, root=mb_root)
        self.assertTrue(os.path.isfile(out))
        self.assertFalse(mbpaths.is_inside(out, mb_root))
        src_clip = load_clip(WALK)
        dst_clip = load_clip(out)
        self.assertIsNone(soma_precheck(dst_clip))
        self.assertEqual(dst_clip.n_frames, src_clip.n_frames)

    def test_main_window_has_retarget_menu_action(self):
        app()
        w = window("retarget_menu")
        try:
            self.assertTrue(hasattr(w, "act_retarget"))
            self.assertIn("SOMA", w.act_retarget.text())
            file_menu = w.menuBar().actions()[0].menu()
            texts = [a.text() for a in file_menu.actions()]
            self.assertIn("RGB MoCap を SOMA に変換してビンへ追加…", texts)
        finally:
            w.close()

    @need(MB, WALK)
    def test_drop_non_soma_prompt_routing(self):
        app()
        w = window("retarget_drop")
        try:
            # SOMA 骨格ファイルは確認なしでそのまま取り込まれる
            self.assertEqual(w.handle_dropped_fbx([MB], target="bin"), "direct")
            self.assertEqual(len(w.bin_paths), 1)
            # 非 SOMA ファイル: キャンセル
            self.assertEqual(w.handle_dropped_fbx([WALK], target="bin", choice="cancel"), "cancel")
            self.assertEqual(len(w.bin_paths), 1)
            # 非 SOMA ファイル: そのまま読み込む
            self.assertEqual(w.handle_dropped_fbx([WALK], target="bin", choice="keep"), "keep")
            self.assertEqual(len(w.bin_paths), 2)
            # 分類チェック
            s, ns = w._classify_soma_paths([MB, WALK])
            self.assertEqual(len(s), 1)
            self.assertEqual(len(ns), 1)
        finally:
            w.close()


if __name__ == "__main__":
    unittest.main()
