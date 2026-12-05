"""T76: テスト全体の前後で MotionBricks のフォルダが変わっていない(名前の順で最後のほうに走る)。

直下のファイルとフォルダ名、見張るフォルダ以下の全ファイル、.venv の site-packages の .pyc の数を比べる。

一覧はテストの読み込み時(tests/mbfix.py の import)に取る。
"""
import unittest

from .mbfix import MB_INITIAL, mb_snapshot


class TestMotionBricksUnchanged(unittest.TestCase):
    def test_zz_t76(self):
        if not MB_INITIAL:
            self.skipTest("MotionBricks がありません")
        now = mb_snapshot()
        added = sorted(set(now) - set(MB_INITIAL))
        removed = sorted(set(MB_INITIAL) - set(now))
        changed = sorted(k for k in set(now) & set(MB_INITIAL) if now[k] != MB_INITIAL[k])
        self.assertEqual((added, removed, changed), ([], [], []))


if __name__ == "__main__":
    unittest.main()
