"""T30: テスト全体の前後で入力ファイルが変わっていない(ファイル名の順で最後に実行される)。"""
import unittest

from .samples import INITIAL_HASHES, sha1


class TestInputsUnchanged(unittest.TestCase):
    def test_t30(self):
        if not INITIAL_HASHES:
            self.skipTest("サンプルがありません")
        self.assertGreaterEqual(len(INITIAL_HASHES), 18)
        for p, h in INITIAL_HASHES.items():
            self.assertEqual(sha1(p), h, p)


if __name__ == "__main__":
    unittest.main()
