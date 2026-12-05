"""多言語対応(日本語 / English / 简体中文)のテスト。"""
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from motionedit.gui import i18n
from .test_timeline_gui import app, window


class TestI18n(unittest.TestCase):
    def test_dictionary_completeness(self):
        for key, entry in i18n._DICT.items():
            for lang in i18n.LANGS:
                self.assertIn(lang, entry, f"missing {lang} for {key}")
                self.assertTrue(entry[lang].strip(), f"empty {lang} for {key}")

    def test_live_language_switch_and_persistence(self):
        app()
        w = window("i18n_switch")
        try:
            # 既定は日本語
            self.assertEqual(i18n.get_lang(), "ja")
            self.assertEqual(w.export_btn.text(), "書き出し…")
            self.assertEqual(w._docks["bin"].windowTitle(), "メディアビン")

            # English へ即時切替
            w.set_language("en")
            self.assertEqual(i18n.get_lang(), "en")
            self.assertEqual(w.export_btn.text(), "Export…")
            self.assertEqual(w._docks["bin"].windowTitle(), "Media Bin")
            self.assertEqual(w.transport_bar.tool_buttons["razor"].text(), "Razor C")
            self.assertEqual(w.settings.value("ui/language"), "en")

            # 简体中文 へ即時切替
            w.set_language("zh")
            self.assertEqual(i18n.get_lang(), "zh")
            self.assertEqual(w.export_btn.text(), "导出…")
            self.assertEqual(w._docks["bin"].windowTitle(), "媒体箱")
            self.assertEqual(w.transport_bar.tool_buttons["razor"].text(), "剃刀 C")
            self.assertEqual(w.settings.value("ui/language"), "zh")

            # 日本語へ戻す
            w.set_language("ja")
            self.assertEqual(w.export_btn.text(), "書き出し…")
        finally:
            i18n.set_lang("ja")
            w.close()


if __name__ == "__main__":
    unittest.main()
