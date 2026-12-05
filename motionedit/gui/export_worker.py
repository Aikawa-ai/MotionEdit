"""書き出しを別スレッドで行う。"""
from __future__ import annotations

import traceback

from PySide6.QtCore import QThread, Signal

from ..core.api import save_clip
from ..core.errors import MotionEditError
from ..core.motion import MotionClip


class ExportWorker(QThread):
    succeeded = Signal(str, int, list)   # 出力パス, フレーム数, 警告
    failed = Signal(str, str)            # メッセージ, 詳細

    def __init__(self, clip: MotionClip, dst: str, overwrite: bool, parent=None, rename_takes: bool = True):
        super().__init__(parent)
        self.clip = clip
        self.dst = dst
        self.overwrite = overwrite
        self.rename_takes = rename_takes

    def run(self) -> None:
        try:
            extra = save_clip(self.clip, self.dst, overwrite=self.overwrite, rename_takes=self.rename_takes)
            self.succeeded.emit(self.dst, self.clip.n_frames, list(self.clip.warnings) + list(extra or []))
        except MotionEditError as e:
            self.failed.emit(str(e), "")
        except Exception as e:  # noqa: BLE001
            self.failed.emit(f"想定外のエラー: {e}", traceback.format_exc())
