"""ダブルクリック用の起動ファイル(pythonw で開くのでコンソールは出ない)。

標準出力・標準エラーは %LOCALAPPDATA%\MotionEdit\motionedit.log に書く
(pythonw では sys.stdout / sys.stderr が None なので、そのままだと print で落ちる)。
引数に FBX を渡すと読み込んで開く(ショートカットへのドラッグ&ドロップ)。
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

log_dir = os.path.join(os.environ.get("LOCALAPPDATA", HERE), "MotionEdit")
os.makedirs(log_dir, exist_ok=True)
if sys.stdout is None or sys.stderr is None:
    _log = open(os.path.join(log_dir, "motionedit.log"), "w", encoding="utf-8", buffering=1)
    sys.stdout = sys.stdout or _log
    sys.stderr = sys.stderr or _log

from motionedit.gui.app import run  # noqa: E402

if __name__ == "__main__":
    sys.exit(run([a for a in sys.argv[1:] if a.lower().endswith(".fbx")]))
