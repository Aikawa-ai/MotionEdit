"""例外クラス。メッセージは日本語で、ファイル名と具体的な値を含める。"""


class MotionEditError(Exception):
    """MotionEdit が想定している失敗(入力や指定の誤り)。"""


class UnsupportedFormatError(MotionEditError):
    """ASCII FBX、FBX でないファイル。"""


class FbxParseError(MotionEditError):
    pass


class FbxWriteError(MotionEditError):
    pass


class NoAnimationError(MotionEditError):
    pass


class UnsupportedAnimationError(MotionEditError):
    """複数テイク・複数レイヤなど。"""


class UnsupportedSkeletonError(MotionEditError):
    """ピボット付きボーン、祖先のスケールなど。"""


class UnsupportedOperationError(MotionEditError):
    """未実装の例外経路。"""


class IncompatibleSkeletonError(MotionEditError):
    """連結できない骨格の組み合わせ。"""


class OutputPathError(MotionEditError):
    """入力と同じパス、既存ファイル、拡張子違いなど。"""
