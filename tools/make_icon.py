"""アプリのアイコン(motionedit/gui/resources/motionedit.ico と .png)を描く。

    python tools/make_icon.py

ICO は 16〜256 px の PNG を束ねた形式(Windows Vista 以降で読める)。
"""
from __future__ import annotations

import os
import struct
import sys

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QGuiApplication, QImage, QPainter, QPainterPath, QPen

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "motionedit", "gui", "resources")
SIZES = (16, 24, 32, 48, 64, 128, 256)

BG_TOP = QColor("#2b3445")
BG_BOTTOM = QColor("#171c26")
BONE = QColor("#e8edf5")
JOINT = QColor("#4fd1e8")
TRAIL = QColor("#f5a623")
BAR = QColor("#3a465c")
HANDLE = QColor("#f2c94c")

# 256 px 基準の座標。歩いている人型(頭・背骨・腕・脚)
HEAD = (128, 52)
NECK, PELVIS = (128, 78), (122, 140)
L_ARM = [(128, 86), (100, 112), (88, 140)]
R_ARM = [(128, 86), (154, 108), (172, 128)]
L_LEG = [(122, 140), (98, 172), (84, 206)]
R_LEG = [(122, 140), (146, 170), (152, 206)]


def draw(size: int) -> QImage:
    img = QImage(size, size, QImage.Format_ARGB32)
    img.fill(Qt.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    s = size / 256.0
    p.scale(s, s)
    small = size <= 24

    # 地: 角丸の正方形(上から下へ暗く)
    from PySide6.QtGui import QLinearGradient
    g = QLinearGradient(0, 0, 0, 256)
    g.setColorAt(0, BG_TOP)
    g.setColorAt(1, BG_BOTTOM)
    p.setPen(Qt.NoPen)
    p.setBrush(g)
    p.drawRoundedRect(QRectF(8, 8, 240, 240), 52, 52)

    # 動きの軌跡(腰の後ろの弧)
    if not small:
        path = QPainterPath(QPointF(40, 150))
        path.cubicTo(QPointF(60, 110), QPointF(80, 100), QPointF(104, 118))
        pen = QPen(TRAIL, 10, Qt.SolidLine, Qt.RoundCap)
        pen.setDashPattern([0.1, 2.2])
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.drawPath(path)

    # 骨
    w = 22 if small else 13
    p.setPen(QPen(BONE, w, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.setBrush(Qt.NoBrush)
    for chain in ([NECK, PELVIS], L_ARM, R_ARM, L_LEG, R_LEG):
        path = QPainterPath(QPointF(*chain[0]))
        for pt in chain[1:]:
            path.lineTo(QPointF(*pt))
        p.drawPath(path)
    # 頭
    p.setPen(Qt.NoPen)
    p.setBrush(BONE)
    r = 24 if small else 19
    p.drawEllipse(QPointF(*HEAD), r, r)
    # 関節
    if not small:
        p.setBrush(JOINT)
        for pt in (NECK, PELVIS, L_ARM[1], R_ARM[1], L_LEG[1], R_LEG[1]):
            p.drawEllipse(QPointF(*pt), 9.5, 9.5)

    # タイムラインの帯と、範囲を示す 2 本のハンドル
    p.setBrush(BAR)
    p.drawRoundedRect(QRectF(36, 220, 184, 14), 7, 7)
    p.setBrush(TRAIL)
    p.drawRoundedRect(QRectF(84, 220, 88, 14), 7, 7)
    p.setBrush(HANDLE)
    hw = 16 if small else 11
    for x in (84, 172):
        p.drawRoundedRect(QRectF(x - hw / 2, 210, hw, 34), 4, 4)
    p.end()
    return img


def png_bytes(img: QImage) -> bytes:
    ba = QByteArray()
    buf = QBuffer(ba)
    buf.open(QIODevice.WriteOnly)
    img.save(buf, "PNG")
    buf.close()
    return bytes(ba)


def write_ico(path: str, images: list[tuple[int, bytes]]) -> None:
    head = struct.pack("<HHH", 0, 1, len(images))
    entries, blobs = b"", b""
    offset = 6 + 16 * len(images)
    for size, data in images:
        d = 0 if size >= 256 else size
        entries += struct.pack("<BBBBHHII", d, d, 0, 0, 1, 32, len(data), offset)
        blobs += data
        offset += len(data)
    with open(path, "wb") as f:
        f.write(head + entries + blobs)


def main() -> int:
    QGuiApplication.instance() or QGuiApplication(sys.argv[:1])
    os.makedirs(OUT_DIR, exist_ok=True)
    imgs = [(n, png_bytes(draw(n))) for n in SIZES]
    write_ico(os.path.join(OUT_DIR, "motionedit.ico"), imgs)
    with open(os.path.join(OUT_DIR, "motionedit.png"), "wb") as f:
        f.write(imgs[-1][1])
    print(f"書き出しました: {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
