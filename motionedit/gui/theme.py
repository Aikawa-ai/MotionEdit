"""MotionEdit ダーク NLE テーマ (Premiere Pro / DaVinci Resolve / FilmCraft 風)。

`apply_theme(app_or_widget)` を呼ぶことで、Fusion スタイル + ダーク QPalette + 統一 QSS を適用する。
サイドパネルと共有する objectName / 動的プロパティ規約:
  - `primaryButton`: アクセントブルーの主要アクションボタン
  - `dangerButton`: 削除系ボタン（ホバー時に控えめな赤系）
  - `searchInput`: 検索・絞り込み入力欄
  - `gapStatusBadge`: 動的プロパティ `status`
      (`generated` | `needed` | `blocked` | `generating` | `unsupported` | `failed`)
  - `hintLabel`: 控えめな補足説明ラベル
"""
from __future__ import annotations

import os
import tempfile

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPalette, QPen
from PySide6.QtWidgets import QApplication, QWidget

# 共通カラーパレット定数（他ウィジェットからの参照用）
COLORS = {
    "bg_canvas": "#14161b",
    "bg_base": "#181a1f",
    "bg_panel": "#1b1e24",
    "bg_surface": "#20232a",
    "bg_elevated": "#282c34",
    "bg_input": "#15181e",
    "border": "#323742",
    "border_subtle": "#282d38",
    "accent": "#3b82f6",
    "accent_hover": "#4f8ff7",
    "accent_pressed": "#2563eb",
    "accent_bright": "#60a5fa",
    "text_primary": "#e6e9ef",
    "text_secondary": "#9aa3b2",
    "text_muted": "#606878",
    "danger": "#ef4444",
    "success": "#14b8a6",
    "warning": "#f59e0b",
}

_ICON_URLS: dict[str, str] | None = None


def _ensure_ui_icons() -> dict[str, str]:
    """アンチエイリアス付きの矢印・チェックマーク PNG を一時ディレクトリへ生成し URL 辞書を返す。"""
    global _ICON_URLS
    if _ICON_URLS is not None and all(os.path.isfile(p) for p in _ICON_URLS.values()):
        return _ICON_URLS

    d = os.path.join(tempfile.gettempdir(), "motionedit_theme_icons_v1")
    os.makedirs(d, exist_ok=True)

    def _save_chevron(name: str, color: str, direction: str, size: int = 16, pen_w: float = 1.9) -> str:
        path = os.path.join(d, name)
        img = QImage(size, size, QImage.Format_ARGB32)
        img.fill(Qt.transparent)
        pt = QPainter(img)
        pt.setRenderHint(QPainter.Antialiasing)
        pen = QPen(QColor(color), pen_w, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        pt.setPen(pen)
        pp = QPainterPath()
        cx, cy = size / 2.0, size / 2.0
        dx, dy = size * 0.24, size * 0.14
        if direction == "down":
            pp.moveTo(QPointF(cx - dx, cy - dy))
            pp.lineTo(QPointF(cx, cy + dy))
            pp.lineTo(QPointF(cx + dx, cy - dy))
        else:
            pp.moveTo(QPointF(cx - dx, cy + dy))
            pp.lineTo(QPointF(cx, cy - dy))
            pp.lineTo(QPointF(cx + dx, cy + dy))
        pt.drawPath(pp)
        pt.end()
        img.save(path, "PNG")
        return path.replace("\\", "/")

    def _save_check(name: str, color: str, size: int = 16) -> str:
        path = os.path.join(d, name)
        img = QImage(size, size, QImage.Format_ARGB32)
        img.fill(Qt.transparent)
        pt = QPainter(img)
        pt.setRenderHint(QPainter.Antialiasing)
        pen = QPen(QColor(color), 2.2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        pt.setPen(pen)
        pp = QPainterPath()
        pp.moveTo(QPointF(3.5, 8.2))
        pp.lineTo(QPointF(6.7, 11.4))
        pp.lineTo(QPointF(12.6, 4.6))
        pt.drawPath(pp)
        pt.end()
        img.save(path, "PNG")
        return path.replace("\\", "/")

    _ICON_URLS = {
        "chevron_down": _save_chevron("chevron_down.png", "#a8b2c4", "down", size=16, pen_w=1.8),
        "chevron_down_disabled": _save_chevron("chevron_down_disabled.png", "#4d5565", "down", size=16, pen_w=1.8),
        "spin_up": _save_chevron("spin_up.png", "#a8b2c4", "up", size=12, pen_w=1.6),
        "spin_up_disabled": _save_chevron("spin_up_disabled.png", "#4d5565", "up", size=12, pen_w=1.6),
        "spin_down": _save_chevron("spin_down.png", "#a8b2c4", "down", size=12, pen_w=1.6),
        "spin_down_disabled": _save_chevron("spin_down_disabled.png", "#4d5565", "down", size=12, pen_w=1.6),
        "check_on": _save_check("check_on.png", "#ffffff", size=16),
        "check_on_disabled": _save_check("check_on_disabled.png", "#8fa0bd", size=16),
    }
    return _ICON_URLS


def build_dark_palette() -> QPalette:
    """Fusion スタイル上でネイティブ描画要素が美しく調和するためのダーク QPalette を構築する。"""
    p = QPalette()
    bg_window = QColor("#1b1e24")
    bg_base = QColor("#15181e")
    bg_alt = QColor("#1e222a")
    bg_btn = QColor("#282c34")
    text = QColor("#e6e9ef")
    text_disabled = QColor("#5d6575")
    accent = QColor("#3b82f6")
    accent_text = QColor("#ffffff")
    mid = QColor("#323742")
    dark = QColor("#111318")
    light = QColor("#3e4554")

    p.setColor(QPalette.Window, bg_window)
    p.setColor(QPalette.WindowText, text)
    p.setColor(QPalette.Base, bg_base)
    p.setColor(QPalette.AlternateBase, bg_alt)
    p.setColor(QPalette.ToolTipBase, QColor("#20242c"))
    p.setColor(QPalette.ToolTipText, text)
    p.setColor(QPalette.Text, text)
    p.setColor(QPalette.Button, bg_btn)
    p.setColor(QPalette.ButtonText, text)
    p.setColor(QPalette.BrightText, accent_text)
    p.setColor(QPalette.Link, QColor("#60a5fa"))
    p.setColor(QPalette.Highlight, accent)
    p.setColor(QPalette.HighlightedText, accent_text)
    p.setColor(QPalette.Mid, mid)
    p.setColor(QPalette.Dark, dark)
    p.setColor(QPalette.Light, light)
    p.setColor(QPalette.Midlight, QColor("#2e3440"))
    p.setColor(QPalette.PlaceholderText, QColor("#6b7485"))

    # 無効状態
    p.setColor(QPalette.Disabled, QPalette.WindowText, text_disabled)
    p.setColor(QPalette.Disabled, QPalette.Text, text_disabled)
    p.setColor(QPalette.Disabled, QPalette.ButtonText, text_disabled)
    p.setColor(QPalette.Disabled, QPalette.Button, QColor("#1e2128"))
    p.setColor(QPalette.Disabled, QPalette.Base, QColor("#16181e"))
    p.setColor(QPalette.Disabled, QPalette.Highlight, QColor("#26354d"))
    p.setColor(QPalette.Disabled, QPalette.HighlightedText, QColor("#8b95a5"))
    return p


_DARK_QSS_TEMPLATE = """
/* ==================== ベース ==================== */
QMainWindow, QDialog {
    background-color: #14161b;
    color: #e6e9ef;
}

QWidget {
    background-color: #1b1e24;
    color: #e6e9ef;
    font-family: "Segoe UI", "Yu Gothic UI", "Meiryo", sans-serif;
    font-size: 12px;
    selection-background-color: #3b82f6;
    selection-color: #ffffff;
}

QScrollArea {
    background-color: #1b1e24;
    border: none;
}
QScrollArea > QWidget > QWidget {
    background-color: #1b1e24;
}

QMainWindow::separator {
    background-color: #111317;
    width: 3px;
    height: 3px;
}
QMainWindow::separator:hover {
    background-color: #3b82f6;
}

QSplitter::handle {
    background-color: #111317;
}
QSplitter::handle:hover {
    background-color: #3b82f6;
}

/* ==================== ソース / プログラムモニター ==================== */
QFrame#sourceMonitor {
    background-color: #181a1f;
    border-right: 1px solid #2b303c;
}
QFrame#sourceHeader, QFrame#programHeader {
    background-color: #20232a;
    border-bottom: 1px solid #2c313d;
}
QLabel#sourceBadge {
    background-color: #2d2415;
    color: #fbbf24;
    border: 1px solid #92600e;
    border-radius: 3px;
    padding: 1px 6px;
    font-size: 10px;
    font-weight: 700;
}
QLabel#programBadge {
    background-color: #172742;
    color: #60a5fa;
    border: 1px solid #284b82;
    border-radius: 3px;
    padding: 1px 6px;
    font-size: 10px;
    font-weight: 700;
}
QLabel#sourceTitle {
    color: #e6e9ef;
    font-size: 11px;
    font-weight: 600;
}
QLabel#sourceRangeBadge {
    background-color: #2b2214;
    color: #fcd34d;
    border: 1px solid #855912;
    border-radius: 3px;
    padding: 1px 6px;
    font-family: "Consolas", "Cascadia Mono", monospace;
    font-size: 10px;
    font-weight: 600;
}
QFrame#sourceBar {
    background-color: #1c1f27;
    border-top: 1px solid #2b303c;
}
QPushButton#sourceCloseBtn {
    background-color: transparent;
    border: none;
    border-radius: 3px;
    color: #8b95a5;
    padding: 0px;
    min-height: 18px;
    font-size: 13px;
    font-weight: 600;
}
QPushButton#sourceCloseBtn:hover {
    background-color: #363c4a;
    color: #ffffff;
}

/* ==================== メニューバー / メニュー ==================== */
QMenuBar {
    background-color: #181a1f;
    color: #cfd5e0;
    border-bottom: 1px solid #282d38;
    padding: 2px 4px;
    spacing: 2px;
}
QMenuBar::item {
    background: transparent;
    padding: 4px 10px;
    border-radius: 4px;
}
QMenuBar::item:selected {
    background-color: #282c34;
    color: #ffffff;
}
QMenuBar::item:pressed {
    background-color: #3b82f6;
    color: #ffffff;
}

QMenu {
    background-color: #20232a;
    color: #e6e9ef;
    border: 1px solid #323742;
    border-radius: 6px;
    padding: 4px 0px;
}
QMenu::item {
    padding: 6px 28px 6px 14px;
    background-color: transparent;
}
QMenu::item:selected {
    background-color: #3b82f6;
    color: #ffffff;
}
QMenu::item:disabled {
    color: #5d6575;
}
QMenu::separator {
    height: 1px;
    background: #2d323d;
    margin: 4px 8px;
}
QMenu::indicator {
    width: 14px;
    height: 14px;
    margin-left: 6px;
}

/* ==================== ステータスバー ==================== */
QStatusBar {
    background-color: #16181d;
    color: #9aa3b2;
    border-top: 1px solid #282d38;
    font-size: 11px;
    min-height: 22px;
}
QStatusBar::item {
    border: none;
}

/* ==================== ドック & タブ ==================== */
QDockWidget {
    color: #d4d9e3;
    font-weight: 600;
    font-size: 11px;
}
QDockWidget::title {
    background-color: #20232a;
    border: 1px solid #282d38;
    border-bottom: 1px solid #2d3340;
    padding: 5px 10px;
    text-align: left;
}
QDockWidget::close-button, QDockWidget::float-button {
    background: transparent;
    border: none;
    border-radius: 3px;
    padding: 2px;
}
QDockWidget::close-button:hover, QDockWidget::float-button:hover {
    background-color: #323846;
}

QTabBar {
    background-color: #181a1f;
    qproperty-drawBase: 0;
    qproperty-elideMode: 3;
    qproperty-usesScrollButtons: 0;
}
QTabBar::tab {
    background-color: #181a1f;
    color: #8b95a5;
    border: none;
    border-right: 1px solid #252932;
    padding: 5px 10px;
    font-size: 11px;
    font-weight: normal;
}
QTabBar::tab:hover {
    background-color: #22262f;
    color: #d4d9e3;
}
QTabBar::tab:selected {
    background-color: #20232a;
    color: #f3f6fc;
}
QTabBar::tab:top:selected {
    border-bottom: 2px solid #3b82f6;
}
QTabBar::tab:bottom:selected {
    border-top: 2px solid #3b82f6;
}

/* ==================== ボタン ==================== */
QPushButton {
    background-color: #282c34;
    color: #e2e6ee;
    border: 1px solid #363c4a;
    border-radius: 4px;
    padding: 4px 10px;
    min-height: 20px;
}
QPushButton:hover {
    background-color: #323743;
    border-color: #485063;
    color: #ffffff;
}
QPushButton:pressed {
    background-color: #1e222a;
    border-color: #3b82f6;
}
QPushButton:checked {
    background-color: #233b63;
    border-color: #3b82f6;
    color: #ffffff;
}
QPushButton:disabled {
    background-color: #1d2027;
    border-color: #272b35;
    color: #667085;
}

QPushButton#primaryButton,
QFrame#transportBar QPushButton#primaryButton {
    background-color: #2563eb;
    border: 1px solid #3b82f6;
    color: #ffffff;
    font-weight: 600;
    padding: 4px 12px;
}
QPushButton#primaryButton:hover,
QFrame#transportBar QPushButton#primaryButton:hover {
    background-color: #3b82f6;
    border-color: #60a5fa;
}
QPushButton#primaryButton:pressed,
QFrame#transportBar QPushButton#primaryButton:pressed {
    background-color: #1d4ed8;
    border-color: #2563eb;
}
QPushButton#primaryButton:disabled,
QFrame#transportBar QPushButton#primaryButton:disabled {
    background-color: #1e2c45;
    border-color: #2a3d5e;
    color: #7d92b5;
}

QPushButton#dangerButton {
    background-color: #282c34;
    border: 1px solid #363c4a;
    color: #cfd5e0;
}
QPushButton#dangerButton:hover {
    background-color: #451f26;
    border-color: #dc2626;
    color: #fca5a5;
}
QPushButton#dangerButton:pressed {
    background-color: #5c1c26;
    border-color: #ef4444;
    color: #ffffff;
}
QPushButton#dangerButton:disabled {
    background-color: #1d2027;
    border-color: #272b35;
    color: #667085;
}

/* ==================== トランスポートバー ==================== */
QFrame#transportBar {
    background-color: #1d2028;
    border-top: 1px solid #2b303c;
    border-bottom: 1px solid #2b303c;
}
QFrame#transportBar QLabel,
QFrame#transportBar QCheckBox {
    background-color: transparent;
}
QFrame#transportRowSep {
    background-color: #272c37;
    max-height: 1px;
    min-height: 1px;
}
QFrame#transportDivider {
    background-color: #2f3543;
    max-width: 1px;
    min-width: 1px;
    margin: 4px 2px;
}
QFrame#toolSegment,
QFrame#transportSegment {
    background-color: #15181e;
    border: 1px solid #2e3442;
    border-radius: 5px;
}

QPushButton#transportBtn {
    background-color: transparent;
    border: none;
    border-radius: 3px;
    color: #cbd2df;
    padding: 2px 4px;
    min-height: 20px;
    font-size: 11px;
}
QPushButton#transportBtn:hover {
    background-color: #2b313e;
    color: #ffffff;
}
QPushButton#transportBtn:pressed {
    background-color: #202530;
}

QPushButton#playBtn {
    background-color: #283040;
    border: 1px solid #3c465c;
    border-radius: 3px;
    color: #f8fafc;
    padding: 2px 6px;
    min-height: 20px;
    font-size: 12px;
    font-weight: 600;
}
QPushButton#playBtn:hover {
    background-color: #3b82f6;
    border-color: #60a5fa;
    color: #ffffff;
}
QPushButton#playBtn:pressed {
    background-color: #2563eb;
}

QPushButton#toolBtn {
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 3px;
    color: #a9b2c2;
    padding: 2px 7px;
    min-height: 20px;
    font-size: 11px;
    font-weight: 500;
}
QPushButton#toolBtn:hover {
    background-color: #262b36;
    color: #f1f5f9;
}
QPushButton#toolBtn:checked {
    background-color: #2563eb;
    border-color: #3b82f6;
    color: #ffffff;
    font-weight: 600;
}

QPushButton#barBtn {
    background-color: #252932;
    border: 1px solid #333947;
    border-radius: 4px;
    color: #d6dce6;
    padding: 2px 7px;
    min-height: 20px;
    font-size: 11px;
}
QPushButton#barBtn:hover {
    background-color: #303643;
    border-color: #464f63;
    color: #ffffff;
}
QPushButton#barBtn:pressed {
    background-color: #1c2028;
}
QPushButton#barBtn:checked {
    background-color: #1e3a5f;
    border-color: #3b82f6;
    color: #93c5fd;
    font-weight: 600;
}
QPushButton#barBtn:disabled {
    background-color: #1c1f26;
    border-color: #262a34;
    color: #555d6d;
}

QLabel#timecodeLabel {
    background-color: #13161b;
    color: #60a5fa;
    border: 1px solid #2b313e;
    border-radius: 4px;
    padding: 2px 6px;
    font-family: "Consolas", "Cascadia Mono", "Courier New", monospace;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 0.3px;
}

QLabel#fpsLabel {
    color: #8b95a5;
    font-size: 11px;
    padding: 0px 2px;
}

QLabel#frameTotalLabel {
    color: #8b95a5;
    font-size: 11px;
    font-family: "Consolas", "Cascadia Mono", monospace;
}

QLabel#modeBadge {
    background-color: #1c2738;
    color: #93c5fd;
    border: 1px solid #2c3f5e;
    border-radius: 9px;
    padding: 1px 8px;
    font-size: 11px;
    font-weight: 500;
}

/* ==================== 入力欄・コンボ・スピン ==================== */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit {
    background-color: #15181e;
    color: #e6e9ef;
    border: 1px solid #303644;
    border-radius: 4px;
    padding: 3px 6px;
}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus {
    border-color: #3b82f6;
}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled, QPlainTextEdit:disabled {
    background-color: #181b21;
    border-color: #252933;
    color: #5b6373;
}

QLineEdit#searchInput {
    background-color: #14171d;
    border: 1px solid #2e3442;
    border-radius: 4px;
    padding: 4px 8px;
    color: #e6e9ef;
}
QLineEdit#searchInput:focus {
    border-color: #3b82f6;
}

QComboBox {
    padding: 3px 22px 3px 8px;
    min-height: 20px;
}
QComboBox:hover {
    border-color: #485063;
}
QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 20px;
    border-left: 1px solid #2a2f3b;
    border-top-right-radius: 4px;
    border-bottom-right-radius: 4px;
    background-color: #20242c;
}
QComboBox::down-arrow {
    image: url({chevron_down});
    width: 12px;
    height: 12px;
}
QComboBox::down-arrow:disabled {
    image: url({chevron_down_disabled});
}
QComboBox QAbstractItemView {
    background-color: #20232a;
    color: #e6e9ef;
    border: 1px solid #363c4a;
    selection-background-color: #3b82f6;
    selection-color: #ffffff;
    outline: 0;
    padding: 2px;
}

QSpinBox, QDoubleSpinBox {
    padding-right: 18px;
    min-height: 20px;
}
QSpinBox::up-button, QDoubleSpinBox::up-button {
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 16px;
    border-left: 1px solid #2a2f3b;
    border-bottom: 1px solid #2a2f3b;
    border-top-right-radius: 3px;
    background-color: #20242c;
}
QSpinBox::down-button, QDoubleSpinBox::down-button {
    subcontrol-origin: border;
    subcontrol-position: bottom right;
    width: 16px;
    border-left: 1px solid #2a2f3b;
    border-bottom-right-radius: 3px;
    background-color: #20242c;
}
QSpinBox::up-button:hover, QSpinBox::down-button:hover,
QDoubleSpinBox::up-button:hover, QDoubleSpinBox::down-button:hover {
    background-color: #2d3340;
}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {
    image: url({spin_up});
    width: 10px;
    height: 10px;
}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {
    image: url({spin_down});
    width: 10px;
    height: 10px;
}
QSpinBox::up-arrow:disabled, QDoubleSpinBox::up-arrow:disabled {
    image: url({spin_up_disabled});
}
QSpinBox::down-arrow:disabled, QDoubleSpinBox::down-arrow:disabled {
    image: url({spin_down_disabled});
}

/* ==================== チェックボックス / ラジオ ==================== */
QCheckBox, QRadioButton {
    color: #d6dce6;
    spacing: 6px;
}
QCheckBox:disabled, QRadioButton:disabled {
    color: #5b6373;
}
QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border-radius: 3px;
    border: 1px solid #454d5e;
    background-color: #15181e;
}
QCheckBox::indicator:hover {
    border-color: #60a5fa;
}
QCheckBox::indicator:checked {
    background-color: #3b82f6;
    border: 1px solid #60a5fa;
    image: url({check_on});
}
QCheckBox::indicator:checked:hover {
    background-color: #4f8ff7;
    border-color: #93c5fd;
}
QCheckBox::indicator:disabled {
    border-color: #2c313c;
    background-color: #1a1d24;
}
QCheckBox::indicator:checked:disabled {
    background-color: #23334d;
    border-color: #324666;
    image: url({check_on_disabled});
}

QRadioButton::indicator {
    width: 14px;
    height: 14px;
    border-radius: 7px;
    border: 1px solid #454d5e;
    background-color: #15181e;
}
QRadioButton::indicator:hover {
    border-color: #60a5fa;
}
QRadioButton::indicator:checked {
    border: 1px solid #3b82f6;
    background: qradialgradient(
        cx:0.5, cy:0.5, radius:0.48, fx:0.5, fy:0.5,
        stop:0 #ffffff, stop:0.42 #ffffff, stop:0.52 #3b82f6, stop:1 #3b82f6
    );
}
QRadioButton::indicator:disabled {
    border-color: #2c313c;
    background-color: #1a1d24;
}

/* ==================== リスト / ツリー ==================== */
QListWidget, QTreeWidget, QListView, QTreeView {
    background-color: #15181e;
    color: #e2e6ee;
    border: 1px solid #2b303c;
    border-radius: 4px;
    outline: 0;
    alternate-background-color: #191d24;
}
QListWidget::item, QTreeWidget::item {
    padding: 4px 6px;
    border-radius: 3px;
}
QListWidget::item:hover, QTreeWidget::item:hover {
    background-color: #232833;
}
QListWidget::item:selected, QTreeWidget::item:selected {
    background-color: #243b61;
    color: #ffffff;
}
QHeaderView::section {
    background-color: #20232a;
    color: #9aa3b2;
    border: none;
    border-bottom: 1px solid #2d3340;
    padding: 4px 8px;
    font-weight: 600;
    font-size: 11px;
}

/* ==================== ラベル / バッジ ==================== */
QLabel {
    background-color: transparent;
    color: #d6dce6;
}
QLabel#hintLabel {
    color: #8b95a5;
    font-size: 11px;
}
QLabel#gapStatusBadge {
    border-radius: 4px;
    padding: 4px 8px;
    font-size: 11px;
    font-weight: 600;
    background-color: #22262f;
    border: 1px solid #323742;
    color: #cbd2df;
}
QLabel#gapStatusBadge[status="generated"] {
    background-color: #13352f;
    border: 1px solid #14b8a6;
    color: #5eead4;
}
QLabel#gapStatusBadge[status="needed"] {
    background-color: #362915;
    border: 1px solid #d97706;
    color: #fcd34d;
}
QLabel#gapStatusBadge[status="generating"] {
    background-color: #1a2e4d;
    border: 1px solid #3b82f6;
    color: #93c5fd;
}
QLabel#gapStatusBadge[status="blocked"] {
    background-color: #252933;
    border: 1px solid #4b5563;
    color: #9ca3af;
}
QLabel#gapStatusBadge[status="unsupported"],
QLabel#gapStatusBadge[status="failed"] {
    background-color: #3b1c22;
    border: 1px solid #dc2626;
    color: #fca5a5;
}

/* ==================== スクロールバー ==================== */
QScrollBar:vertical {
    background-color: #15181e;
    width: 8px;
    margin: 0px;
    border: none;
}
QScrollBar::handle:vertical {
    background-color: #384050;
    min-height: 24px;
    border-radius: 4px;
    margin: 1px;
}
QScrollBar::handle:vertical:hover {
    background-color: #505b70;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    background: none;
    height: 0px;
}

QScrollBar:horizontal {
    background-color: #15181e;
    height: 8px;
    margin: 0px;
    border: none;
}
QScrollBar::handle:horizontal {
    background-color: #384050;
    min-width: 24px;
    border-radius: 4px;
    margin: 1px;
}
QScrollBar::handle:horizontal:hover {
    background-color: #505b70;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {
    background: none;
    width: 0px;
}

/* ==================== ツールチップ / メッセージボックス ==================== */
QToolTip {
    background-color: #20242d;
    color: #e6e9ef;
    border: 1px solid #3f485c;
    border-radius: 4px;
    padding: 4px 8px;
    font-size: 11px;
}

QMessageBox {
    background-color: #1b1e24;
}
QMessageBox QLabel {
    color: #e6e9ef;
}
"""


def build_stylesheet() -> str:
    """アイコン URL を展開した完全なダーク QSS を返す。"""
    qss = _DARK_QSS_TEMPLATE
    for k, v in _ensure_ui_icons().items():
        qss = qss.replace("{" + k + "}", v)
    return qss


def apply_theme(app_or_widget: QApplication | QWidget) -> None:
    """MotionEdit のプロフェッショナル NLE ダークテーマを適用する。"""
    pal = build_dark_palette()
    app = app_or_widget if isinstance(app_or_widget, QApplication) else QApplication.instance()
    if app is not None:
        if app.style().objectName().lower() != "fusion":
            app.setStyle("Fusion")
        app.setPalette(pal)
        base_font = app.font()
        if base_font.pointSize() > 0:
            base_font.setPointSize(9)
            app.setFont(base_font)
    qss = build_stylesheet()
    if isinstance(app_or_widget, QApplication):
        app_or_widget.setStyleSheet(qss)
    else:
        app_or_widget.setPalette(pal)
        app_or_widget.setStyleSheet(qss)
