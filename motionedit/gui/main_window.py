"""メインウィンドウ。シーケンス = 切り出し範囲つきのクリップの列(docs/design_timeline.md §6)。

編集状態は不変の SeqSpec(self.spec)。編集はすべて commit() で QUndoStack に積む。
self.st(_State)は既存のコード・テストとの互換のための写しで、_apply_spec のたびに spec から作り直す。
st を直接書き換えた場合(古いテストの書き方)は、次の再計算の前に spec へ取り込む(_pull_st)。
"""
from __future__ import annotations

import dataclasses
import os
import time
import traceback
from dataclasses import dataclass, field

from PySide6.QtCore import QElapsedTimer, QEvent, QSettings, QStandardPaths, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QActionGroup, QFont, QKeySequence, QShortcut, QUndoCommand, QUndoStack
from PySide6.QtWidgets import (QAbstractItemView, QAbstractSpinBox, QApplication, QButtonGroup, QCheckBox,
                               QComboBox, QDockWidget, QFileDialog, QFormLayout, QFrame, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMenu,
                               QMessageBox, QPlainTextEdit, QPushButton, QRadioButton, QScrollArea, QScrollBar, QSpinBox,
                               QSplitter, QStackedWidget, QTabBar, QTabWidget, QVBoxLayout, QWidget)

from .. import __version__
from ..core import audio as aud
from ..core import keyframes as kf_mod
from ..core import sequence as sq
from ..core.errors import MotionEditError
from ..core.motion import MotionClip, is_motion_path, load_clip
from ..core.ops import ALIGN_MODES, check_compatible, match_clip_to
from . import i18n
from .audio_player import AudioPlayer
from .bone_tree import BoneTree
from .clip_inspector import ClipInspector
from .export_worker import ExportWorker
from .gap_control import GapMixin, GapPanel
from .media_bin import MediaBinPanel
from .sequence_panel import SequencePanel
from .sequence_timeline import SequenceTimeline, color_for_path
from .source_monitor import SourceMonitor
from .theme import apply_theme
from .timeline import TimelineWidget
from .transport_bar import TransportBar
from .viewport import DISPLAY_MODES, SkeletonView
try:
    from .zoom_bar import TimelineZoomBar
except ImportError:  # pragma: no cover
    TimelineZoomBar = None

_DISPLAY_LABEL = {"mesh": "SOMA", "both": "SOMA+ボーン", "bones": "ボーン"}


class _SomaMeshLoader(QThread):
    loaded = Signal(object)

    def __init__(self, mb_root: str, parent=None):
        super().__init__(parent)
        self._mb_root = mb_root

    def run(self) -> None:
        try:
            from ..core.soma_mesh import SomaMesh
            from ..mb import paths
            p = paths.extract_soma_mesh(self._mb_root)
            self.loaded.emit(SomaMesh.load(p))
        except Exception:  # noqa: BLE001
            self.loaded.emit(None)


class _RetargetWorker(QThread):
    progress = Signal(int, int, str)       # idx (1-based), total, basename
    converted = Signal(str, str)           # src_path, dst_soma_path
    failed = Signal(str, str)              # src_path, error_msg

    def __init__(self, paths_list: list[str], mb_root: str | None = None, parent=None):
        super().__init__(parent)
        self._paths = list(paths_list)
        self._mb_root = mb_root

    def run(self) -> None:
        from ..mb.retarget import retarget_fbx_to_soma
        total = len(self._paths)
        for i, p in enumerate(self._paths, 1):
            if self.isInterruptionRequested():
                break
            self.progress.emit(i, total, os.path.basename(p))
            try:
                dst = retarget_fbx_to_soma(p, root=self._mb_root)
                self.converted.emit(p, dst)
            except Exception as e:  # noqa: BLE001
                self.failed.emit(p, str(e))

_ALIGN_LABEL = {"position": "位置", "position+yaw": "位置+向き", "none": "なし"}
_EASING_LABEL = {"smoothstep": "なめらか", "linear": "直線"}
_LOOP_ROOT_LABEL = {"inplace": "その場", "travel": "前進を保つ", "travel+yaw": "前進と旋回を保つ"}


@dataclass
class Entry:
    path: str
    clip: MotionClip
    start: int
    end: int
    uid: int = 0


@dataclass
class Joint:
    blend: int = 10          # 指定値。範囲を短くしても書き換えない(実際に使う値は計算時に上限で切る)
    align: str = "position"
    gap: int = 0


@dataclass
class _State:
    entries: list[Entry] = field(default_factory=list)
    joints: list[Joint] = field(default_factory=list)
    easing: str = "smoothstep"
    root_bone: str | None = None
    loop_enabled: bool = False
    loop_blend: int = 10          # 指定値(計算時に結果のフレーム数で上限を切る)
    loop_root: str = "inplace"
    hip_height: bool = True
    rename_takes: bool = True


_FINISH_KEYS = ("loop_enabled", "loop_blend", "loop_root", "hip_height", "rename_takes")
_SPEC_FINISH = ("loop_enabled", "loop_blend", "loop_root", "hip_height")


class SpecCommand(QUndoCommand):
    """編集 1 手 = 前後の SeqSpec。"""

    def __init__(self, win: "MainWindow", before: sq.SeqSpec, after: sq.SeqSpec, text: str,
                 merge_key: object | None = None, later: bool = False, apply_first: bool = True):
        super().__init__(text)
        self.win, self.before, self.after = win, before, after
        self.merge_key = merge_key
        self.stamp = time.monotonic()
        self._later = later
        self._apply_first = apply_first

    def undo(self) -> None:
        self.win._apply_spec(self.before)

    def redo(self) -> None:
        if not self._apply_first:
            self._apply_first = True
            return
        later, self._later = self._later, False
        self.win._apply_spec(self.after, later=later)

    def id(self) -> int:
        return -1 if self.merge_key is None else (hash(self.merge_key) & 0x7FFFFFFF)

    def mergeWith(self, other) -> bool:
        if not isinstance(other, SpecCommand) or other.merge_key != self.merge_key or self.merge_key is None:
            return False
        if other.stamp - self.stamp > 1.0:
            return False
        self.after = other.after
        self.stamp = other.stamp
        if self.after == self.before:
            self.setObsolete(True)  # 前後が同じになった手は履歴から消す(監査3 #2, #15)
        return True


class MainWindow(QMainWindow, GapMixin):
    def __init__(self, settings: QSettings | None = None):
        super().__init__()
        apply_theme(QApplication.instance() or self)
        self.setWindowTitle(f"MotionEdit {__version__}")
        self.resize(1280, 800)
        self.setAcceptDrops(True)
        self.setTabPosition(Qt.AllDockWidgetAreas, QTabWidget.North)
        self.setDockOptions(QMainWindow.AnimatedDocks | QMainWindow.AllowTabbedDocks | QMainWindow.AllowNestedDocks)
        self.settings = settings if settings is not None else QSettings("MotionEdit", "MotionEdit")
        self.spec = sq.SeqSpec()
        self.media: dict[str, MotionClip] = {}
        self._cache = sq.AssembleCache()
        self._compat_ok: set = set()
        self.undo_stack = QUndoStack(self)
        self.undo_stack.setUndoLimit(200)
        self.st = _State()
        self.result: MotionClip | None = None
        self.result_error: str | None = None
        self.result_offset = 0
        self.seq_layout = sq.layout(self.spec)
        self._worker: ExportWorker | None = None
        self.loop_note = ""
        self.sel_kind, self.sel_uid, self.sel_joint = "none", None, -1
        self.sel_uids: list[int] = []
        self.bin_paths: list[str] = []
        self.bin_marks: dict[str, tuple[int, int]] = {}
        self.bin_markers: dict[str, dict[int, str]] = {}
        self._bin_preview_path: str | None = None
        self._clipboard: list[tuple[str, int, int, int]] = []
        self._anchor = None
        self._path_order: list[str] = []
        self._lap_preview = None
        self._play_rate = 1.0
        self._soma_mesh_loader: _SomaMeshLoader | None = None
        self._soma_mesh_tried = False
        self._retarget_worker: _RetargetWorker | None = None
        self._retarget_ok: list[str] = []
        self._retarget_errs: list[tuple[str, str]] = []
        QApplication.instance().installEventFilter(self)
        self._init_gaps()
        self.project_path: str | None = None
        self.project_error = ""
        self.project_warnings: list[str] = []
        self.undo_stack.cleanChanged.connect(lambda _c: self._update_title())
        self._update_title()

        # 中央: ソースモニター + プログラム 3D ビュー + タイムライン
        self.source_monitor = SourceMonitor(self)
        self.source_monitor.setVisible(False)
        self.view = SkeletonView()
        self.view.setMinimumSize(220, 180)
        self._program_header = QFrame()
        self._program_header.setObjectName("programHeader")
        self._program_header.setFixedHeight(28)
        ph_lay = QHBoxLayout(self._program_header)
        ph_lay.setContentsMargins(8, 2, 8, 2)
        ph_lay.setSpacing(6)
        p_badge = QLabel("プログラム")
        p_badge.setObjectName("programBadge")
        p_title = QLabel("シーケンス結果")
        p_title.setObjectName("sourceTitle")
        self._prog_badge = p_badge
        self._prog_title = p_title
        ph_lay.addWidget(p_badge)
        ph_lay.addWidget(p_title)
        ph_lay.addStretch(1)
        self._program_header.setVisible(False)

        self._program_wrap = QWidget()
        pw_lay = QVBoxLayout(self._program_wrap)
        pw_lay.setContentsMargins(0, 0, 0, 0)
        pw_lay.setSpacing(0)
        pw_lay.addWidget(self._program_header)
        pw_lay.addWidget(self.view, 1)

        self.monitor_splitter = QSplitter(Qt.Horizontal)
        self.monitor_splitter.setHandleWidth(3)
        self.monitor_splitter.setChildrenCollapsible(False)
        self.monitor_splitter.addWidget(self.source_monitor)
        self.monitor_splitter.addWidget(self._program_wrap)
        self.monitor_splitter.setStretchFactor(0, 1)
        self.monitor_splitter.setStretchFactor(1, 1)

        self.timeline = TimelineWidget()           # 素材表示(と第 2 版互換の結果の区切り)
        self.seq_timeline = SequenceTimeline()      # シーケンス表示
        self.seq_scroll = QScrollBar(Qt.Horizontal)
        self.zoom_bar = TimelineZoomBar() if TimelineZoomBar is not None else None
        seq_page = QWidget()
        sl = QVBoxLayout(seq_page)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(0)
        sl.addWidget(self.seq_timeline)
        if self.zoom_bar is not None:
            sl.addWidget(self.zoom_bar)
            self.seq_scroll.setVisible(False)
        else:
            sl.addWidget(self.seq_scroll)
        self.stack = QStackedWidget()
        self.stack.addWidget(seq_page)
        self.stack.addWidget(self.timeline)
        self.stack.setMinimumHeight(140)
        self.stack.setMaximumHeight(190)

        self.transport_bar = TransportBar(DISPLAY_MODES, _DISPLAY_LABEL, self)
        self.play_btn = self.transport_bar.play_btn
        self.stop_btn = self.transport_bar.stop_btn
        self.loop_chk = self.transport_bar.loop_chk
        self.frame_spin = self.transport_bar.frame_spin
        self.frame_total = self.transport_bar.frame_total
        self.time_label = self.transport_bar.time_label
        self.mode_label = self.transport_bar.mode_label
        self.display_combo = self.transport_bar.display_combo
        self.tool_group = self.transport_bar.tool_group
        self.tool_buttons = self.transport_bar.tool_buttons
        self.split_btn = self.transport_bar.split_btn
        self.undo_btn = self.transport_bar.undo_btn
        self.redo_btn = self.transport_bar.redo_btn
        self.fit_btn = self.transport_bar.fit_btn
        self.zoom_out_btn = self.transport_bar.zoom_out_btn
        self.zoom_in_btn = self.transport_bar.zoom_in_btn
        self.export_btn = self.transport_bar.export_btn

        central = QWidget()
        lay = QVBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.monitor_splitter, 1)
        lay.addWidget(self.transport_bar)
        lay.addWidget(self.stack)
        self.setCentralWidget(central)

        # 左: メディアビン・シーケンス・ボーン一覧（タブ化、初期表示はメディアビン）
        self.media_bin = MediaBinPanel()
        self.seq = SequencePanel()
        self.bones = BoneTree()
        d_bin = self._dock("メディアビン", self.media_bin, Qt.LeftDockWidgetArea)
        d_seq = self._dock("シーケンス", self.seq, Qt.LeftDockWidgetArea)
        d_bones = self._dock("ボーン", self.bones, Qt.LeftDockWidgetArea, obj_name="ボーン一覧")
        self.tabifyDockWidget(d_bin, d_seq)
        self.tabifyDockWidget(d_seq, d_bones)
        d_bin.raise_()

        # 右: つなぎ目の設定
        self.joint_combo = QComboBox()
        self.blend_spin = QSpinBox()
        self.blend_spin.setSuffix(" f")
        self.easing_combo = QComboBox()
        for k in ("smoothstep", "linear"):
            self.easing_combo.addItem(_EASING_LABEL[k], k)
        self.align_group = QButtonGroup(self)
        align_box = QVBoxLayout()
        align_box.setContentsMargins(0, 1, 0, 1)
        align_box.setSpacing(3)
        for k in ("position", "position+yaw", "none"):
            rb = QRadioButton(_ALIGN_LABEL[k])
            rb.setProperty("mode", k)
            self.align_group.addButton(rb)
            align_box.addWidget(rb)
        self.root_combo = QComboBox()
        jw = QWidget()
        form = QFormLayout(jw)
        form.setContentsMargins(8, 8, 8, 8)
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(5)
        form.addRow("つなぎ目", self.joint_combo)
        self.gap_panel = GapPanel()
        form.addRow(self.gap_panel)
        form.addRow("ブレンド", self.blend_spin)
        self._joint_form = form
        form.addRow("補間", self.easing_combo)
        aw = QWidget()
        aw.setLayout(align_box)
        form.addRow("位置合わせ", aw)
        form.addRow("ルート", self.root_combo)
        self.joint_hint = QLabel("")
        self.joint_hint.setObjectName("hintLabel")
        self.joint_hint.setWordWrap(True)
        form.addRow(self.joint_hint)
        d_joint = self._dock("つなぎ目", self._scroll_wrap(jw), Qt.RightDockWidgetArea, obj_name="つなぎ目の設定")
        self._dock_joint = d_joint

        # 右: 選んだブロック(FilmCraft 風プロパティ)
        self.clip_inspector = ClipInspector()
        self.clip_start = self.clip_inspector.clip_start
        self.clip_end = self.clip_inspector.clip_end
        self.clip_len = self.clip_inspector.clip_len
        self.clip_file = self.clip_inspector.clip_file
        self.clip_source_btn = self.clip_inspector.clip_source_btn
        d_clip = self._dock("クリップ", self._scroll_wrap(self.clip_inspector), Qt.RightDockWidgetArea)
        self._dock_clip = d_clip
        self.tabifyDockWidget(d_joint, d_clip)
        d_joint.raise_()

        # 仕上げ(ループ化・腰の高さ・テイク名)
        self.loop_enable = QCheckBox("ループ化")
        self.loop_enable.setToolTip("末尾を先頭へブレンドしてループさせます。出力は元のフレーム N から始まり、"
                                    "最後のフレームは最初と同じポーズになります")
        self.loop_blend_spin = QSpinBox()
        self.loop_blend_spin.setSuffix(" f")
        self.loop_blend_spin.setRange(1, 10 ** 6)
        self.loop_root_combo = QComboBox()
        for k in ("inplace", "travel", "travel+yaw"):
            self.loop_root_combo.addItem(_LOOP_ROOT_LABEL[k], k)
        self.hip_chk = QCheckBox("腰の高さを補正")
        self.hip_chk.setToolTip("連結するとき、後ろのクリップのルートの移動を脚の長さの比で拡大縮小します")
        self.take_chk = QCheckBox("テイク名を出力ファイル名にする")
        self.finish_hint = QLabel("")
        self.finish_hint.setObjectName("hintLabel")
        self.finish_hint.setWordWrap(True)
        self.finish_hint.setMinimumHeight(self.finish_hint.fontMetrics().lineSpacing() * 2 + 4)
        self.finish_hint.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        fw = QWidget()
        ff = QFormLayout(fw)
        ff.setContentsMargins(8, 8, 8, 8)
        ff.setHorizontalSpacing(8)
        ff.setVerticalSpacing(5)
        ff.addRow(self.loop_enable)
        ff.addRow("ブレンド", self.loop_blend_spin)
        ff.addRow("ルート", self.loop_root_combo)
        ff.addRow(self.finish_hint)
        ff.addRow(self.hip_chk)
        ff.addRow(self.take_chk)
        d_finish = self._dock("仕上げ", self._scroll_wrap(fw), Qt.RightDockWidgetArea)
        self.info = QPlainTextEdit()
        self.info.setReadOnly(True)
        d_info = self._dock("情報", self.info, Qt.RightDockWidgetArea, obj_name="ファイル情報")
        self.tabifyDockWidget(d_finish, d_info)
        d_finish.raise_()
        self._docks = {
            "bin": d_bin, "seq": d_seq, "bones": d_bones,
            "joint": d_joint, "clip": d_clip, "finish": d_finish, "info": d_info,
        }
        self._finish_form = ff
        self.resizeDocks([d_bin], [250], Qt.Horizontal)
        self.resizeDocks([d_joint], [274], Qt.Horizontal)
        self.resizeDocks([d_joint, d_finish], [460, 250], Qt.Vertical)

        self._menus()

        # 再生と再計算
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self._tick)
        self._clock = QElapsedTimer()
        self._play_origin = 0
        self.recalc_timer = QTimer(self)
        self.recalc_timer.setSingleShot(True)
        self.recalc_timer.setInterval(200)
        self.recalc_timer.timeout.connect(self._recompute)
        self.lap_timer = QTimer(self)
        self.lap_timer.setSingleShot(True)
        self.lap_timer.setInterval(60)
        self.lap_timer.timeout.connect(self._lap_preview_compute)
        self._last_recompute_ms = 0.0

        # シグナル
        self.transport_bar.shuttle_rev_btn.clicked.connect(lambda: self.shuttle(-1))
        self.play_btn.clicked.connect(self.toggle_play)
        self.stop_btn.clicked.connect(self.stop)
        self.transport_bar.shuttle_fwd_btn.clicked.connect(lambda: self.shuttle(1))
        self.transport_bar.snap_btn.clicked.connect(self.toggle_snap)
        self.transport_bar.source_btn.toggled.connect(self.set_source_monitor_visible)
        self.source_monitor.rangeChanged.connect(self._on_source_range_changed)
        self.source_monitor.markersChanged.connect(self._on_source_markers_changed)
        self.source_monitor.insertRequested.connect(lambda p: self.insert_from_bin(p, mode="after"))
        self.source_monitor.resetRequested.connect(self.reset_bin_marks)
        self.source_monitor.closeRequested.connect(self.close_source_monitor)
        if self.zoom_bar is not None:
            self.zoom_bar.viewRangeChanged.connect(self.seq_timeline.set_view)
            self.zoom_bar.fitRequested.connect(self.seq_timeline.fit)
        self.frame_spin.valueChanged.connect(self.set_frame)
        self.timeline.frameChanged.connect(self.set_frame)
        self.timeline.rangeChanged.connect(self._on_range)
        st_ = self.seq_timeline
        st_.frameChanged.connect(self.set_frame)
        st_.selectionChanged.connect(self._timeline_selected)
        st_.selectionSetChanged.connect(self._timeline_selected_set)
        st_.toolChanged.connect(self._sync_tool_ui)
        st_.splitRequested.connect(self.split_at_frame)
        st_.trimPreview.connect(self._trim_preview)
        st_.trimCommitted.connect(self._trim_committed)
        st_.rollCommitted.connect(self._roll_committed)
        st_.lapPreview.connect(self._lap_preview_changed)
        st_.lapCommitted.connect(self._lap_committed)
        st_.moveCommitted.connect(self._move_to)
        st_.moveManyCommitted.connect(self._move_many_to)
        st_.mediaDropped.connect(self._on_timeline_media_dropped)
        st_.dragCancelled.connect(self._drag_cancelled)
        st_.sourceRequested.connect(self.show_source)
        st_.contextRequested.connect(self._context_menu)
        st_.viewChanged.connect(self._sync_scrollbar)
        self.audio_media: dict[str, aud.AudioData] = {}
        self.audio_player = AudioPlayer()
        st_.audioDropped.connect(self._on_audio_dropped)
        st_.audioMoved.connect(self._on_audio_moved)
        st_.audioContextRequested.connect(self._audio_context_menu)
        self.transport_bar.audio_add_btn.clicked.connect(self.import_audio_dialog)
        self.transport_bar.audio_mute_btn.toggled.connect(self._toggle_master_mute)
        self.media_bin.importRequested.connect(self.import_to_bin_dialog)
        self.media_bin.filesDropped.connect(lambda ps: self.handle_dropped_fbx(ps, target="bin"))
        self.media_bin.previewRequested.connect(self.preview_bin_media)
        self.media_bin.insertRequested.connect(lambda p, m: self.insert_from_bin(p, mode=m))
        self.media_bin.resetMarksRequested.connect(self.reset_bin_marks)
        self.media_bin.removeRequested.connect(self.remove_from_bin)
        self.tool_group.buttonClicked.connect(lambda b: self.set_tool(b.property("tool_id")))
        self.display_combo.currentIndexChanged.connect(lambda _i: self.set_display_mode(self.display_combo.currentData()))
        dm = str(self.settings.value("view/display_mode", "mesh"))
        if dm not in DISPLAY_MODES:
            dm = "mesh"
        self.set_display_mode(dm)
        self._try_load_cached_soma_mesh()
        st_.gap_ok = self.gap_ok
        st_.gapRefused.connect(lambda why: self.statusBar().showMessage(why or "ここにはすき間を作れません", 8000))
        self.gap_panel.kindChanged.connect(self._gap_kind_changed)
        self.gap_panel.changed.connect(self._gap_fields_changed)
        self.gap_panel.generateRequested.connect(lambda: self.generate_gap(self.joint_combo.currentIndex()))
        self.gap_panel.generateAllRequested.connect(self.generate_all)
        self.seq_scroll.valueChanged.connect(self._scrollbar_moved)
        self.seq.addRequested.connect(self.open_dialog)
        self.seq.removeRequested.connect(self._remove)
        self.seq.moveRequested.connect(self._move)
        self.seq.selectionChanged.connect(self._on_seq_list_selected)
        self.bones.boneSelected.connect(self.view.set_selected)
        self.view.boneClicked.connect(self._bone_clicked)
        self.joint_combo.currentIndexChanged.connect(self._joint_combo_changed)
        self.blend_spin.valueChanged.connect(self._joint_changed)
        self.align_group.buttonClicked.connect(lambda _b: self._joint_changed())
        self.easing_combo.currentIndexChanged.connect(self._easing_changed)
        self.root_combo.currentIndexChanged.connect(self._root_changed)
        self.clip_start.valueChanged.connect(self._clip_box_changed)
        self.clip_end.valueChanged.connect(self._clip_box_changed)
        self.clip_source_btn.clicked.connect(lambda: self.show_source(self._sel_index()))
        self.clip_inspector.transformChanged.connect(self._clip_transform_changed)
        self.clip_inspector.resetTransformRequested.connect(self._clip_transform_reset)
        self.clip_inspector.xfKeyToggled.connect(self._on_xf_key_toggled)
        self.clip_inspector.xfKeyJumpRequested.connect(self._on_clip_local_jump)
        self.clip_inspector.xfKeysCleared.connect(self._on_xf_keys_cleared)
        self.clip_inspector.xfKeyEasingChanged.connect(self._on_xf_key_easing)
        self.clip_inspector.speedChanged.connect(self._on_clip_speed_changed)
        self.clip_inspector.timeKeyToggled.connect(self._on_time_key_toggled)
        self.clip_inspector.timeKeyUpdated.connect(self._on_time_key_updated)
        self.clip_inspector.timeKeyJumpRequested.connect(self._on_clip_local_jump)
        self.clip_inspector.timePresetRequested.connect(self._on_time_preset)
        self.export_btn.clicked.connect(self.export_dialog)
        self.split_btn.clicked.connect(self.split_at_playhead)
        self.undo_btn.clicked.connect(self.undo_stack.undo)
        self.redo_btn.clicked.connect(self.undo_stack.redo)
        self.fit_btn.clicked.connect(self.seq_timeline.fit)
        self.zoom_in_btn.clicked.connect(lambda: self.seq_timeline.zoom(1))
        self.zoom_out_btn.clicked.connect(lambda: self.seq_timeline.zoom(-1))
        self.undo_stack.canUndoChanged.connect(self.undo_btn.setEnabled)
        self.undo_stack.canRedoChanged.connect(self.redo_btn.setEnabled)
        self.undo_btn.setEnabled(False)
        self.redo_btn.setEnabled(False)
        self._load_finish_settings()
        self.loop_enable.toggled.connect(self._finish_changed)
        self.loop_blend_spin.valueChanged.connect(lambda _v: self._finish_changed(merge=True))
        self.loop_root_combo.currentIndexChanged.connect(self._finish_changed)
        self.hip_chk.toggled.connect(self._finish_changed)
        self.take_chk.toggled.connect(self._finish_changed)
        self.take_chk.toggled.connect(lambda _b: self._update_title())
        for key, fn in ((Qt.Key_Space, self.toggle_play), (Qt.Key_Left, lambda: self.step(-1)),
                        (Qt.Key_Right, lambda: self.step(1)), (Qt.Key_Home, lambda: self.set_frame(0)),
                        (Qt.Key_End, lambda: self.set_frame(10 ** 9))):
            sc = QShortcut(QKeySequence(key), self)
            sc.setContext(Qt.WindowShortcut)
            sc.activated.connect(fn)

        geo = self.settings.value("geometry")
        if geo is not None:
            self.restoreGeometry(geo)
        state = self.settings.value("windowState")
        if state is not None:
            self.restoreState(state)
        for tb in self.findChildren(QTabBar):
            tb.setElideMode(Qt.ElideNone)
            tb.setUsesScrollButtons(False)
        self._refresh_clip_box()
        self.timeline.update()
        self.source_monitor.timeline.update()
        saved_lang = str(self.settings.value("ui/language", "ja"))
        self.set_language(saved_lang, save=False)
        self._apply_spec(self.spec)

    # ---------------------------------------------------------------- 組み立て
    @staticmethod
    def _scroll_wrap(w: QWidget) -> QScrollArea:
        sa = QScrollArea()
        sa.setWidget(w)
        sa.setWidgetResizable(True)
        sa.setFrameShape(QFrame.NoFrame)
        sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        sa.setMinimumHeight(120)
        return sa

    def _dock(self, title: str, w: QWidget, area, obj_name: str | None = None) -> QDockWidget:
        d = QDockWidget(title, self)
        d.setObjectName(obj_name or title)
        d.setTitleBarWidget(QWidget(d))
        d.setWidget(w)
        self.addDockWidget(area, d)
        return d

    def _action(self, menu, text: str, keys, fn, guarded: bool = False) -> QAction:
        a = QAction(text, self)
        if keys:
            a.setShortcuts([QKeySequence(k) for k in (keys if isinstance(keys, (list, tuple)) else [keys])])
        a.setShortcutContext(Qt.WindowShortcut)
        if guarded:
            a.triggered.connect(lambda: None if self._typing() else fn())
        else:
            a.triggered.connect(lambda: fn())
        menu.addAction(a)
        self.addAction(a)
        return a

    def _menus(self) -> None:
        self._tr_actions: list[tuple[QAction, str]] = []

        def _reg(act: QAction, key: str) -> QAction:
            self._tr_actions.append((act, key))
            return act

        m = self.menuBar().addMenu("ファイル(&F)")
        self._menu_file = m
        _reg(self._action(m, "開く…(FBX / プロジェクト)", QKeySequence.Open, self.open_new_dialog), "act.open")
        _reg(self._action(m, "クリップを追加…", "Ctrl+Shift+O", self.open_dialog), "act.add_clip")
        _reg(self._action(m, "メディアビンへ素材を追加…", "Ctrl+I", self.import_to_bin_dialog), "act.import_bin")
        self.act_retarget = _reg(self._action(m, "RGB MoCap を SOMA に変換してビンへ追加…", None, self.retarget_to_bin_dialog), "act.retarget_bin")
        m.addSeparator()
        _reg(self._action(m, "プロジェクトを保存", QKeySequence(QKeySequence.Save), self.save_project_dialog), "act.save_proj")
        _reg(self._action(m, "名前を付けてプロジェクトを保存…", "Ctrl+Shift+S", lambda: self.save_project_dialog(True)), "act.save_proj_as")
        _reg(self._action(m, "使っていない生成結果を削除…", None, self.prune_generated), "act.prune_gen")
        m.addSeparator()
        _reg(self._action(m, "書き出し(FBX)…", "Ctrl+E", self.export_dialog), "act.export")
        m.addSeparator()
        a = _reg(QAction("終了", self), "act.quit")
        a.triggered.connect(self.close)
        m.addAction(a)
        e = self.menuBar().addMenu("編集(&E)")
        self._menu_edit = e
        ua = self.undo_stack.createUndoAction(self, "元に戻す")
        ua.setShortcut(QKeySequence.Undo)
        ra = self.undo_stack.createRedoAction(self, "やり直し")
        ra.setShortcuts([QKeySequence("Ctrl+Y"), QKeySequence("Ctrl+Shift+Z")])
        e.addAction(ua)
        e.addAction(ra)
        self.addAction(ua)
        self.addAction(ra)
        e.addSeparator()
        self.act = {}
        self.act["split"] = _reg(self._action(e, "再生位置で分割", "Ctrl+K", self.split_at_playhead), "act.split")
        self.act["delete"] = _reg(self._action(e, "削除(後ろを詰める)", ["Delete", "Backspace"], self.delete_selected, True), "act.delete")
        self.act["delete_gap"] = _reg(self._action(e, "削除(すき間を残す)", "Shift+Delete", self.delete_leave_gap, True), "act.delete_gap")
        self.act["select_all"] = _reg(self._action(e, "すべて選択", "Ctrl+A", self.select_all, True), "act.select_all")
        self.act["copy"] = _reg(self._action(e, "コピー", "Ctrl+C", self.copy_selected, True), "act.copy")
        self.act["cut"] = _reg(self._action(e, "切り取り", "Ctrl+X", self.cut_selected, True), "act.cut")
        self.act["paste"] = _reg(self._action(e, "貼り付け", "Ctrl+V", self.paste, True), "act.paste")
        self.act["dup"] = _reg(self._action(e, "複製", "Ctrl+D", self.duplicate_selected), "act.dup")
        e.addSeparator()
        self.act["tool_select"] = _reg(self._action(e, "選択ツール", "V", lambda: self.set_tool("select"), True), "act.tool_select")
        self.act["tool_razor"] = _reg(self._action(e, "レーザーツール", "C", lambda: self.set_tool("razor"), True), "act.tool_razor")
        self.act["tool_slip"] = _reg(self._action(e, "スリップツール", "Y", lambda: self.set_tool("slip"), True), "act.tool_slip")
        self.act["tool_roll"] = _reg(self._action(e, "ロールツール", "N", lambda: self.set_tool("roll"), True), "act.tool_roll")
        self.act["tool_slide"] = _reg(self._action(e, "すき間配置ツール", "G", lambda: self.set_tool("slide"), True), "act.tool_slide")
        e.addSeparator()
        self.act["shuttle_rev"] = _reg(self._action(e, "逆再生 / 逆倍速", "J", lambda: self.shuttle(-1), True), "act.shuttle_rev")
        self.act["shuttle_stop"] = _reg(self._action(e, "停止", "K", self.stop, True), "act.shuttle_stop")
        self.act["shuttle_fwd"] = _reg(self._action(e, "再生 / 倍速", "L", lambda: self.shuttle(1), True), "act.shuttle_fwd")
        e.addSeparator()
        self.act["mark_in"] = _reg(self._action(e, "ソース In 点を設定", "I", self.mark_in, True), "act.mark_in")
        self.act["mark_out"] = _reg(self._action(e, "ソース Out 点を設定", "O", self.mark_out, True), "act.mark_out")
        self.act["bin_insert"] = _reg(self._action(e, "ソースをタイムラインへ挿入", ",", self.insert_preview_to_timeline, True), "act.bin_insert")
        e.addSeparator()
        self.act["trim_start"] = _reg(self._action(e, "先頭を再生位置まで詰める", "Q", lambda: self.trim_to_playhead("start"), True), "act.trim_start")
        self.act["trim_end"] = _reg(self._action(e, "末尾を再生位置まで詰める", "W", lambda: self.trim_to_playhead("end"), True), "act.trim_end")
        self.act["move_left"] = _reg(self._action(e, "1 つ前へ", "Alt+Left", lambda: self.move_selected(-1)), "act.move_left")
        self.act["move_right"] = _reg(self._action(e, "1 つ後ろへ", "Alt+Right", lambda: self.move_selected(1)), "act.move_right")
        e.addSeparator()
        self.act["snap"] = _reg(self._action(e, "スナップ", "S", self.toggle_snap, True), "act.snap")
        self.act["snap"].setCheckable(True)
        self.act["snap"].setChecked(True)
        self.act["marker"] = _reg(self._action(e, "マーカーを追加 / 削除", "M", self.toggle_marker, True), "act.marker")
        v = self.menuBar().addMenu("表示(&V)")
        self._menu_view = v
        self.act["source_monitor"] = _reg(QAction("ソースモニターを表示", self), "act.source_monitor")
        self.act["source_monitor"].setCheckable(True)
        self.act["source_monitor"].setChecked(False)
        self.act["source_monitor"].toggled.connect(self.set_source_monitor_visible)
        v.addAction(self.act["source_monitor"])
        v.addSeparator()
        a = _reg(QAction("3D ビューの全体を表示 (F)", self), "act.frame_all")
        a.triggered.connect(self.view.frame_all)
        v.addAction(a)
        dm_menu = v.addMenu("3D 表示モード")
        self._menu_display = dm_menu
        for dk in DISPLAY_MODES:
            _reg(self._action(dm_menu, _DISPLAY_LABEL[dk], None, lambda m=dk: self.set_display_mode(m)), f"disp.{dk}")
        lang_menu = v.addMenu("言語 / Language")
        self._menu_lang = lang_menu
        self._lang_group = QActionGroup(self)
        self._lang_group.setExclusive(True)
        self.lang_actions: dict[str, QAction] = {}
        for code in i18n.LANGS:
            la = QAction(i18n.LANG_NAMES[code], self)
            la.setCheckable(True)
            la.setChecked(code == i18n.get_lang())
            la.triggered.connect(lambda _c=False, lc=code: self.set_language(lc))
            self._lang_group.addAction(la)
            lang_menu.addAction(la)
            self.lang_actions[code] = la
        v.addSeparator()
        _reg(self._action(v, "タイムラインの全体", "\\", self.seq_timeline.fit, True), "act.fit_tl")
        _reg(self._action(v, "ズームイン", ["+", "="], lambda: self.seq_timeline.zoom(1), True), "act.zoom_in")
        _reg(self._action(v, "ズームアウト", "-", lambda: self.seq_timeline.zoom(-1), True), "act.zoom_out")
        v.addSeparator()
        _reg(self._action(v, "前の編集点", "Up", lambda: self.goto_edit_point(-1), True), "act.prev_edit")
        _reg(self._action(v, "次の編集点", "Down", lambda: self.goto_edit_point(1), True), "act.next_edit")
        _reg(self._action(v, "10 フレーム戻る", "Shift+Left", lambda: self.step(-10)), "act.step_back")
        _reg(self._action(v, "10 フレーム進む", "Shift+Right", lambda: self.step(10)), "act.step_fwd")
        v.addSeparator()
        _reg(self._action(v, "選んだブロックの素材を表示", ["Return", "Enter"], lambda: self.show_source(self._sel_index()), True), "act.show_source")
        _reg(self._action(v, "結果を表示 / 選択を外す", "Escape", self.escape), "act.escape")
        self._gap_menu()
        h = self.menuBar().addMenu("ヘルプ(&H)")
        self._menu_help = h
        a = _reg(QAction("使い方", self), "act.usage")
        a.triggered.connect(self._help)
        h.addAction(a)

    def set_language(self, lang: str, *, save: bool = True) -> None:
        code = i18n.set_lang(lang)
        if save:
            self.settings.setValue("ui/language", code)
        for lc, act in getattr(self, "lang_actions", {}).items():
            act.blockSignals(True)
            act.setChecked(lc == code)
            act.blockSignals(False)
        self.retranslate_ui()

    def retranslate_ui(self) -> None:
        t = i18n.t
        self._menu_file.setTitle(t("menu.file"))
        self._menu_edit.setTitle(t("menu.edit"))
        self._menu_view.setTitle(t("menu.view"))
        for act in self.menuBar().actions():
            m = act.menu()
            if m is not None and m not in (self._menu_file, self._menu_edit, self._menu_view, self._menu_help):
                m.setTitle(t("menu.gen"))
        self._menu_help.setTitle(t("menu.help"))
        self._menu_display.setTitle(t("menu.display_mode"))
        self._menu_lang.setTitle(t("menu.language"))
        for act, key in self._tr_actions:
            act.setText(t(key))
        for dk, dock in self._docks.items():
            dock.setWindowTitle(t(f"dock.{dk}"))
        self._prog_badge.setText(t("mon.program_badge"))
        self._prog_title.setText(t("mon.program_title"))
        self.transport_bar.retranslate_ui()
        self.source_monitor.retranslate_ui()
        self.media_bin.retranslate_ui()
        self.seq.retranslate_ui()
        self.gap_panel.retranslate_ui()
        self.clip_inspector.retranslate_ui()
        self.bones.setHeaderLabels([t("bone.name"), "T", "R", "S"])
        # つなぎ目・仕上げフォームのラベルと選択肢
        for w, key in (
            (self.joint_combo, "joint.joint"),
            (self.blend_spin, "joint.blend"),
            (self.easing_combo, "joint.easing"),
            (self.root_combo, "joint.root"),
        ):
            lab = self._joint_form.labelForField(w)
            if lab is not None:
                lab.setText(t(key))
        # 位置合わせの行ラベル
        for row in range(self._joint_form.rowCount()):
            it_f = self._joint_form.itemAt(row, QFormLayout.FieldRole)
            it_l = self._joint_form.itemAt(row, QFormLayout.LabelRole)
            if it_f and it_l and it_f.widget() and it_f.widget().layout() and it_f.widget().findChildren(QRadioButton):
                it_l.widget().setText(t("joint.align"))
        align_keys = {"position": "joint.align_pos", "position+yaw": "joint.align_pos_yaw", "none": "joint.align_none"}
        for rb in self.align_group.buttons():
            mode = rb.property("mode")
            if mode in align_keys:
                rb.setText(t(align_keys[mode]))
        self.easing_combo.blockSignals(True)
        for i, key in enumerate(("joint.easing_smooth", "joint.easing_linear")):
            if i < self.easing_combo.count():
                self.easing_combo.setItemText(i, t(key))
        self.easing_combo.blockSignals(False)
        if self.root_combo.count() > 0 and self.root_combo.itemData(0) is None:
            self.root_combo.setItemText(0, t("joint.auto"))
        self.loop_enable.setText(t("fin.loop_enable"))
        self.hip_chk.setText(t("fin.hip_height"))
        self.take_chk.setText(t("fin.rename_takes"))
        for w, key in ((self.loop_blend_spin, "fin.blend"), (self.loop_root_combo, "fin.root")):
            lab = self._finish_form.labelForField(w)
            if lab is not None:
                lab.setText(t(key))
        self.loop_root_combo.blockSignals(True)
        for i, key in enumerate(("fin.loop_inplace", "fin.loop_travel", "fin.loop_travel_yaw")):
            if i < self.loop_root_combo.count():
                self.loop_root_combo.setItemText(i, t(key))
        self.loop_root_combo.blockSignals(False)
        for tb in self.findChildren(QTabBar):
            tb.setElideMode(Qt.ElideNone)
            tb.setUsesScrollButtons(False)
        bd = getattr(self, "_batch_dialog", None)
        if bd is not None:
            try:
                bd.retranslate_ui()
            except RuntimeError:
                self._batch_dialog = None
        self._refresh_clip_box()
        self.timeline.update()
        self.source_monitor.timeline.update()

    def _typing(self) -> bool:
        fw = QApplication.focusWidget()
        return isinstance(fw, (QAbstractSpinBox, QLineEdit, QPlainTextEdit, QComboBox))

    _WIDGET_KEYS = (Qt.Key_Up, Qt.Key_Down, Qt.Key_Return, Qt.Key_Enter)

    def eventFilter(self, obj, ev) -> bool:
        """入力欄・一覧にフォーカスがあるときのキーの行き先を決める(監査3 #1, #2)。

        - ↑ / ↓ / Enter は部品に渡す(ウィンドウのショートカットにしない)。
        - 数値欄の中の Ctrl+Z / Ctrl+Y は、欄の中の取り消しではなく、アプリの元に戻す/やり直しにする。"""
        if ev.type() == QEvent.ShortcutOverride:
            fw = QApplication.focusWidget()
            if fw is not None and fw is obj and (fw is self or self.isAncestorOf(fw)):
                spin = isinstance(fw, QAbstractSpinBox) or isinstance(fw.parentWidget(), QAbstractSpinBox)
                if spin and (ev.matches(QKeySequence.Undo) or ev.matches(QKeySequence.Redo)
                             or ev.keyCombination().toCombined() == QKeySequence("Ctrl+Y")[0].toCombined()):
                    ev.ignore()
                    return True
                mods = ev.modifiers() & ~Qt.KeypadModifier
                if (mods == Qt.NoModifier and ev.key() in self._WIDGET_KEYS
                        and isinstance(fw, (QAbstractSpinBox, QLineEdit, QPlainTextEdit, QComboBox,
                                            QAbstractItemView))):
                    ev.accept()
                    return True
        return super().eventFilter(obj, ev)

    # ---------------------------------------------------------------- 編集状態(§6.6)
    def commit(self, after: sq.SeqSpec, text: str, merge_key=None, later: bool = False) -> None:
        if after == self.spec:
            return
        self.undo_stack.push(SpecCommand(self, self.spec, after, text, merge_key, later))

    def _apply_spec(self, spec: sq.SeqSpec, later: bool = False, select: int | None = None) -> None:
        if self.seq_timeline._state != "idle":
            # ドラッグ中に spec が変わったら、古い番号のまま確定しないよう取り消す(監査3 #5)
            self.seq_timeline.cancel_drag(emit=False)
            self.lap_timer.stop()
            self._lap_preview = None
        self._anchor = self._playhead_anchor()
        self.spec = spec
        self._rebuild_st()
        valid_uids = {s.uid for s in spec.segs}
        self.sel_uids = [u for u in self.sel_uids if u in valid_uids]
        if self.sel_kind == "seg":
            if self.sel_uids:
                self.sel_uid = self.sel_uids[0]
            elif self._sel_index() < 0:
                self.sel_kind, self.sel_uid = "none", None
        if self.sel_kind == "joint" and not (0 <= self.sel_joint < len(spec.joints)):
            self.sel_kind, self.sel_joint = "none", -1
        self._load_finish_ui()
        self._save_finish_settings()  # 元に戻した設定も次の起動に残す(監査3 #8)
        self._sync_audio_timeline()
        self._refresh_all(select=select, recompute=not later)
        if later:
            self.schedule_recompute()

    def _rebuild_st(self) -> None:
        sp = self.spec
        st = _State(rename_takes=self.st.rename_takes)
        st.entries = [Entry(s.path, self.media[s.path], s.start, s.end, s.uid) for s in sp.segs]
        st.joints = [Joint(j.blend, j.align, j.gap) for j in sp.joints]
        for k in ("easing", "root_bone", "loop_enabled", "loop_blend", "loop_root", "hip_height"):
            setattr(st, k, getattr(sp, k))
        self.st = st
        self._st_snapshot = self._st_key(st)

    @staticmethod
    def _st_key(st: _State):
        return (tuple((e.path, e.start, e.end, e.uid, id(e.clip)) for e in st.entries),
                tuple((j.blend, j.align, j.gap) for j in st.joints),
                st.easing, st.root_bone, st.loop_enabled, st.loop_blend, st.loop_root, st.hip_height)

    def _pull_st(self) -> None:
        """古い書き方(st を直接書き換える)を spec に取り込む。"""
        if self._st_key(self.st) == getattr(self, "_st_snapshot", None):
            return
        st = self.st
        for e in st.entries:
            self.media.setdefault(e.path, e.clip)
        uids = [e.uid for e in st.entries]
        if len(set(uids)) != len(uids) or 0 in uids:
            base = max(uids + [0]) + 1
            uids = [base + i for i in range(len(uids))]
        segs = tuple(sq.Seg(u, e.path, e.start, e.end, e.clip.n_frames) for u, e in zip(uids, st.entries))
        old = list(self.spec.joints)
        joints = tuple(dataclasses.replace(old[k] if k < len(old) else sq.Junction(), blend=j.blend, align=j.align,
                                           gap=j.gap) for k, j in enumerate(st.joints))
        spec = sq.SeqSpec(segs, joints, st.easing, st.root_bone, st.hip_height, st.loop_enabled, st.loop_blend,
                          st.loop_root, self.spec.audio_clips)
        try:
            sq.validate(spec)
        except ValueError:
            self._rebuild_st()
            return
        if spec != self.spec:
            self.undo_stack.push(SpecCommand(self, self.spec, spec, "変更", apply_first=False))
            self.spec = spec
        self._rebuild_st()

    # ---------------------------------------------------------------- ファイル
    def _last_dir(self, key: str) -> str:
        d = self.settings.value(key, "")
        if d and os.path.isdir(d):
            return d
        return QStandardPaths.writableLocation(QStandardPaths.DocumentsLocation)

    def open_new_dialog(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "開く", self._last_dir("lastOpenDir"),
                                                "モーション / プロジェクト (*.fbx *.bvh *.meproj);;FBX (*.fbx);;BVH (*.bvh);;プロジェクト (*.meproj)")
        if not paths or not self.maybe_save():
            return
        proj = [p for p in paths if p.lower().endswith(".meproj")]
        if proj:
            self.open_project(proj[0])
        else:
            self.open_new(paths)

    def open_new(self, paths: list[str]) -> None:
        """今のクリップを閉じて paths を開く。「仕上げ」の設定は引き継ぐ(監査2 #1)。履歴は消す。"""
        self._pull_st()
        self.sel_kind, self.sel_uid, self.sel_joint = "none", None, -1
        keep = {k: getattr(self.spec, k) for k in _SPEC_FINISH}
        self.undo_stack.clear()
        self.result = None
        # 履歴を消すので素材も読み直してよい(書き直したファイルを開き直したとき古い内容を出さない。監査3 #4)
        self.media.clear()
        self.bin_paths.clear()
        self.bin_marks.clear()
        self.bin_markers.clear()
        self._bin_preview_path = None
        self.source_monitor.clear()
        self.set_source_monitor_visible(False)
        self._sync_clip_markers()
        self._cache.clear()
        self._compat_ok.clear()
        self._reset_gen_state()          # 前のプロジェクトの生成結果を持ち越さない(監査4 A08)
        self._saved_gen_keys = set()
        self._saved_rename_takes = None
        self._apply_spec(sq.SeqSpec(**keep), select=-1)
        self.add_files(paths)
        self.undo_stack.clear()
        self.project_path = None
        self._update_title()
        self.seq_timeline.fit()

    def open_dialog(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "クリップを追加", self._last_dir("lastOpenDir"),
                                                "モーション (*.fbx *.bvh);;FBX (*.fbx);;BVH (*.bvh)")
        if paths:
            self.add_files(paths)

    def _load_media(self, path: str, refresh_bin: bool = True) -> MotionClip:
        path = os.path.abspath(path)
        c = self.media.get(path)
        if c is None:
            # 大文字小文字だけ違うパスは同じ素材として共有する(監査3 #19)
            n = sq.norm_path(path)
            c = next((v for k, v in self.media.items() if sq.norm_path(k) == n), None)
            if c is None:
                c = load_clip(path)
            self.media[path] = c
        self._register_bin_media(path, c, refresh=refresh_bin)
        return c

    # ---------------------------------------------------------------- メディアビン
    def _register_bin_media(self, path: str, clip: MotionClip, refresh: bool = True) -> str:
        path = os.path.abspath(path)
        np_key = sq.norm_path(path)
        for existing in self.bin_paths:
            if sq.norm_path(existing) == np_key:
                self.bin_marks.setdefault(existing, (0, clip.n_frames - 1))
                return existing
        self.bin_paths.append(path)
        self.bin_marks.setdefault(path, (0, clip.n_frames - 1))
        if refresh:
            self._refresh_media_bin()
        return path

    def _refresh_media_bin(self) -> None:
        if not hasattr(self, "media_bin"):
            return
        items = []
        for p in self.bin_paths:
            clip = self.media.get(p)
            if clip is None:
                continue
            s, e = self.bin_marks.get(p, (0, clip.n_frames - 1))
            col = color_for_path(p, self._path_order)
            mark = f" [{s}–{e}]" if (s, e) != (0, clip.n_frames - 1) else ""
            text = f"{os.path.basename(p)}  ({clip.n_frames}f / {clip.duration:.1f}s){mark}"
            items.append((p, text, col))
        self.media_bin.set_items(items, active_path=self._bin_preview_path)

    def import_to_bin_dialog(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "メディアビンへ素材を追加", self._last_dir("lastOpenDir"),
                                                "モーション (*.fbx *.bvh);;FBX (*.fbx);;BVH (*.bvh)")
        if paths:
            self.import_to_bin(paths)

    def retarget_to_bin_dialog(self) -> None:
        if self._retarget_worker is not None and self._retarget_worker.isRunning():
            self.statusBar().showMessage("SOMA 変換を実行中です", 4000)
            return
        paths, _ = QFileDialog.getOpenFileNames(
            self, "RGB MoCap FBX を選択 (SOMA 変換)", self._last_dir("lastOpenDir"), "FBX (*.fbx)"
        )
        if paths:
            self.retarget_to_bin(paths)

    def retarget_to_bin(self, paths: list[str], *, target: str = "bin",
                        insert_index: int | None = None) -> _RetargetWorker | None:
        if not paths:
            return None
        if self._retarget_worker is not None and self._retarget_worker.isRunning():
            self.statusBar().showMessage("SOMA 変換を実行中です", 4000)
            return None
        self._retarget_ok = []
        self._retarget_errs = []
        self._retarget_target = (target, insert_index)
        root = self.mb_root() if hasattr(self, "mb_root") else None
        w = _RetargetWorker(paths, mb_root=root, parent=self)
        w.progress.connect(self._on_retarget_progress)
        w.converted.connect(self._on_retarget_converted)
        w.failed.connect(self._on_retarget_failed)
        w.finished.connect(self._on_retarget_finished)
        self._retarget_worker = w
        w.start()
        return w

    def _on_retarget_progress(self, idx: int, total: int, name: str) -> None:
        self.statusBar().showMessage(f"SOMA 変換中 ({idx}/{total}): {name}…")

    def _on_retarget_converted(self, src: str, dst: str) -> None:
        self.settings.setValue("lastOpenDir", os.path.dirname(os.path.abspath(src)))
        self._retarget_ok.append(dst)

    def _on_retarget_failed(self, src: str, err: str) -> None:
        self._retarget_errs.append((os.path.basename(src), err))

    def _on_retarget_finished(self) -> None:
        ok = list(self._retarget_ok)
        errs = list(self._retarget_errs)
        target, insert_idx = getattr(self, "_retarget_target", ("bin", None))
        self._retarget_worker = None
        if ok:
            if target == "timeline":
                self.add_files(ok)
                self.statusBar().showMessage(f"SOMA 変換完了: {len(ok)} 件をタイムラインへ追加しました", 6000)
            elif target == "timeline_at":
                dst = len(self.spec.segs) if insert_idx is None else max(0, min(len(self.spec.segs), int(insert_idx)))
                for i, p in enumerate(ok):
                    self.insert_from_bin(p, index=dst + i)
                self.statusBar().showMessage(f"SOMA 変換完了: {len(ok)} 件をタイムラインへ挿入しました", 6000)
            else:
                self.import_to_bin(ok)
                self.preview_bin_media(ok[0])
                self.statusBar().showMessage(f"SOMA 変換完了: {len(ok)} 件をメディアビンへ追加しました", 6000)
        if errs:
            summary = "\n".join(f"・{name}: {msg}" for name, msg in errs)
            self.statusBar().showMessage(f"SOMA 変換に失敗したファイルがあります ({len(errs)} 件)", 8000)
            if not getattr(self, "quiet", False):
                QMessageBox.warning(self, "SOMA 変換エラー", summary)

    def _classify_soma_paths(self, paths: list[str]) -> tuple[list[str], list[str]]:
        """FBX パス列を (SOMA 互換 / 読込エラー含む通常処理分, 非 SOMA 骨格) に分ける。"""
        from ..core.soma import soma_precheck
        soma_ps, non_soma_ps = [], []
        for raw in paths:
            p = os.path.abspath(raw)
            if os.path.splitext(p)[1].lower() == ".bvh":
                soma_ps.append(p)
                continue
            try:
                clip = self.media.get(p) or load_clip(p)
            except Exception:  # noqa: BLE001
                soma_ps.append(p)
                continue
            if soma_precheck(clip) is None:
                soma_ps.append(p)
            else:
                non_soma_ps.append(p)
        return soma_ps, non_soma_ps

    def _deliver_fbx(self, paths: list[str], target: str, insert_index: int | None = None) -> None:
        if not paths:
            return
        if target == "bin":
            self.import_to_bin(paths)
        elif target == "timeline_at":
            dst = len(self.spec.segs) if insert_index is None else max(0, min(len(self.spec.segs), int(insert_index)))
            for i, p in enumerate(paths):
                self.insert_from_bin(p, index=dst + i)
        else:
            self.add_files(paths)

    def handle_dropped_fbx(self, paths: list[str], target: str = "timeline",
                           insert_index: int | None = None, *, choice: str | None = None) -> str:
        """ドロップされた FBX に非 SOMA 骨格があれば SOMA 変換するか確認して取り込む。

        choice: テスト用オーバーライド ('convert' | 'keep' | 'cancel' | None)。
        戻り値: 実行した選択 ('direct' | 'convert' | 'keep' | 'cancel')。
        """
        if not paths:
            return "cancel"
        soma_ps, non_soma_ps = self._classify_soma_paths(paths)
        if not non_soma_ps:
            self._deliver_fbx(paths, target, insert_index)
            return "direct"
        if choice is None:
            if getattr(self, "quiet", False):
                self._deliver_fbx(paths, target, insert_index)
                return "keep"
            names = "\n".join(f"・{os.path.basename(p)}" for p in non_soma_ps[:6])
            if len(non_soma_ps) > 6:
                names += f"\n…ほか {len(non_soma_ps) - 6} 件"
            box = QMessageBox(
                QMessageBox.Question,
                i18n.t("drop.soma_title"),
                i18n.t("drop.soma_msg", n=len(non_soma_ps), names=names),
                parent=self,
            )
            btn_conv = box.addButton(i18n.t("drop.btn_convert"), QMessageBox.AcceptRole)
            btn_keep = box.addButton(i18n.t("drop.btn_keep"), QMessageBox.ActionRole)
            box.addButton(i18n.t("drop.btn_cancel"), QMessageBox.RejectRole)
            box.setDefaultButton(btn_conv)
            box.exec()
            clicked = box.clickedButton()
            if clicked is btn_conv:
                choice = "convert"
            elif clicked is btn_keep:
                choice = "keep"
            else:
                choice = "cancel"
        if choice == "cancel":
            return "cancel"
        if choice == "keep":
            self._deliver_fbx(paths, target, insert_index)
            return "keep"
        # convert: SOMA 済みはすぐ取り込み、非 SOMA はバックグラウンドで SOMA 変換後に取り込む
        if soma_ps:
            self._deliver_fbx(soma_ps, target, insert_index)
            if insert_index is not None:
                insert_index = int(insert_index) + len(soma_ps)
        self.retarget_to_bin(non_soma_ps, target=target, insert_index=insert_index)
        return "convert"

    def import_to_bin(self, paths: list[str]) -> int:
        added = 0
        last_p = None
        for raw in paths:
            p = os.path.abspath(raw)
            try:
                clip = self._load_media(p, refresh_bin=False)
            except MotionEditError as e:
                if not getattr(self, "quiet", False):
                    QMessageBox.warning(self, "読み込めません", f"{os.path.basename(p)}\n\n{e}")
                continue
            except Exception as e:  # noqa: BLE001
                self._unexpected(e)
                continue
            self.settings.setValue("lastOpenDir", os.path.dirname(p))
            last_p = self._register_bin_media(p, clip, refresh=False)
            added += 1
        self._refresh_media_bin()
        if added:
            self.statusBar().showMessage(f"メディアビンに {added} 件追加しました", 4000)
            if not self.spec.segs and last_p is not None:
                self.preview_bin_media(last_p)
        return added

    def set_source_monitor_visible(self, visible: bool) -> None:
        visible = bool(visible)
        if visible and self.source_monitor.path is None:
            cand = self.media_bin.current_path() if hasattr(self, "media_bin") else None
            if not cand and self.bin_paths:
                cand = self.bin_paths[0]
            if cand and cand in self.media:
                clip = self.media[cand]
                s, e = self.bin_marks.get(cand, (0, clip.n_frames - 1))
                self._bin_preview_path = cand
                self._ensure_soma_mesh_for(clip)
                self.source_monitor.set_media(cand, clip, s, e, markers=self.bin_markers.get(cand, {}))
        was_visible = self.source_monitor.isVisible()
        self.source_monitor.setVisible(visible)
        self._program_header.setVisible(visible)
        self.transport_bar.set_source_visible(visible)
        if "source_monitor" in getattr(self, "act", {}):
            self.act["source_monitor"].blockSignals(True)
            self.act["source_monitor"].setChecked(visible)
            self.act["source_monitor"].blockSignals(False)
        if visible and not was_visible:
            total = max(480, self.monitor_splitter.width())
            half = total // 2
            self.monitor_splitter.setSizes([half, total - half])
        elif not visible:
            self.source_monitor.stop()

    def close_source_monitor(self) -> None:
        self._bin_preview_path = None
        self.set_source_monitor_visible(False)
        self._refresh_media_bin()

    def _on_source_range_changed(self, path: str, s: int, e: int) -> None:
        p = os.path.abspath(path)
        self.bin_marks[p] = (int(s), int(e))
        self._refresh_media_bin()

    def _on_source_markers_changed(self, path: str, markers: dict) -> None:
        p = os.path.abspath(path)
        clean = {int(k): str(v) for k, v in (markers or {}).items()}
        if clean:
            self.bin_markers[p] = clean
        else:
            self.bin_markers.pop(p, None)
        self._sync_clip_markers()

    def _sync_clip_markers(self) -> None:
        if hasattr(self.seq_timeline, "set_clip_markers"):
            self.seq_timeline.set_clip_markers(self.bin_markers)

    def preview_bin_media(self, path: str) -> None:
        p = os.path.abspath(path)
        if p not in self.media:
            try:
                self._load_media(p)
            except Exception:  # noqa: BLE001
                return
        clip = self.media[p]
        self._bin_preview_path = p
        self._ensure_soma_mesh_for(clip)
        s, e = self.bin_marks.get(p, (0, clip.n_frames - 1))
        self.source_monitor.set_media(p, clip, s, e, markers=self.bin_markers.get(p, {}))
        self.set_source_monitor_visible(True)
        self._refresh_media_bin()

    def insert_from_bin(self, path: str, mode: str = "after", index: int | None = None) -> bool:
        self._pull_st()
        p = os.path.abspath(path)
        had = p in self.media
        try:
            clip = self._load_media(p)
            if self.spec.segs:
                head = self.media[self.spec.segs[0].path]
                self._check_compat(head, clip)
                clip = self._match_media_to_head(p, head, clip)
        except MotionEditError as e:
            if not had:
                self.media.pop(p, None)
            if not getattr(self, "quiet", False):
                QMessageBox.warning(self, "挿入できません", f"{os.path.basename(p)}\n\n{e}")
            else:
                self.statusBar().showMessage(str(e), 5000)
            return False
        except Exception as e:  # noqa: BLE001
            self._unexpected(e)
            return False
        s, e = self.bin_marks.get(p, (0, clip.n_frames - 1))
        s = max(0, min(s, clip.n_frames - 1))
        e = max(s, min(e, clip.n_frames - 1))
        if index is not None:
            idx = max(0, min(len(self.spec.segs), int(index)))
        elif mode == "start":
            idx = 0
        elif mode == "end":
            idx = len(self.spec.segs)
        else:
            si = self._sel_index()
            idx = si + 1 if (self.sel_kind == "seg" and si >= 0) else len(self.spec.segs)
        first = not self.spec.segs
        seg = sq.make_seg(sq.next_uid(self.spec), p, clip.n_frames, s, e)
        self.commit(sq.insert(self.spec, idx, seg), "ビンから挿入")
        self.select_block(idx)
        if first:
            self.seq_timeline.fit()
        self._refresh_media_bin()
        return True

    def _on_timeline_media_dropped(self, path: str, dst: int) -> None:
        p = os.path.abspath(path)
        if p not in self.media:
            self.handle_dropped_fbx([p], target="timeline_at", insert_index=dst)
        else:
            self.insert_from_bin(p, index=dst)

    def reset_bin_marks(self, path: str) -> None:
        p = os.path.abspath(path)
        clip = self.media.get(p)
        if clip is None:
            return
        self.bin_marks[p] = (0, clip.n_frames - 1)
        if self.source_monitor.path and sq.norm_path(self.source_monitor.path) == sq.norm_path(p):
            self.source_monitor.set_range(0, clip.n_frames - 1)
        self._refresh_media_bin()

    def remove_from_bin(self, path: str) -> bool:
        p = os.path.abspath(path)
        np_key = sq.norm_path(p)
        if any(sq.norm_path(s.path) == np_key for s in self.spec.segs):
            self.statusBar().showMessage("タイムラインで使用中の素材はビンから削除できません", 5000)
            return False
        self.bin_paths = [x for x in self.bin_paths if sq.norm_path(x) != np_key]
        for k in [k for k in self.bin_marks if sq.norm_path(k) == np_key]:
            self.bin_marks.pop(k, None)
        for k in [k for k in self.bin_markers if sq.norm_path(k) == np_key]:
            self.bin_markers.pop(k, None)
        self._sync_clip_markers()
        if self._bin_preview_path and sq.norm_path(self._bin_preview_path) == np_key:
            self._bin_preview_path = None
        if self.source_monitor.path and sq.norm_path(self.source_monitor.path) == np_key:
            self.source_monitor.clear()
            self.set_source_monitor_visible(False)
        self._refresh_media_bin()
        return True

    def mark_in(self) -> None:
        if self.source_monitor.isVisible() and self.source_monitor.path:
            self.source_monitor.mark_in()
            return
        r = self.seq.current()
        if 0 <= r < len(self.spec.segs):
            f = self.timeline.frame
            seg = self.spec.segs[r]
            s = max(0, min(f, seg.src_frames - 1))
            self._on_range(s, max(s, seg.end))

    def mark_out(self) -> None:
        if self.source_monitor.isVisible() and self.source_monitor.path:
            self.source_monitor.mark_out()
            return
        r = self.seq.current()
        if 0 <= r < len(self.spec.segs):
            f = self.timeline.frame
            seg = self.spec.segs[r]
            e = max(0, min(f, seg.src_frames - 1))
            self._on_range(min(seg.start, e), e)

    def insert_preview_to_timeline(self) -> None:
        if self.source_monitor.isVisible() and self.source_monitor.path:
            self.insert_from_bin(self.source_monitor.path, mode="after")
            return
        cur = self.media_bin.current_path() if hasattr(self, "media_bin") else None
        p = cur or self._bin_preview_path
        if p:
            self.insert_from_bin(p, mode="after")

    def _check_compat(self, first: MotionClip, other: MotionClip) -> None:
        key = (id(first), id(other), self.spec.root_bone)
        if key in self._compat_ok or first is other:
            return
        check_compatible(first, other, self.spec.root_bone)
        self._compat_ok.add(key)

    def _match_media_to_head(self, path: str, head: MotionClip, clip: MotionClip) -> MotionClip:
        """追加クリップの単位系・FPS が先頭クリップと違う場合、先頭に合わせて自動変換する。"""
        matched, notes = match_clip_to(clip, head)
        if notes:
            self.media[path] = matched
            if path in self.bin_marks:
                self.bin_marks[path] = (0, matched.n_frames - 1)
            self._compat_ok.add((id(head), id(matched), self.spec.root_bone))
            self.statusBar().showMessage(f"{os.path.basename(path)}: " + " / ".join(notes), 6000)
        return matched

    def add_file(self, path: str) -> bool:
        return self.add_files([path]) > 0

    def add_files(self, paths: list[str]) -> int:
        """ファイルを順に読み込み、選んだブロックの後ろ(なければ末尾)に、この順で入れる。1 手にまとめる(監査3 #3, #15)。"""
        self._pull_st()
        new = self.spec
        idx = len(new.segs)
        si = self._sel_index()
        if self.sel_kind == "seg" and si >= 0:
            idx = si + 1
        first = not new.segs
        added = 0
        for path in paths:
            path = os.path.abspath(path)
            had = path in self.media
            try:
                clip = self._load_media(path)
                if new.segs:
                    head = self.media[new.segs[0].path]
                    try:
                        self._check_compat(head, clip)
                    except MotionEditError:
                        if not had:
                            self.media.pop(path, None)
                        raise
                    clip = self._match_media_to_head(path, head, clip)
            except MotionEditError as e:
                QMessageBox.warning(self, "追加できません", f"{os.path.basename(path)}\n\n{e}")
                continue
            except Exception as e:  # noqa: BLE001
                self._unexpected(e)
                continue
            self.settings.setValue("lastOpenDir", os.path.dirname(path))
            new = sq.insert(new, min(idx, len(new.segs)), sq.make_seg(sq.next_uid(new), path, clip.n_frames))
            idx += 1
            added += 1
        if not added:
            return 0
        self.commit(new, "クリップを追加")
        if self.sel_kind == "seg" and si >= 0:
            self.select_block(idx - 1)  # 追加したブロックを選ぶ(続けて追加しても順に並ぶ)
        if first:
            self.seq.set_entries(self.st.entries, 0)
            self._refresh_display()
            self.seq_timeline.fit()
        return added

    def _check_head_change(self, new_spec: sq.SeqSpec) -> bool:
        """先頭のブロックが変わるとき、新しい先頭と残り全部の互換を調べる。"""
        if not new_spec.segs or not self.spec.segs or new_spec.segs[0].path == self.spec.segs[0].path:
            return True
        head = self.media[new_spec.segs[0].path]
        try:
            for s in new_spec.segs[1:]:
                self._check_compat(head, self.media[s.path])
        except MotionEditError as ex:
            QMessageBox.warning(self, "この操作はできません", str(ex))
            return False
        return True

    def _remove(self, row: int) -> None:
        self._pull_st()
        if not (0 <= row < len(self.spec.segs)):
            return
        new = sq.remove(self.spec, row)
        if self._check_head_change(new):
            self.commit(new, "削除")

    def _move(self, row: int, d: int) -> None:
        self._pull_st()
        j = row + d
        if 0 <= row < len(self.spec.segs) and 0 <= j < len(self.spec.segs):
            self._move_to(row, j, select_row=j)

    def _move_to(self, src: int, dst: int, select_row: int | None = None) -> None:
        self._pull_st()
        try:
            new = sq.move(self.spec, src, dst)
        except ValueError as e:
            self.statusBar().showMessage(str(e), 5000)
            return
        if new is self.spec or not self._check_head_change(new):
            self._refresh_timeline()
            return
        if select_row is not None and self.seq.current() >= 0:
            self.seq.list.blockSignals(True)
            self.seq.list.setCurrentRow(select_row)
            self.seq.list.blockSignals(False)
        self.commit(new, "並べ替え")

    # ---------------------------------------------------------------- 結果の計算
    def effective_blends(self) -> list[int]:
        """指定値を、今の範囲で使える上限に切った値(指定値そのものは変えない)。"""
        self._pull_st()
        return sq.effective_blends(self.spec)

    def max_blend(self, k: int) -> int:
        """つなぎ目 k に指定できる上限(前後のつなぎ目は実効値で数える)。"""
        return sq.max_blend(self.spec, k)

    def _recompute(self) -> None:
        self.recalc_timer.stop()
        self._pull_st()
        self.result_error = None
        self.loop_note = ""
        self.result_offset = 0
        t0 = time.perf_counter()
        self.seq_layout = sq.layout(self.spec)
        if not self.spec.segs:
            self.result = None
        else:
            try:
                res = sq.assemble(self.spec, self.media, gens=self.gens, soma_ref=self.soma_ref, cache=self._cache)
                self.result = res.clip
                self.loop_note = res.loop_note
                self.result_offset = res.loop_offset
                self._after_recompute(res)
            except (MotionEditError, ValueError) as e:
                self.result = None
                self.result_error = str(e)
            except Exception as e:  # noqa: BLE001
                self.result = None
                self.result_error = f"想定外のエラー: {e}"
                traceback.print_exc()
        if self.result is None:
            self._after_recompute(None)
        self._last_recompute_ms = (time.perf_counter() - t0) * 1000
        self._refresh_display()
        self._load_joint_ui()

    def effective_loop_blend(self, n_frames: int) -> int:
        return max(0, min(self.spec.loop_blend, (n_frames - 1) // 2))

    # ---------------------------------------------------------------- 仕上げ
    def _load_finish_settings(self) -> None:
        cfg = self.settings

        def b(key, default):
            v = cfg.value(key, default)
            if isinstance(v, bool):
                return v
            v = str(v).strip().lower()
            if v in ("true", "1"):
                return True
            if v in ("false", "0"):
                return False
            return default  # 読めない値は既定に戻す(監査2 #5)
        try:
            lb = max(1, int(cfg.value("loop/blend", 10)))
        except (TypeError, ValueError):
            lb = 10
        r = cfg.value("loop/root", "inplace")
        self.spec = dataclasses.replace(self.spec, loop_enabled=b("loop/enabled", False), loop_blend=lb,
                                        loop_root=r if r in _LOOP_ROOT_LABEL else "inplace",
                                        hip_height=b("export/hip_height", True))
        self.st.rename_takes = b("export/rename_takes", True)
        self._rebuild_st()
        self._load_finish_ui()

    def _load_finish_ui(self) -> None:
        widgets = (self.loop_enable, self.loop_blend_spin, self.loop_root_combo, self.hip_chk, self.take_chk)
        for w in widgets:
            w.blockSignals(True)
        self.loop_enable.setChecked(self.spec.loop_enabled)
        self.loop_blend_spin.setValue(self.spec.loop_blend)
        self.loop_root_combo.setCurrentIndex(self.loop_root_combo.findData(self.spec.loop_root))
        self.hip_chk.setChecked(self.spec.hip_height)
        self.take_chk.setChecked(self.st.rename_takes)
        for w in widgets:
            w.blockSignals(False)
        self._update_finish_ui()

    def _save_finish_settings(self) -> None:
        cfg = self.settings
        cfg.setValue("loop/enabled", self.spec.loop_enabled)
        cfg.setValue("loop/blend", self.spec.loop_blend)
        cfg.setValue("loop/root", self.spec.loop_root)
        cfg.setValue("export/hip_height", self.spec.hip_height)
        cfg.setValue("export/rename_takes", self.st.rename_takes)

    def _finish_changed(self, *_args, merge: bool = False) -> None:
        self._pull_st()
        self.st.rename_takes = self.take_chk.isChecked()
        new = sq.replace_settings(self.spec, loop_enabled=self.loop_enable.isChecked(),
                                  loop_blend=self.loop_blend_spin.value(),
                                  loop_root=self.loop_root_combo.currentData() or "inplace",
                                  hip_height=self.hip_chk.isChecked())
        self.commit(new, "仕上げの変更", ("loop_blend",) if merge else None, later=True)
        self._save_finish_settings()
        self._update_finish_ui()

    def set_finish(self, **kw) -> None:
        """プログラムから仕上げの設定を変える(テスト用)。キーは _State の名前。"""
        self._pull_st()
        if "rename_takes" in kw:
            self.st.rename_takes = bool(kw.pop("rename_takes"))
        new = sq.replace_settings(self.spec, **kw) if kw else self.spec
        if new != self.spec:
            self.commit(new, "仕上げの変更")
        else:
            self._load_finish_ui()
            self._recompute()

    def _update_finish_ui(self) -> None:
        on = self.spec.loop_enabled
        self.loop_blend_spin.setEnabled(on)
        self.loop_root_combo.setEnabled(on)
        lp = self.result.loop if self.result is not None else None
        if not on:
            self.finish_hint.setText("")
        elif lp:
            txt = f"周期 {lp['period']} f・1 周の移動 {lp['travel']:.2f} m\n出力は元のフレーム {lp['blend']} から始まります"
            if lp["blend"] != self.spec.loop_blend:
                txt += f"\n(結果が短いのでブレンドは {lp['blend']} f)"
            self.finish_hint.setText(txt)
        else:
            self.finish_hint.setText(getattr(self, "loop_note", ""))

    def schedule_recompute(self) -> None:
        self.recalc_timer.start()

    # ---------------------------------------------------------------- 表示
    def _refresh_all(self, select: int | None = None, recompute: bool = True) -> None:
        cur = self.seq.current() if select is None else select
        if cur >= len(self.st.entries):
            cur = -1
        self.seq.set_entries(self.st.entries, cur)
        self._mark_list_selection()
        self._refresh_joint_list()
        self._refresh_root_combo()
        self._refresh_clip_box()
        if recompute:
            self._recompute()
        else:
            self.seq_layout = sq.layout(self.spec)
            self._refresh_timeline()

    def display_clip(self) -> tuple[MotionClip | None, bool]:
        """表示中のクリップと、それが素材(切り出し前)かどうか。タイムラインは常にシーケンス結果を表示する。"""
        return self.result, False

    def _refresh_display(self) -> None:
        self._update_finish_ui()
        clip, source = self.display_clip()
        if clip is not None:
            self._ensure_soma_mesh_for(clip)
        self.view.set_clip(clip)
        self.bones.set_clip(clip)
        n = clip.n_frames if clip is not None else 0
        if source:
            r = self.seq.current()
            if 0 <= r < len(self.st.entries):
                e = self.st.entries[r]
                self.timeline.set_content(n, [(0, n - 1, os.path.basename(e.path))], [], (e.start, e.end))
                self.mode_label.setText(f"素材: クリップ {r + 1} (I/O 範囲・Esc 戻る)")
            else:
                p = self._bin_preview_path
                s, e = self.bin_marks.get(p, (0, max(0, n - 1)))
                self.timeline.set_content(n, [(0, n - 1, os.path.basename(p))], [], (s, e))
                self.mode_label.setText(f"ソース: {os.path.basename(p)} (I/O 範囲・, 挿入)")
            self.stack.setCurrentIndex(1)
        else:
            segs, ovs = self._result_layout()
            marker = None
            lp = clip.loop if clip is not None else None
            if lp:
                # ループ化した結果: 出力のフレーム j は連結結果の j + N。連結の区切りを N 左へずらして残し、
                # 末尾の混ぜる区間と閉じのフレームを重ねる(監査2 #10)
                L, N = lp["period"], lp["blend"]
                segs = [(max(0, s0 - N), min(L, e0 - N), lab) for s0, e0, lab in segs if e0 - N >= 0 and s0 - N <= L]
                if segs:  # 最後の区切りは閉じのフレームまで
                    segs[-1] = (segs[-1][0], L, segs[-1][2])
                ovs = [(s0 - N, e0 - N) for s0, e0 in ovs if s0 - N >= 0 and e0 - N <= L - N - 1]
                ovs.append((L - N, L - 1))
                marker = L
            self.timeline.set_content(n, segs, ovs, None, marker)
            self.mode_label.setText("")
            self.stack.setCurrentIndex(0)
            if self._anchor is not None:
                f = self._anchor_frame(self._anchor)
                if f is not None:
                    self.timeline.frame = f
            self._anchor = None
        self._refresh_timeline()
        self.frame_spin.blockSignals(True)
        self.frame_spin.setRange(0, max(0, n - 1))
        self.frame_spin.blockSignals(False)
        self.frame_total.setText(f"/ {max(0, n - 1)}")
        self.export_btn.setEnabled(self.result is not None)
        self.set_frame(min(self.timeline.frame, max(0, n - 1)))
        self._refresh_info()

    @staticmethod
    def _short_clip_name(path: str) -> str:
        """タイムライン表示用の短いクリップ名(日付プレフィックスと拡張子を省いて動作名を優先)。"""
        import re
        stem = os.path.splitext(os.path.basename(path))[0]
        short = re.sub(r"^\d{6,8}_(?:Person_)?", "", stem)
        return short or stem

    def _refresh_timeline(self, spec: sq.SeqSpec | None = None, lay: sq.Layout | None = None) -> None:
        spec = self.spec if spec is None else spec
        lay = sq.layout(spec) if lay is None else lay
        labels = [f"{k + 1} {self._short_clip_name(s.path)}" for k, s in enumerate(spec.segs)]
        colors = [color_for_path(s.path, self._path_order) for s in spec.segs]
        res = self.result
        lp = res.loop if res is not None else None
        offset = self.result_offset if lp else 0
        closing = lp["period"] if lp else None
        tail = (lp["period"] - lp["blend"], lp["period"] - 1) if lp else None
        self.seq_timeline.set_content(spec, lay, labels, colors, offset=offset,
                                      n_out=res.n_frames if res is not None else 0, closing=closing, loop_tail=tail)
        idxs = self._sel_indices()
        if self.sel_kind == "seg" and idxs:
            if len(idxs) > 1:
                self.seq_timeline.set_selected_indices(idxs)
            else:
                self.seq_timeline.set_selection("seg", idxs[0])
        elif self.sel_kind == "joint":
            self.seq_timeline.set_selection("joint", self.sel_joint)
        else:
            self.seq_timeline.set_selection("none", -1)
        self._sync_scrollbar()

    def _result_layout(self):
        lay = self.seq_layout if self.seq_layout is not None else sq.layout(self.spec)
        segs = [(lay.pos[k], lay.pos[k] + lay.length[k] - 1, f"{k + 1} {os.path.basename(s.path)}")
                for k, s in enumerate(self.spec.segs)]
        ovs = [(g.x0, g.x1) for g in lay.junctions if g.kind == "blend"]
        return segs, ovs

    def _refresh_info(self) -> None:
        lines = []
        clip, source = self.display_clip()
        if clip is not None:
            sk = clip.skeleton
            ax = "XYZ"
            lines += [
                f"{'素材' if source else '結果'}: {os.path.basename(clip.source_path)}",
                f"fps: {clip.fps:g}   フレーム: {clip.n_frames}(0〜{clip.n_frames - 1}、{clip.duration:.2f} 秒)",
                f"上方向: {'+' if sk.up_sign >= 0 else '-'}{ax[sk.up_axis]}   1 単位 = {sk.unit_scale:g} cm",
                f"モデル: {sk.n_bones}(LimbNode {len(sk.limb_indices())})",
                f"ルート: {sk.names[clip.root_index] if clip.root_index >= 0 else 'なし'}",
                "フレーム番号は 0 始まり(Blender では 1 から表示されます)",
            ]
        lp = clip.loop if clip is not None else None
        if lp:
            lines += ["", f"ループ: ブレンド {lp['blend']} f、周期 {lp['period']} f、ルート {_LOOP_ROOT_LABEL[lp['root']]}、"
                          f"1 周の移動 {lp['travel']:.3f} m" + (f"、旋回 {lp['yaw_deg']:.1f}°" if lp['root'] == 'travel+yaw' else ""),
                      "(繰り返し再生では 1 周ごとに元の位置へ戻ります)"]
        if getattr(self, "loop_note", "") and self.spec.loop_enabled:
            lines += ["", self.loop_note]
        if self.result_error:
            lines += ["", f"エラー: {self.result_error}"]
        ws = list(clip.warnings) if clip is not None else []
        if ws:
            lines += ["", "警告:"] + [f"・{w}" for w in ws]
        if source and self.result is not None and len(self.st.entries) > 1:
            extra = [w for w in self.result.warnings if w not in ws]
            if extra:
                lines += ["", "連結結果の警告:"] + [f"・{w}" for w in extra]
        if self.gap_infos:
            lines += ["", "すき間:"]
            for g in self.gap_infos:
                st, msg = self.gap_state(g)
                lines.append(f"・つなぎ目 {g.joint + 1}→{g.joint + 2}: {st}" + (f"({msg})" if msg else ""))
        eff = sq.effective_blends(self.spec)
        cut_down = [k for k, j in enumerate(self.spec.joints) if j.gap == 0 and eff[k] != j.blend]
        if cut_down:
            lines += ["", "ブレンドの調整:"] + [
                f"・つなぎ目 {k + 1}→{k + 2}: 指定 {self.spec.joints[k].blend} f は範囲が短いので {eff[k]} f で計算しています"
                for k in cut_down]
        self.info.setPlainText("\n".join(lines))

    def _refresh_joint_list(self) -> None:
        self.joint_combo.blockSignals(True)
        cur = self.joint_combo.currentIndex()
        if self.sel_kind == "joint":
            cur = self.sel_joint
        self.joint_combo.clear()
        for k in range(len(self.spec.joints)):
            self.joint_combo.addItem(f"{k + 1} → {k + 2}")
        if self.spec.joints:
            self.joint_combo.setCurrentIndex(max(0, min(cur, len(self.spec.joints) - 1)))
        self.joint_combo.blockSignals(False)
        self._load_joint_ui()

    def _load_joint_ui(self) -> None:
        k = self.joint_combo.currentIndex()
        enabled = 0 <= k < len(self.spec.joints)
        for w in (self.blend_spin, self.root_combo):
            w.setEnabled(enabled or w is self.root_combo)
        for b in self.align_group.buttons():
            b.setEnabled(enabled)
        is_gap = enabled and self.spec.joints[k].gap > 0
        if enabled and is_gap:
            txt, can = self.gap_status_text(k)
            self.gap_panel.load(self.spec.joints[k], txt, can)
        else:
            self.gap_panel.load(self.spec.joints[k] if enabled else None, "", False)
        self._joint_form.setRowVisible(self.blend_spin, not is_gap)
        if is_gap:
            for b in self.align_group.buttons():
                b.setChecked(b.property("mode") == self.spec.joints[k].align)
            self.joint_hint.setText("すき間: 前後のクリップの間を MotionBricks の生成で埋めます。"
                                    "位置合わせは後ろのクリップの置き方です(位置 = 前後の速さから距離を見積もる)。")
            return
        if not enabled:
            self.joint_hint.setText("クリップを 2 本以上並べると、つなぎ目を設定できます。"
                                    "1 本だけなら、選んだ範囲の切り出し(カット)になります。")
            return
        j = self.spec.joints[k]
        mx = self.max_blend(k)
        self.blend_spin.blockSignals(True)
        self.blend_spin.setRange(0, max(mx, j.blend))  # 指定値は残し、超えた分は計算時に切る
        self.blend_spin.setValue(j.blend)
        self.blend_spin.blockSignals(False)
        for b in self.align_group.buttons():
            b.setChecked(b.property("mode") == j.align)
        self.easing_combo.blockSignals(True)
        self.easing_combo.setCurrentIndex(self.easing_combo.findData(self.spec.easing))
        self.easing_combo.blockSignals(False)
        eff = sq.effective_blends(self.spec)[k]
        if sq.is_through(self.spec, k) and j.blend > 0:
            hint = "連続(ブロックが短いのでブレンド 0 で計算しています。上限 0 フレーム)"
        elif sq.is_through(self.spec, k):
            hint = "連続(分割しただけ)。ブレンドを 1 以上にすると普通のつなぎ目になります"
        else:
            hint = f"ブレンドの上限: {mx} フレーム"
            if eff != j.blend:
                hint += f"\n(範囲が短いので今は {eff} フレームで計算しています)"
        self.joint_hint.setText(hint)

    def _refresh_root_combo(self) -> None:
        self.root_combo.blockSignals(True)
        self.root_combo.clear()
        self.root_combo.addItem("自動", None)
        if self.st.entries:
            sk = self.st.entries[0].clip.skeleton
            # ルートにできるのは親が LimbNode でないボーンだけ(祖先が動くと位置合わせできない)
            for i in sk.limb_indices():
                p = int(sk.parents[i])
                if p < 0 or sk.kinds[p] != "LimbNode":
                    self.root_combo.addItem(sk.names[i], sk.names[i])
            idx = self.root_combo.findData(self.spec.root_bone) if self.spec.root_bone else 0
            self.root_combo.setCurrentIndex(max(0, idx))
        self.root_combo.blockSignals(False)

    def _current_seg_local_frame(self, k: int) -> int:
        if not (0 <= k < len(self.spec.segs)):
            return 0
        lay = sq.layout(self.spec)
        c = self.seq_timeline.frame + self.seq_timeline.offset
        lf = c - lay.pos[k]
        return max(0, min(sq.seg_len(self.spec.segs[k]) - 1, lf))

    def _refresh_clip_box(self) -> None:
        idxs = self._sel_indices()
        multi = self.sel_kind == "seg" and len(idxs) > 1
        k = idxs[0] if (self.sel_kind == "seg" and len(idxs) == 1) else -1
        if k >= 0:
            self.clip_inspector.load_seg(self.spec.segs[k], local_frame=self._current_seg_local_frame(k))
        elif multi:
            total = sum(sq.seg_len(self.spec.segs[i]) for i in idxs)
            self.clip_inspector.load_seg(None, multi_count=len(idxs), multi_frames=total)
        else:
            self.clip_inspector.load_seg(None)

    def _mark_list_selection(self) -> None:
        sel = set(self._sel_indices()) if self.sel_kind == "seg" else set()
        for i in range(self.seq.list.count()):
            it = self.seq.list.item(i)
            f = QFont(it.font())
            f.setBold(i in sel)
            it.setFont(f)

    # ---------------------------------------------------------------- 選択・ツール
    def _sel_index(self) -> int:
        if self.sel_uid is None:
            return -1
        for k, s in enumerate(self.spec.segs):
            if s.uid == self.sel_uid:
                return k
        return -1

    def _sel_indices(self) -> list[int]:
        if self.sel_kind != "seg":
            return []
        uid_set = set(self.sel_uids)
        if uid_set:
            idxs = [k for k, s in enumerate(self.spec.segs) if s.uid in uid_set]
            if idxs:
                return idxs
        k = self._sel_index()
        return [k] if k >= 0 else []

    def _timeline_selected(self, kind: str, index: int) -> None:
        if kind == "seg" and 0 <= index < len(self.spec.segs):
            uid = self.spec.segs[index].uid
            self.sel_kind, self.sel_uid = "seg", uid
            if uid not in self.sel_uids or len(self.seq_timeline.sel_indices) <= 1:
                self.sel_uids = [uid]
            if hasattr(self, "_dock_clip"):
                self._dock_clip.raise_()
        elif kind == "joint" and 0 <= index < len(self.spec.joints):
            self.sel_kind, self.sel_joint = "joint", index
            self.sel_uids = []
            self.joint_combo.setCurrentIndex(index)
            if hasattr(self, "_dock_joint"):
                self._dock_joint.raise_()
        else:
            self.sel_kind, self.sel_uid, self.sel_joint = "none", None, -1
            self.sel_uids = []
        self._mark_list_selection()
        self._refresh_clip_box()

    def _timeline_selected_set(self, indices) -> None:
        idxs = [i for i in indices if 0 <= i < len(self.spec.segs)]
        self.sel_uids = [self.spec.segs[i].uid for i in idxs]
        if idxs:
            self.sel_kind, self.sel_uid = "seg", self.sel_uids[0]
        elif self.sel_kind == "seg":
            self.sel_kind, self.sel_uid = "none", None
        self._mark_list_selection()
        self._refresh_clip_box()

    def select_block(self, k: int) -> None:
        if 0 <= k < len(self.spec.segs):
            self.sel_uids = [self.spec.segs[k].uid]
        else:
            self.sel_uids = []
        self._timeline_selected("seg", k)
        self.seq_timeline.set_selection("seg", k)

    def select_all(self) -> None:
        if self._in_source_view("すべて選択") or not self.spec.segs:
            return
        idxs = list(range(len(self.spec.segs)))
        self.sel_uids = [s.uid for s in self.spec.segs]
        self.sel_kind, self.sel_uid = "seg", self.sel_uids[0]
        self.seq_timeline.set_selected_indices(idxs)
        self._mark_list_selection()
        self._refresh_clip_box()

    def set_tool(self, tool: str) -> None:
        self.seq_timeline.set_tool(tool)
        self._sync_tool_ui(tool)

    def set_display_mode(self, mode: str) -> None:
        if mode not in DISPLAY_MODES:
            return
        self.view.set_display_mode(mode)
        self.source_monitor.set_display_mode(mode)
        self.display_combo.blockSignals(True)
        idx = self.display_combo.findData(mode)
        if idx >= 0:
            self.display_combo.setCurrentIndex(idx)
        self.display_combo.blockSignals(False)
        self.settings.setValue("view/display_mode", mode)
        if mode in ("mesh", "both"):
            clip, _ = self.display_clip()
            if clip is not None:
                self._ensure_soma_mesh_for(clip)

    def _try_load_cached_soma_mesh(self) -> None:
        from ..core.soma_mesh import SomaMesh
        from ..mb import paths
        p = paths.soma_mesh_path()
        if os.path.isfile(p):
            try:
                mesh = SomaMesh.load(p)
                self.view.set_soma_mesh(mesh)
                self.source_monitor.set_soma_mesh(mesh)
            except Exception:  # noqa: BLE001
                pass

    def _ensure_soma_mesh_for(self, clip: MotionClip) -> None:
        has_valid = self.view._soma_mesh is not None and self.view._soma_mesh.bind_rot is not None
        if has_valid or self._soma_mesh_tried:
            return
        if self.view.display_mode == "bones" or getattr(self, "quiet", False):
            return
        from ..core.soma import SOMA_MODEL_JOINTS
        bnames = set(clip.skeleton.names)
        if not all(j in bnames for j in SOMA_MODEL_JOINTS):
            return
        self._try_load_cached_soma_mesh()
        if self.view._soma_mesh is not None and self.view._soma_mesh.bind_rot is not None:
            return
        self._soma_mesh_tried = True
        root = self.mb_root() if hasattr(self, "mb_root") else None
        if not root:
            from ..mb import paths
            root = paths.mb_root()
        loader = _SomaMeshLoader(root, self)
        loader.loaded.connect(self._on_soma_mesh_loaded)
        self._soma_mesh_loader = loader
        loader.start()

    def _on_soma_mesh_loaded(self, mesh) -> None:
        if mesh is not None:
            self.view.set_soma_mesh(mesh)
            self.source_monitor.set_soma_mesh(mesh)
        self._soma_mesh_loader = None

    def _sync_tool_ui(self, tool: str) -> None:
        btn = self.tool_buttons.get(tool)
        if btn is not None and not btn.isChecked():
            btn.setChecked(True)
        names = {"select": "選択", "razor": "レーザー(クリックで分割)", "slip": "スリップ(範囲スライド)",
                 "roll": "ロール(境界移動)", "slide": "すき間配置(ドラッグですき間/ブレンド)"}
        if tool in names:
            self.statusBar().showMessage(f"ツール: {names[tool]}", 3000)

    def _joint_combo_changed(self, i: int) -> None:
        if 0 <= i < len(self.spec.joints) and self.stack.currentIndex() == 0:
            self.sel_kind, self.sel_joint = "joint", i
            self.sel_uids = []
            self.seq_timeline.set_selection("joint", i)
            self._mark_list_selection()
            self._refresh_clip_box()  # ブロックの選択は外れたので「クリップ」欄を無効にする(監査3 #12)
        self._load_joint_ui()

    def _on_seq_list_selected(self, row: int) -> None:
        if 0 <= row < len(self.spec.segs):
            self.select_block(row)
        else:
            self.sel_uids = []
            self._timeline_selected("none", -1)
            self.seq_timeline.set_selection("none", -1)

    def show_source(self, k: int) -> None:
        """指定ブロックの元素材をソースモニターに開く(下部タイムラインはシーケンス結果のまま維持)。"""
        if not (0 <= k < len(self.spec.segs)):
            return
        seg = self.spec.segs[k]
        clip = self.media.get(seg.path)
        if clip is None:
            return
        self._bin_preview_path = seg.path
        self._ensure_soma_mesh_for(clip)
        self.source_monitor.set_media(
            seg.path, clip, seg.start, seg.end,
            markers=self.bin_markers.get(seg.path, {}),
        )
        self.set_source_monitor_visible(True)
        self._refresh_media_bin()

    def escape(self) -> None:
        if self.seq_timeline.dragging:
            self.seq_timeline.cancel_drag()
        elif self.seq_timeline.tool != "select":
            self.set_tool("select")
        elif self.source_monitor.isVisible():
            self.close_source_monitor()
        else:
            self.seq.list.blockSignals(True)
            self.seq.list.setCurrentRow(-1)
            self.seq.list.blockSignals(False)
            self.sel_uids = []
            self._timeline_selected("none", -1)
            self.seq_timeline.set_selection("none", -1)

    # ---------------------------------------------------------------- 再生位置の引き継ぎ
    def _playhead_anchor(self):
        if not self.spec.segs or self.result is None:
            return None
        lay = self.seq_layout if self.seq_layout is not None else sq.layout(self.spec)
        try:
            h = sq.locate(self.spec, self.timeline.frame + self.result_offset, lay)
        except Exception:  # noqa: BLE001
            return None
        if h.kind != "body":
            return None
        return (self.spec.segs[h.index].uid, h.source_frame, h.index)

    def _anchor_frame(self, anchor) -> int | None:
        uid, src, k0 = anchor
        lay = self.seq_layout
        for k, s in enumerate(self.spec.segs):
            if s.uid == uid:
                if s.start <= src <= s.end:
                    return max(0, lay.pos[k] + (src - s.start) - self.result_offset)
                return None
        if not self.spec.segs:
            return None
        # ブロックが消えた: 消した場所の直後のフレームへ(末尾を消したなら最後のフレーム。設計書 §6.7、監査3 #9)
        if k0 >= len(self.spec.segs):
            return max(0, lay.n_frames - 1 - self.result_offset)
        return max(0, lay.pos[k0] - self.result_offset)

    # ---------------------------------------------------------------- 編集
    def _on_range(self, s: int, e: int) -> None:
        self._pull_st()
        r = self.seq.current()
        if 0 <= r < len(self.spec.segs):
            try:
                new = sq.trim(self.spec, r, s, e)
            except ValueError:
                return
            self.commit(new, "範囲", ("trim", self.spec.segs[r].uid), later=True)
        elif self._bin_preview_path is not None and self._bin_preview_path in self.media:
            n = self.media[self._bin_preview_path].n_frames
            s = max(0, min(int(s), n - 1))
            e = max(s, min(int(e), n - 1))
            self.bin_marks[self._bin_preview_path] = (s, e)
            self._refresh_media_bin()

    def _clip_box_changed(self) -> None:
        self._pull_st()
        k = self._sel_index()
        if self.sel_kind != "seg" or k < 0:
            return
        s, e = self.clip_start.value(), self.clip_end.value()
        if s > e:
            return
        self.commit(sq.trim(self.spec, k, s, e), "範囲", ("trim_num", self.spec.segs[k].uid), later=True)

    def _clip_transform_changed(self, values: dict) -> None:
        self._pull_st()
        k = self._sel_index()
        if self.sel_kind != "seg" or k < 0:
            return
        seg = self.spec.segs[k]
        try:
            if seg.xf_keys:
                lf = self._current_seg_local_frame(k)
                prev = next((kf for kf in seg.xf_keys if kf.frame == lf), None)
                em = prev.easing if prev is not None else str(self.clip_inspector.xf_kf_easing.currentData() or "linear")
                kf = kf_mod.TransformKey(frame=lf, easing=em, **{c: float(values[c]) for c in ("tx", "ty", "tz", "rx", "ry", "rz")})
                new = sq.upsert_xf_key(self.spec, k, kf)
                self.commit(new, "トランスフォームキー", ("transform_kf", seg.uid, lf), later=True)
                return
            new = sq.set_transform(self.spec, k, **values)
        except ValueError:
            return
        self.commit(new, "トランスフォーム", ("transform", seg.uid), later=True)

    def _clip_transform_reset(self) -> None:
        self._pull_st()
        k = self._sel_index()
        if self.sel_kind != "seg" or k < 0:
            return
        new = sq.set_transform(self.spec, k, tx=0.0, ty=0.0, tz=0.0, rx=0.0, ry=0.0, rz=0.0)
        new = sq.set_xf_keys(new, k, ())
        self.commit(new, "トランスフォームをリセット")

    def _on_xf_key_toggled(self, local_f: int, values: dict, easing: str) -> None:
        self._pull_st()
        k = self._sel_index()
        if self.sel_kind != "seg" or k < 0:
            return
        seg = self.spec.segs[k]
        if any(kf.frame == local_f for kf in seg.xf_keys):
            new = sq.remove_xf_key(self.spec, k, local_f)
            self.commit(new, "キーフレーム削除")
        else:
            kf = kf_mod.TransformKey(frame=local_f, easing=easing, **{c: float(values[c]) for c in ("tx", "ty", "tz", "rx", "ry", "rz")})
            new = sq.upsert_xf_key(self.spec, k, kf)
            self.commit(new, "キーフレーム追加")

    def _on_xf_key_easing(self, local_f: int, easing: str) -> None:
        self._pull_st()
        k = self._sel_index()
        if self.sel_kind != "seg" or k < 0:
            return
        seg = self.spec.segs[k]
        cur = next((kf for kf in seg.xf_keys if kf.frame == local_f), None)
        if cur is None or cur.easing == easing:
            return
        new = sq.upsert_xf_key(self.spec, k, dataclasses.replace(cur, easing=easing))
        self.commit(new, "キーフレーム補間変更")

    def _on_xf_keys_cleared(self) -> None:
        self._pull_st()
        k = self._sel_index()
        if self.sel_kind != "seg" or k < 0 or not self.spec.segs[k].xf_keys:
            return
        self.commit(sq.set_xf_keys(self.spec, k, ()), "キーフレーム全削除")

    def _on_clip_local_jump(self, local_f: int) -> None:
        k = self._sel_index()
        if self.sel_kind != "seg" or k < 0:
            return
        lay = sq.layout(self.spec)
        d = lay.pos[k] + int(local_f) - self.seq_timeline.offset
        self.set_frame(d)

    def _on_clip_speed_changed(self, speed: float) -> None:
        self._pull_st()
        k = self._sel_index()
        if self.sel_kind != "seg" or k < 0:
            return
        seg = self.spec.segs[k]
        if not seg.time_keys and abs(float(seg.speed) - float(speed)) < 1e-4:
            return
        self.commit(sq.set_speed(self.spec, k, speed), "再生速度", ("speed", seg.uid), later=True)

    def _on_time_key_toggled(self, out_f: int, src_f: float, easing: str) -> None:
        self._pull_st()
        k = self._sel_index()
        if self.sel_kind != "seg" or k < 0:
            return
        seg = self.spec.segs[k]
        if any(tk.out_frame == out_f for tk in seg.time_keys):
            new = sq.remove_time_key(self.spec, k, out_f)
            self.commit(new, "タイムリマップキー削除")
            return
        raw_len = max(1, seg.end - seg.start + 1)
        out_len = sq.seg_len(seg)
        keys = list(seg.time_keys)
        if not keys:
            # 初回キー追加時は先頭と末尾のアンカーを自動生成
            keys = [
                kf_mod.TimeKey(0, 0.0, easing="linear"),
                kf_mod.TimeKey(max(1, out_len - 1), float(raw_len - 1), easing="linear"),
            ]
        keys = [tk for tk in keys if tk.out_frame != out_f]
        keys.append(kf_mod.TimeKey(out_f, src_f, easing=easing))
        self.commit(sq.set_time_keys(self.spec, k, keys), "タイムリマップキー追加")

    def _on_time_key_updated(self, out_f: int, src_f: float, easing: str) -> None:
        self._pull_st()
        k = self._sel_index()
        if self.sel_kind != "seg" or k < 0:
            return
        seg = self.spec.segs[k]
        if not seg.time_keys:
            return
        new = sq.upsert_time_key(self.spec, k, kf_mod.TimeKey(out_f, src_f, easing=easing))
        self.commit(new, "タイムリマップ調整", ("time_kf", seg.uid, out_f), later=True)

    def _on_time_preset(self, preset: str, local_f: int) -> None:
        self._pull_st()
        k = self._sel_index()
        if self.sel_kind != "seg" or k < 0:
            return
        seg = self.spec.segs[k]
        raw_len = max(1, seg.end - seg.start + 1)
        if preset == "reset":
            new = sq.set_speed(self.spec, k, 1.0)
            self.commit(new, "タイムリマップをリセット")
            return
        if preset == "ramp":
            # 中央区間を滑らかなスローモーション(約 0.35x)にする 4 点ランプ
            s1 = raw_len * 0.3
            s2 = raw_len * 0.7
            o1 = max(1, int(round(s1)))
            o2 = o1 + max(2, int(round((s2 - s1) / 0.35)))
            o3 = o2 + max(1, int(round(raw_len - 1 - s2)))
            keys = [
                kf_mod.TimeKey(0, 0.0, "ease_in_out"),
                kf_mod.TimeKey(o1, s1, "ease_in_out"),
                kf_mod.TimeKey(o2, s2, "ease_in_out"),
                kf_mod.TimeKey(o3, float(raw_len - 1), "linear"),
            ]
            self.commit(sq.set_time_keys(self.spec, k, keys), "スローランプ適用")
            return
        if preset == "freeze":
            # 現在位置のフレームで 15 フレーム静止(フリーズフレーム)
            hold = 15
            curve = kf_mod.eval_time_curve(seg.time_keys, seg.speed, raw_len)
            lf = max(0, min(len(curve) - 1, local_f))
            sf_hold = float(curve[lf])
            o_end = max(lf + hold + 1, len(curve) - 1 + hold)
            keys = [
                kf_mod.TimeKey(0, 0.0, "linear"),
                kf_mod.TimeKey(lf, sf_hold, "linear"),
                kf_mod.TimeKey(lf + hold, sf_hold, "linear"),
                kf_mod.TimeKey(o_end, float(raw_len - 1), "linear"),
            ]
            self.commit(sq.set_time_keys(self.spec, k, keys), "フリーズフレーム (+15f)")

    # ---------------------------------------------------------------- オーディオトラック
    def _sync_audio_timeline(self) -> None:
        clip, _ = self.display_clip()
        fps = clip.fps if clip is not None and clip.fps > 0 else 30.0
        self.seq_timeline.set_audio_data(self.audio_media, fps=fps)

    def _toggle_master_mute(self, muted: bool) -> None:
        self.audio_player.muted = bool(muted)
        self.transport_bar.audio_mute_btn.setText("🔇" if muted else "🔊")
        if muted:
            self.audio_player.stop()

    def import_audio_dialog(self) -> None:
        start_dir = self._last_dir("lastAudioDir")
        path, _ = QFileDialog.getOpenFileName(
            self, "音声ファイルを開く", start_dir,
            "Audio (*.wav *.mp3 *.m4a *.ogg *.flac);;WAV (*.wav);;All (*.*)",
        )
        if not path:
            return
        self.settings.setValue("lastAudioDir", os.path.dirname(path))
        self.add_audio_file(path, offset_frame=max(0, self.seq_timeline.frame + self.seq_timeline.offset))

    def add_audio_file(self, path: str, offset_frame: int = 0) -> bool:
        try:
            data = aud.load_audio(path)
        except aud.AudioError as e:
            if not getattr(self, "quiet", False):
                QMessageBox.warning(self, "音声を読み込めません", str(e))
            return False
        self.audio_media[sq.norm_path(data.path)] = data
        ac = sq.AudioClipSpec(uid=sq.next_audio_uid(self.spec), path=data.path, offset_frame=int(offset_frame))
        self.commit(sq.add_audio_clip(self.spec, ac), "音声追加")
        self._sync_audio_timeline()
        self.statusBar().showMessage(f"音声を追加しました: {os.path.basename(data.path)} ({data.duration_sec:.2f}s)", 5000)
        return True

    def _on_audio_dropped(self, path: str, offset_frame: int) -> None:
        self.add_audio_file(path, offset_frame=offset_frame)

    def _on_audio_moved(self, uid: int, new_offset: int) -> None:
        try:
            self.commit(sq.update_audio_clip(self.spec, uid, offset_frame=int(new_offset)), "音声の移動")
        except ValueError:
            pass

    def _audio_context_menu(self, uid: int, gpos) -> None:
        ac = next((a for a in self.spec.audio_clips if a.uid == uid), None)
        if ac is None:
            return
        m = QMenu(self)
        act_mute = m.addAction(i18n.t("audio.menu_unmute") if ac.muted else i18n.t("audio.menu_mute"))
        act_mute.triggered.connect(lambda: self.commit(sq.update_audio_clip(self.spec, uid, muted=not ac.muted), "音声ミュート"))
        m.addSeparator()
        for pct in (50, 100, 150):
            act_v = m.addAction(i18n.t("audio.menu_vol", p=pct))
            act_v.setCheckable(True)
            act_v.setChecked(abs(ac.volume - pct / 100.0) < 0.05)
            act_v.triggered.connect(lambda _c=False, v=pct / 100.0: self.commit(sq.update_audio_clip(self.spec, uid, volume=v), "音声音量"))
        m.addSeparator()
        act_zero = m.addAction(i18n.t("audio.menu_reset_offset"))
        act_zero.triggered.connect(lambda: self.commit(sq.update_audio_clip(self.spec, uid, offset_frame=0), "音声位置リセット"))
        act_del = m.addAction(i18n.t("audio.menu_remove"))
        act_del.triggered.connect(lambda: self.commit(sq.remove_audio_clip(self.spec, uid), "音声削除"))
        m.exec(gpos)

    def _start_audio_for_frame(self, frame: int, clip: MotionClip, rate: float) -> None:
        if not self.spec.audio_clips or rate <= 0.0:
            self.audio_player.stop()
            return
        pairs = []
        for a in self.spec.audio_clips:
            d = self.audio_media.get(sq.norm_path(a.path))
            if d is not None:
                pairs.append((a, d))
        if not pairs:
            return
        fps = max(1.0, float(clip.fps))
        start_sec = float(frame + self.seq_timeline.offset) / fps
        rem_frames = max(1, clip.n_frames - frame)
        rem_sec = float(rem_frames) / (fps * max(0.05, float(rate)))
        self.audio_player.play_from(start_sec, rem_sec, pairs, fps, rate=rate)

    def _joint_changed(self) -> None:
        self._pull_st()
        k = self.joint_combo.currentIndex()
        if not (0 <= k < len(self.spec.joints)):
            return
        b = self.align_group.checkedButton()
        align = b.property("mode") if b is not None else self.spec.joints[k].align
        if self.spec.joints[k].gap > 0:
            # すき間のつなぎ目ではブレンドの欄は隠れていて値が古い。位置合わせだけを変える(監査4 A06)
            new = sq.set_joint(self.spec, k, align=align)
        else:
            new = sq.set_joint(self.spec, k, blend=self.blend_spin.value(), align=align)
        merge = ("blend", k) if new.joints[k].blend != self.spec.joints[k].blend else None
        self.commit(new, "つなぎ目の変更", merge, later=True)

    def _easing_changed(self) -> None:
        self._pull_st()
        self.commit(sq.replace_settings(self.spec, easing=self.easing_combo.currentData() or "smoothstep"),
                    "補間の変更", later=True)

    def _root_changed(self) -> None:
        self._pull_st()
        self.commit(sq.replace_settings(self.spec, root_bone=self.root_combo.currentData()), "ルートの変更",
                    later=True)

    def set_joint(self, k: int, blend: int | None = None, align: str | None = None) -> None:
        """プログラムからつなぎ目を設定する(テスト用)。"""
        self._pull_st()
        ch = {}
        if blend is not None:
            ch["blend"] = blend
        if align is not None:
            assert align in ALIGN_MODES
            ch["align"] = align
        new = sq.set_joint(self.spec, k, **ch)
        if new == self.spec:
            self._recompute()
        else:
            self.commit(new, "つなぎ目の変更")

    def _flush_recompute(self) -> None:
        """再計算待ちなら先に済ませる(再生位置の d → c の変換に古いオフセットを使わない。監査3 #7)。"""
        if self.recalc_timer.isActive():
            self.recalc_timer.stop()
            self._recompute()

    def _in_source_view(self, what: str) -> bool:
        """タイムラインは常にシーケンス結果を表示するため常に編集可能。"""
        return False

    def split_at_playhead(self) -> None:
        self._pull_st()
        if self._in_source_view("分割") or not self.spec.segs:
            return
        self._flush_recompute()
        self.split_at_frame(self.timeline.frame + self.result_offset)

    def split_at_frame(self, frame: int) -> None:
        self._pull_st()
        if self._in_source_view("分割") or not self.spec.segs:
            return
        self._flush_recompute()
        try:
            new = sq.split(self.spec, int(frame), sq.next_uid(self.spec))
        except ValueError as e:
            self.statusBar().showMessage(str(e), 5000)
            return
        self.commit(new, "分割")

    def delete_selected(self) -> None:
        if self._in_source_view("削除"):
            return
        idxs = self._sel_indices()
        if not idxs:
            return
        if len(idxs) == 1:
            self._remove(idxs[0])
            return
        self._pull_st()
        self.commit(sq.remove_many(self.spec, idxs), f"{len(idxs)} 件を削除")

    def delete_leave_gap(self) -> None:
        self._pull_st()
        if self._in_source_view("削除"):
            return
        idxs = self._sel_indices()
        if len(idxs) != 1:
            if len(idxs) > 1:
                self.statusBar().showMessage("すき間を残す削除は 1 つのブロックを選んで行います", 5000)
            return
        k = idxs[0]
        if 0 < k < len(self.spec.segs) - 1:
            ok, why = self.gap_ok(k - 1)
            if not ok:
                self.statusBar().showMessage(why or "このつなぎ目にはすき間を残せません", 6000)
                return
        try:
            new = sq.remove_leave_gap(self.spec, k)
        except ValueError as e:
            self.statusBar().showMessage(str(e), 5000)
            return
        self.commit(new, "削除(すき間を残す)")

    def _sel_or_playhead_block(self) -> int:
        idxs = self._sel_indices()
        if idxs:
            return idxs[-1]
        self._flush_recompute()
        h = sq.locate(self.spec, self.timeline.frame + self.result_offset)
        return h.index if h.kind == "body" else -1

    def copy_selected(self) -> bool:
        if self._in_source_view("コピー"):
            return False
        idxs = self._sel_indices()
        if not idxs:
            return False
        self._clipboard = [(self.spec.segs[k].path, self.spec.segs[k].start,
                            self.spec.segs[k].end, self.spec.segs[k].src_frames) for k in idxs]
        msg = "コピーしました" if len(idxs) == 1 else f"{len(idxs)} 個のブロックをコピーしました"
        self.statusBar().showMessage(msg, 3000)
        return True

    def cut_selected(self) -> None:
        if self.copy_selected():
            self.delete_selected()

    def paste(self) -> None:
        self._pull_st()
        if not self._clipboard or self._in_source_view("貼り付け"):
            return
        k = self._sel_or_playhead_block()
        idx = k + 1 if k >= 0 else len(self.spec.segs)
        new = self.spec
        for path, s, e, n in self._clipboard:
            if new.segs:
                try:
                    self._check_compat(self.media[new.segs[0].path], self.media[path])
                except MotionEditError as ex:
                    QMessageBox.warning(self, "貼り付けできません", str(ex))
                    return
            new = sq.insert(new, idx, sq.Seg(sq.next_uid(new), path, s, e, n))
            idx += 1
        self.commit(new, "貼り付け")

    def duplicate_selected(self) -> None:
        self._pull_st()
        if self._in_source_view("複製"):
            return
        idxs = self._sel_indices()
        if not idxs:
            return
        new = self.spec
        insert_at = idxs[-1] + 1
        for k in idxs:
            s = self.spec.segs[k]
            new = sq.insert(new, insert_at, dataclasses.replace(s, uid=sq.next_uid(new)))
            insert_at += 1
        self.commit(new, "複製")

    def trim_to_playhead(self, side: str) -> None:
        self._pull_st()
        if self._in_source_view("詰める操作") or not self.spec.segs:
            return
        self._flush_recompute()
        k = self._sel_index() if self.sel_kind == "seg" else -1
        c = self.timeline.frame + self.result_offset
        try:
            new = sq.trim_to(self.spec, c, side, index=k if k >= 0 else None)
        except ValueError as e:
            self.statusBar().showMessage(str(e), 5000)
            return
        k = sq.locate(self.spec, c).index
        self.commit(new, "先頭を詰める" if side == "start" else "末尾を詰める")
        # 再生位置は詰めたブロックの先頭 / 末尾(= もとの再生位置のフレーム)
        lay = self.seq_layout
        f = lay.pos[k] if side == "start" else lay.pos[k] + lay.length[k] - 1
        self.set_frame(max(0, f - self.result_offset))

    def move_selected(self, d: int) -> None:
        if self._in_source_view("並べ替え"):
            return
        idxs = self._sel_indices()
        if not idxs:
            return
        if len(idxs) == 1:
            k = idxs[0]
            self._move_to(k, max(0, min(len(self.spec.segs) - 1, k + d)))
            return
        # 複数選択: 選んだ先頭より前の要素数を基準に ±d だけずらした挿入先へ
        rest_len = len(self.spec.segs) - len(idxs)
        before = idxs[0]
        dst = max(0, min(rest_len, before + d))
        self._move_many_to(tuple(idxs), dst)

    def _move_many_to(self, indices, dst: int) -> None:
        self._pull_st()
        try:
            new = sq.move_many(self.spec, indices, dst)
        except ValueError:
            self._refresh_timeline()
            return
        if new != self.spec:
            self.commit(new, "並べ替え")

    def _roll_committed(self, joint_index: int, delta: int) -> None:
        self._pull_st()
        try:
            new = sq.roll(self.spec, joint_index, delta)
        except ValueError as ex:
            self.statusBar().showMessage(str(ex), 5000)
            return
        if new != self.spec:
            self.commit(new, "ロール編集")

    def toggle_snap(self) -> None:
        self.seq_timeline.snap_enabled = not self.seq_timeline.snap_enabled
        self.act["snap"].setChecked(self.seq_timeline.snap_enabled)
        self.transport_bar.set_snap(self.seq_timeline.snap_enabled)
        self.statusBar().showMessage("スナップ: " + ("オン" if self.seq_timeline.snap_enabled else "オフ"), 3000)

    def toggle_marker(self) -> None:
        fw = QApplication.focusWidget()
        in_source_focus = (
            self.source_monitor.isVisible()
            and self.source_monitor.path is not None
            and (
                (fw is not None and (fw is self.source_monitor or self.source_monitor.isAncestorOf(fw)))
                or not self.spec.segs
            )
        )
        if in_source_focus:
            added = self.source_monitor.toggle_marker()
            f = self.source_monitor.frame
            self.statusBar().showMessage(
                f"ソースマーカーを追加 (フレーム {f})" if added else f"ソースマーカーを削除 (フレーム {f})", 3000
            )
            return
        if self._in_source_view("マーカー"):
            return
        if not hasattr(self.seq_timeline, "toggle_marker"):
            return
        added = self.seq_timeline.toggle_marker()
        f = self.seq_timeline.frame
        self.statusBar().showMessage(
            f"マーカーを追加 (フレーム {f})" if added else f"マーカーを削除 (フレーム {f})", 3000
        )

    def goto_edit_point(self, d: int) -> None:
        self._flush_recompute()
        lay = self.seq_layout
        if not lay or not lay.n_frames:
            return
        pts = sorted({p - self.result_offset for p in lay.pos} |
                     {g.x0 - self.result_offset for g in lay.junctions} | {lay.n_frames - 1 - self.result_offset})
        n = self.result.n_frames if self.result is not None else lay.n_frames
        pts = [p for p in pts if 0 <= p <= n - 1]
        cur = self.timeline.frame
        cand = [p for p in pts if (p > cur if d > 0 else p < cur)]
        if cand:
            self.set_frame(cand[0] if d > 0 else cand[-1])

    def _bone_clicked(self, b: int) -> None:
        self.view.set_selected(b)
        self.bones.select_bone(b)

    # ---------------------------------------------------------------- タイムラインのドラッグ(§6.4)
    def _trim_preview(self, k: int, s: int, e: int, side: str = "end") -> None:
        self.stop()
        if not (0 <= k < len(self.spec.segs)):
            return
        src = self.spec.segs[k]
        clip = self.media[src.path]
        if self.view._clip is not clip:
            self.view.set_clip(clip, keep_camera=True)
        self.view.set_frame(e if side == "end" else s)
        self.mode_label.setText(f"範囲: {s}–{e}({e - s + 1} フレーム)")

    def _trim_committed(self, k: int, s: int, e: int) -> None:
        self._pull_st()
        if not (0 <= k < len(self.spec.segs)):
            return
        old = self.spec.segs[k]
        try:
            new = sq.trim(self.spec, k, s, e)
        except ValueError as ex:
            self.statusBar().showMessage(str(ex), 5000)
            return
        self.sel_kind, self.sel_uid = "seg", old.uid
        self.commit(new, "範囲")
        lay = self.seq_layout
        f = lay.pos[k] + (e - s if e != old.end else 0) - self.result_offset
        self.set_frame(max(0, f))

    def _lap_preview_changed(self, k: int, lap: int) -> None:
        self.stop()
        self._lap_preview = (k, lap)
        if self._last_recompute_ms <= 150:
            self.lap_timer.start()

    def _lap_preview_compute(self) -> None:
        if self._lap_preview is None or not self.seq_timeline.dragging:
            return
        k, lap = self._lap_preview
        try:
            spec = sq.set_lap(self.spec, k, lap)
            res = sq.assemble(spec, self.media, gens=self.gens, soma_ref=self.soma_ref, cache=self._cache)
        except (MotionEditError, ValueError):
            return
        self.view.set_clip(res.clip)
        self.view.set_frame(min(self.timeline.frame, res.clip.n_frames - 1))

    def _lap_committed(self, k: int, lap: int) -> None:
        self._pull_st()
        self.lap_timer.stop()
        self._lap_preview = None
        self.sel_kind, self.sel_joint = "joint", k
        try:
            new = sq.set_lap(self.spec, k, lap)
        except ValueError as ex:
            self.statusBar().showMessage(str(ex), 5000)
            return
        if new == self.spec:
            self._refresh_display()
        self.commit(new, "すき間" if lap < 0 or self.spec.joints[k].gap > 0 else "ブレンド")

    def _drag_cancelled(self) -> None:
        self.lap_timer.stop()
        self._lap_preview = None
        self._refresh_display()

    def _context_menu(self, kind: str, index: int, pos) -> None:
        if getattr(self, "quiet", False):
            return
        m = QMenu(self)
        if kind == "seg":
            idxs = self._sel_indices()
            if len(idxs) > 1:
                m.addAction(f"{len(idxs)} 件を削除", self.delete_selected)
                m.addAction(f"{len(idxs)} 件を複製", self.duplicate_selected)
                m.addAction(f"{len(idxs)} 件をコピー", self.copy_selected)
            else:
                m.addAction("再生位置で分割", self.split_at_playhead)
                m.addAction("削除(後ろを詰める)", self.delete_selected)
                if 0 < index < len(self.spec.segs) - 1 and self.gap_ok(index - 1)[0]:
                    m.addAction("削除(すき間を残す)", self.delete_leave_gap)
                m.addAction("複製", self.duplicate_selected)
                m.addAction("コピー", self.copy_selected)
                m.addAction("素材を表示", lambda: self.show_source(index))
        elif kind == "joint" and self.spec.joints[index].gap > 0:
            m.addAction("このすき間を生成", lambda: self.generate_gap(index))
            m.addAction("すべてのすき間を生成", self.generate_all)
            m.addAction("ブレンドに戻す", lambda: self.commit(sq.set_joint(self.spec, index, gap=0), "ブレンドに戻す"))
        elif kind == "joint":
            mx = self.max_blend(index)
            ok, _why = self.gap_ok(index)
            if ok:
                m.addAction("すき間を生成で埋める(28 f、約 1 秒)…", lambda: self._lap_committed(index, -28))
                m.addSeparator()
            m.addAction("ブレンドなし(0)", lambda: self._lap_committed(index, 0))
            if sq.DEFAULT_BLEND <= mx:
                m.addAction(f"既定({sq.DEFAULT_BLEND})", lambda: self._lap_committed(index, sq.DEFAULT_BLEND))
            m.addAction(f"最大({mx})", lambda: self._lap_committed(index, mx))
        else:
            if self._clipboard:
                m.addAction("貼り付け", self.paste)
            m.addAction("クリップを追加…", self.open_dialog)
        m.exec(pos)

    def _sync_scrollbar(self) -> None:
        t = self.seq_timeline
        lo, hi = t.scroll_range()
        self.seq_scroll.blockSignals(True)
        self.seq_scroll.setRange(int(lo * 10), int(max(lo, hi) * 10))
        self.seq_scroll.setPageStep(int(max(1, (t.width() - 24) / t.ppf) * 10))
        self.seq_scroll.setValue(int(t.scroll * 10))
        self.seq_scroll.blockSignals(False)
        if self.zoom_bar is not None:
            self.zoom_bar.sync_from_timeline(t)

    def _scrollbar_moved(self, v: int) -> None:
        t = self.seq_timeline
        t.scroll = v / 10.0
        t.update()

    # ---------------------------------------------------------------- 再生
    def set_frame(self, f: int, from_tick: bool = False) -> None:
        clip, source = self.display_clip()
        n = clip.n_frames if clip is not None else 1
        f = max(0, min(int(f), n - 1))
        self.view.set_frame(f)
        self.timeline.set_frame(f)
        if not source:
            self.seq_timeline.set_frame(f, follow=from_tick)
            if self.zoom_bar is not None:
                self.zoom_bar.sync_from_timeline(self.seq_timeline)
            k_sel = self._sel_index()
            if self.sel_kind == "seg" and k_sel >= 0:
                self.clip_inspector.set_local_frame(self._current_seg_local_frame(k_sel))
        if self.frame_spin.value() != f:
            self.frame_spin.blockSignals(True)
            self.frame_spin.setValue(f)
            self.frame_spin.blockSignals(False)
        self.transport_bar.set_timecode(f, clip.fps if clip is not None else None)
        if not from_tick and self.timer.isActive():
            # 再生中にスクラブや Home/End をしたら、そこから再生を続ける
            self._play_origin = f
            self._clock.restart()
            if not source and clip is not None:
                self._start_audio_for_frame(f, clip, self._play_rate)

    def step(self, d: int) -> None:
        self.stop()
        self.set_frame(self.timeline.frame + d)

    def toggle_play(self) -> None:
        if self.timer.isActive():
            self.stop()
            return
        self._start_play(1.0)

    def _start_play(self, rate: float) -> None:
        clip, source = self.display_clip()
        if clip is None:
            return
        self._play_rate = float(rate)
        if rate > 0 and self.timeline.frame >= clip.n_frames - 1:
            self.set_frame(0)
        elif rate < 0 and self.timeline.frame <= 0:
            self.set_frame(clip.n_frames - 1)
        self._play_origin = self.timeline.frame
        self._clock.start()
        self.timer.start(max(1, int(1000 / (clip.fps * max(1.0, abs(rate))) / 2)))
        self.play_btn.setText("❚❚")
        if not source:
            self._start_audio_for_frame(self._play_origin, clip, self._play_rate)

    def shuttle(self, direction: int) -> None:
        """J(-1) / L(+1) のシャトル再生(同方向を重ね押しすると 2x → 4x)。"""
        if not self.timer.isActive():
            rate = float(direction)
        elif (self._play_rate > 0) == (direction > 0):
            rate = max(-4.0, min(4.0, self._play_rate * 2.0))
        else:
            rate = float(direction)
        self._start_play(rate)
        self.statusBar().showMessage(f"再生速度: {rate:g}x", 2000)

    def stop(self) -> None:
        self.timer.stop()
        self.audio_player.stop()
        self._play_rate = 1.0
        self.play_btn.setText("▶")

    def _tick(self) -> None:
        clip, source = self.display_clip()
        if clip is None:
            self.stop()
            return
        df = int(self._clock.elapsed() / 1000.0 * clip.fps * self._play_rate)
        f = self._play_origin + df
        n = clip.n_frames
        wrapped = False
        if clip.loop and self.loop_chk.isChecked():
            L = clip.loop["period"]  # 閉じのフレーム(= 先頭)を二度表示しない
            if f >= L or f < 0:
                f %= L
                wrapped = True
        elif f >= n:
            if self.loop_chk.isChecked():
                f %= n
                wrapped = True
            else:
                f = n - 1
                self.stop()
        elif f < 0:
            if self.loop_chk.isChecked():
                f %= n
                wrapped = True
            else:
                f = 0
                self.stop()
        if wrapped and self.timer.isActive() and not source:
            self._play_origin = f
            self._clock.restart()
            self._start_audio_for_frame(f, clip, self._play_rate)
        if f != self.timeline.frame:
            self.set_frame(f, from_tick=True)

    # ---------------------------------------------------------------- 書き出し
    def export_dialog(self) -> None:
        if self.recalc_timer.isActive():
            self._recompute()
        if self.result is None:
            QMessageBox.information(self, "書き出し", self.result_error or "書き出すクリップがありません")
            return
        n_ph = self.placeholder_gaps()
        if n_ph:
            ans = QMessageBox.question(self, "書き出し", f"未生成のつなぎ目が {n_ph} 個あります。仮の補間のまま書き出しますか?",
                                       QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if ans != QMessageBox.Yes:
                return
        first = self.st.entries[0].path
        base = os.path.splitext(os.path.basename(first))[0]
        suffix = "_cut" if len(self.st.entries) == 1 else "_concat"
        start_dir = self._last_dir("lastExportDir")
        inputs_dirs = {os.path.normcase(os.path.dirname(e.path)) for e in self.st.entries}
        if os.path.normcase(start_dir) in inputs_dirs and not self.settings.value("lastExportDir"):
            start_dir = QStandardPaths.writableLocation(QStandardPaths.DocumentsLocation)
        is_bvh_src = self.result.source_path.lower().endswith(".bvh")
        default_ext = ".bvh" if is_bvh_src else ".fbx"
        filt = "BVH (*.bvh);;FBX (*.fbx)" if is_bvh_src else "FBX (*.fbx);;BVH (*.bvh)"
        dst, _ = QFileDialog.getSaveFileName(self, "書き出し", os.path.join(start_dir, base + suffix + default_ext), filt)
        if not dst:
            return
        if os.path.splitext(dst)[1].lower() not in (".fbx", ".bvh"):
            dst += default_ext
        self.export_to(dst, overwrite=True, allow_placeholder=True)  # 確認はダイアログが済ませている

    def export_to(self, dst: str, overwrite: bool = False, allow_placeholder: bool = False) -> ExportWorker | None:
        if self.recalc_timer.isActive() or self._st_key(self.st) != getattr(self, "_st_snapshot", None):
            self._recompute()  # 設定変更の直後でも最新の結果を書き出す
        if self.result is None:
            return None
        if self.placeholder_gaps() and not allow_placeholder:
            self.statusBar().showMessage("未生成のすき間があるので書き出しませんでした", 8000)
            return None
        if self._worker is not None and self._worker.isRunning():
            QMessageBox.information(self, "書き出し", "書き出し中です")
            return None
        self.export_btn.setEnabled(False)
        w = ExportWorker(self.result, dst, overwrite, self, rename_takes=self.st.rename_takes)
        w.succeeded.connect(self._export_ok)
        w.failed.connect(self._export_failed)
        w.finished.connect(lambda: self.export_btn.setEnabled(self.result is not None))
        self._worker = w
        w.start()
        return w

    def _export_ok(self, dst: str, frames: int, warnings: list) -> None:
        self.settings.setValue("lastExportDir", os.path.dirname(dst))
        msg = f"書き出しました({frames} フレーム)\n{dst}"
        if warnings:
            msg += "\n\n警告:\n" + "\n".join(f"・{w}" for w in warnings)
        self.statusBar().showMessage(f"書き出しました: {dst}", 10000)
        if not getattr(self, "quiet", False):
            QMessageBox.information(self, "書き出し", msg)

    def _export_failed(self, msg: str, detail: str) -> None:
        if getattr(self, "quiet", False):
            print(msg, detail)
            return
        box = QMessageBox(QMessageBox.Warning, "書き出しに失敗しました", msg, parent=self)
        if detail:
            box.setDetailedText(detail)
        box.exec()

    # ---------------------------------------------------------------- その他
    def _unexpected(self, e: Exception) -> None:
        box = QMessageBox(QMessageBox.Critical, "エラー", f"想定外のエラー: {e}", parent=self)
        box.setDetailedText(traceback.format_exc())
        box.exec()

    # ---------------------------------------------------------------- プロジェクト(§8)
    def _proj_warn(self, title: str, msg: str) -> None:
        self.project_error = msg
        self.statusBar().showMessage(msg, 10000)
        if not getattr(self, "quiet", False):
            QMessageBox.warning(self, title, msg)

    def _update_title(self) -> None:
        name = os.path.basename(self.project_path) if self.project_path else "無題"
        try:
            dirty = "*" if self.is_dirty() else ""
        except RuntimeError:        # 閉じる途中(QUndoStack が先に消えた)
            return
        self.setWindowTitle(f"{name}{dirty} - MotionEdit {__version__}")

    def is_dirty(self) -> bool:
        """未保存の変更があるか: 編集の履歴、保存した後に届いた生成結果(監査4 A02)、テイク名の設定。"""
        if not getattr(self, "spec", None) or not self.spec.segs or not hasattr(self, "gens"):
            return False        # 作りかけ(__init__ の途中)
        if not self.undo_stack.isClean():
            return True
        if self._saved_rename_takes is not None and self.take_chk.isChecked() != self._saved_rename_takes:
            return True
        used = {g.result.request.key for g in self.gap_infos if g.status == "generated" and g.result is not None}
        return bool(used - self._saved_gen_keys)

    def maybe_save(self) -> bool:
        """未保存の変更があれば保存するか聞く。続けてよければ True。"""
        if not self.is_dirty() or getattr(self, "quiet", False):
            return True
        ans = QMessageBox.question(self, "MotionEdit", "変更を保存しますか?",
                                   QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Save)
        if ans == QMessageBox.Cancel:
            return False
        if ans == QMessageBox.Save:
            return self.save_project_dialog()
        return True

    def save_project_dialog(self, save_as: bool = False) -> bool:
        if not self.spec.segs:
            self.statusBar().showMessage("保存するクリップがありません", 5000)
            return False
        path = self.project_path
        if save_as or not path:
            d = self._last_dir("lastProjectDir")
            if not self.settings.value("lastProjectDir"):
                d = QStandardPaths.writableLocation(QStandardPaths.DocumentsLocation)
            base = os.path.splitext(os.path.basename(self.spec.segs[0].path))[0]
            path, _ = QFileDialog.getSaveFileName(self, "プロジェクトを保存", os.path.join(d, base + ".meproj"),
                                                  "プロジェクト (*.meproj)")
            if not path:
                return False
            if not path.lower().endswith(".meproj"):
                path += ".meproj"
            media_dirs = {os.path.normcase(os.path.dirname(s.path)) for s in self.spec.segs}
            if os.path.normcase(os.path.dirname(os.path.abspath(path))) in media_dirs:
                ans = QMessageBox.question(self, "プロジェクトを保存",
                                           "素材と同じフォルダに保存しようとしています。よろしいですか?",
                                           QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
                if ans != QMessageBox.Yes:
                    return False
        return self.save_project_to(path)

    def save_project_to(self, path: str) -> bool:
        from ..core.project import ProjectError, save_project
        if self.recalc_timer.isActive():
            self._recompute()
        frames = {p: (c.n_frames, float(c.fps)) for p, c in self.media.items()}
        used = {g.joint: g.result for g in self.gap_infos if g.status == "generated" and g.result is not None}
        view = {"ppf": self.seq_timeline.ppf, "scroll": self.seq_timeline.scroll, "frame": self.timeline.frame}
        try:
            save_project(path, self.spec, gens=self.gens, rename_takes=self.st.rename_takes, view=view,
                         frames=frames, gen_used=used)
        except (ProjectError, OSError, ValueError) as e:
            self._proj_warn("保存できませんでした", str(e))
            return False
        self.project_path = os.path.abspath(path)
        self.settings.setValue("lastProjectDir", os.path.dirname(self.project_path))
        self._saved_gen_keys = {r.request.key for r in self.gens.results()}
        self._saved_rename_takes = bool(self.st.rename_takes)
        self.undo_stack.setClean()
        self._update_title()
        self.statusBar().showMessage(f"保存しました: {path}", 8000)
        return True

    def open_project(self, path: str) -> bool:
        from ..core.project import ProjectError, build_spec, load_project, resolve_media
        try:
            data = load_project(path)
        except ProjectError as e:
            self._proj_warn("プロジェクトを開けません", str(e))
            return False
        found, missing = resolve_media(data, path)
        for mid in missing:
            rec = next(m for m in data.media if m["id"] == mid)
            if getattr(self, "quiet", False):
                continue    # テスト: 見つからない素材のブロックは外す
            box = QMessageBox(QMessageBox.Warning, "素材が見つかりません", f"{rec['path']}", parent=self)
            pick = box.addButton("場所を選ぶ…", QMessageBox.AcceptRole)
            drop = box.addButton("このクリップを外す", QMessageBox.DestructiveRole)
            box.addButton("開くのをやめる", QMessageBox.RejectRole)
            box.exec()
            if box.clickedButton() is pick:
                p, _ = QFileDialog.getOpenFileName(self, os.path.basename(rec["path"]), os.path.dirname(path),
                                                   "モーション (*.fbx *.bvh);;FBX (*.fbx);;BVH (*.bvh)")
                if p:
                    found[mid] = p
                    continue
                return False
            if box.clickedButton() is not drop:
                return False
        clips = {}
        try:
            for mid, p in found.items():
                clips[mid] = load_clip(p)
            spec, warns = build_spec(data, found, {mid: c.n_frames for mid, c in clips.items()})
        except (MotionEditError, ValueError) as e:
            self._proj_warn("プロジェクトを開けません", str(e))
            return False
        # 骨格の互換(先頭が基準)
        media = {os.path.abspath(found[mid]): c for mid, c in clips.items()}
        if spec.segs:
            head = media[spec.segs[0].path]
            try:
                for s in spec.segs[1:]:
                    check_compatible(head, media[s.path], spec.root_bone)
                    matched, _notes = match_clip_to(media[s.path], head)
                    media[s.path] = matched
            except MotionEditError as e:
                self._proj_warn("プロジェクトを開けません", str(e))
                return False
        self.stop()
        self.sel_kind, self.sel_uid, self.sel_joint = "none", None, -1
        self.undo_stack.clear()
        self.result = None
        self.media.clear()
        self.bin_paths.clear()
        self.bin_marks.clear()
        self.bin_markers.clear()
        self._bin_preview_path = None
        self.source_monitor.clear()
        self.set_source_monitor_visible(False)
        self._sync_clip_markers()
        self._cache.clear()
        self._compat_ok.clear()
        self.media.update(media)
        self.audio_media.clear()
        for a in spec.audio_clips:
            if os.path.isfile(a.path):
                try:
                    ad = aud.load_audio(a.path)
                    self.audio_media[sq.norm_path(ad.path)] = ad
                except aud.AudioError as e:
                    warns.append(str(e))
            else:
                warns.append(f"音声ファイルが見つかりません: {a.path}")
        for p, c in media.items():
            self._register_bin_media(p, c, refresh=False)
        self._refresh_media_bin()
        self._reset_gen_state()
        for res in data.gens.results():
            self.gens.put(res)
        self._saved_gen_keys = {r.request.key for r in data.gens.results()}
        self._saved_rename_takes = bool(data.rename_takes)
        self.st.rename_takes = data.rename_takes
        self.take_chk.blockSignals(True)
        self.take_chk.setChecked(data.rename_takes)
        self.take_chk.blockSignals(False)
        self._apply_spec(spec, select=-1)
        self.undo_stack.clear()
        self.project_path = os.path.abspath(path)
        self.settings.setValue("lastProjectDir", os.path.dirname(self.project_path))
        v = data.view or {}
        if "ppf" in v:
            self.seq_timeline.set_view(float(v.get("ppf", 4.0)), float(v.get("scroll", 0.0)))
        else:
            self.seq_timeline.fit()
        if "frame" in v:
            self.set_frame(int(v["frame"]))
        self._update_title()
        msgs = data.warnings + warns + [f"見つからない素材のクリップを外しました: {len(missing)} 個"] * bool(missing)
        if msgs:
            self.statusBar().showMessage(" / ".join(msgs), 10000)
            if not getattr(self, "quiet", False):
                QMessageBox.information(self, "プロジェクトを開きました", "\n".join(msgs))
        self.project_warnings = msgs
        return True

    def prune_generated(self) -> None:
        """今の編集状態のどのすき間にも使っていない生成結果を、プロジェクトの .gen フォルダとメモリから消す。"""
        from ..core.project import gen_dir
        if not self.project_path or not os.path.isdir(gen_dir(self.project_path)):
            self.statusBar().showMessage("プロジェクトの生成結果のフォルダがありません", 5000)
            return
        if self.recalc_timer.isActive():
            self._recompute()
        # 判定できない状態(基準骨格がない・組み立てに失敗した・すき間の情報が足りない)では消さない(監査4 A03)
        n_gap = sum(1 for g in self.seq_layout.junctions if g.kind == "gap") if self.seq_layout else 0
        if (self.result is None or len(self.gap_infos) != n_gap
                or any(g.status == "unsupported" for g in self.gap_infos)):
            self.statusBar().showMessage("今は使っているかどうかを判定できないので、削除しません", 8000)
            return
        # 使っている = 今の生成済みのすき間が当てた結果(許容つきで当たった場合も、保存されている結果の key で数える)
        used = {g.result.request.key[:16] + ".npz" for g in self.gap_infos
                if g.status == "generated" and g.result is not None}
        d = gen_dir(self.project_path)
        files = [f for f in os.listdir(d) if f.endswith(".npz") and f not in used]
        if not files:
            self.statusBar().showMessage("使っていない生成結果はありません", 5000)
            return
        ans = QMessageBox.Yes if getattr(self, "quiet", False) else QMessageBox.question(
            self, "生成結果の削除",
            f"使っていない生成結果 {len(files)} 個をフォルダから削除します。\n"
            "元に戻したときに使う結果も消えます(元に戻せません)。",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if ans != QMessageBox.Yes:
            return
        gone = set()
        for f in files:
            try:
                os.remove(os.path.join(d, f))
                gone.add(f[:-4])
            except OSError:
                pass
        for r in self.gens.results():           # 次の保存で書き戻さないよう、メモリからも消す
            if r.request.key[:16] in gone:
                self.gens.remove(r.request.key)
                self._saved_gen_keys.discard(r.request.key)
        self.statusBar().showMessage(f"{len(gone)} 個削除しました", 5000)

    def _help(self) -> None:
        QMessageBox.information(self, "使い方", (
            "1. ファイル → 開く で FBX を読み込みます(ドラッグ&ドロップも可)。\n"
            "2. 下のタイムラインにクリップがブロックとして並びます。\n"
            "   ・ブロックの左右の端をドラッグ: 範囲を変える(後ろは詰まる)\n"
            "   ・ブロックをドラッグ: 並べ替え\n"
            "   ・つなぎ目のつまみを左へドラッグ: ブレンド(重なり)を増やす\n"
            "   ・目盛りをクリック/ドラッグ: 再生位置\n"
            "   ・ダブルクリック: 素材表示(黄色いハンドルで範囲を指定。Esc で戻る)\n"
            "3. 右の「つなぎ目の設定」「クリップ」で数値でも指定できます。\n"
            "4. 書き出し(Ctrl+E)で FBX に保存します(入力ファイルは上書きしません)。\n"
            "5. プロジェクトを保存(Ctrl+S)で編集の状態を .meproj に保存し、開く(Ctrl+O)で続きから編集できます。\n\n"
            "すき間の生成(SOMA 骨格どうし): つまみを右へドラッグすると 16〜56 フレームのすき間になります。\n"
            "生成 → 生成エンジンを起動 を一度押すと、以後は編集のたびに MotionBricks で自動生成します。\n"
            "灰色の斜線 = 未生成(仮の補間)、青緑 = 生成済み。\n\n"
            "キー: スペース 再生/停止、← → 1 フレーム(Shift で 10)、Home/End 先頭/末尾、↑↓ 編集点、\n"
            "Ctrl+K 分割、Delete 削除、Ctrl+C/X/V/D コピー/切り取り/貼り付け/複製、Q/W 先頭/末尾を詰める、\n"
            "Alt+←→ 並べ替え、Ctrl+Z/Y 元に戻す/やり直し、S スナップ、+/− ズーム、\\ 全体、F 3D の全体表示"))

    def dragEnterEvent(self, ev) -> None:
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()

    def dropEvent(self, ev) -> None:
        urls = [u.toLocalFile() for u in ev.mimeData().urls()]
        proj = [p for p in urls if p.lower().endswith(".meproj")]
        if proj:
            if self.maybe_save():
                self.open_project(proj[0])
            return
        paths = [p for p in urls if is_motion_path(p)]
        if paths:
            self.handle_dropped_fbx(paths, target="timeline")
        apaths = [p for p in urls if aud.is_audio_path(p)]
        for ap in apaths:
            self.add_audio_file(ap, offset_frame=max(0, self.seq_timeline.frame + self.seq_timeline.offset))

    def closeEvent(self, ev) -> None:
        if not self.maybe_save():
            ev.ignore()
            return
        self.audio_player.stop()
        if self._worker is not None and self._worker.isRunning():
            self._worker.wait(10000)
        if self._soma_mesh_loader is not None and self._soma_mesh_loader.isRunning():
            self._soma_mesh_loader.wait(5000)
        if self._retarget_worker is not None and self._retarget_worker.isRunning():
            self._retarget_worker.requestInterruption()
            self._retarget_worker.wait(10000)
        bd = getattr(self, "_batch_dialog", None)
        if bd is not None:
            try:
                bd.force_cancel_and_disconnect()
                bd.close()
            except RuntimeError:
                pass
            self._batch_dialog = None
        self.stop_engine()
        self.settings.setValue("geometry", self.saveGeometry())
        self.settings.setValue("windowState", self.saveState())
        super().closeEvent(ev)
