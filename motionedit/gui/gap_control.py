"""すき間の生成の GUI(docs/design_timeline.md §7.9)。MainWindow に混ぜて使う。

- GapPanel: 「つなぎ目の設定」に足す欄(すき間のときだけ見せる)。
- GapMixin: 生成エンジン(MbClient)の起動・自動生成・状態の表示・書き出しの確認。
"""
from __future__ import annotations

import os

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtWidgets import (QApplication, QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
                               QMessageBox, QPushButton, QSizePolicy, QSpinBox, QWidget)

from ..core import sequence as sq
from ..core.gen import MAX_VARIATION, GenStore
from ..core.soma import SomaRef, soma_check, soma_precheck
from ..mb import paths as mbpaths

DEFAULT_GAP = 28
STATUS_TEXT = {
    "generated": "生成 {g}f",
    "needed": "未生成(仮の補間)",
    "blocked": "前の生成待ち",
    "generating": "生成中…",
    "unsupported": "生成できません",
    "failed": "生成できません",
}

_STATUS_BADGE_STYLE = {
    "generated": ("#122b23", "#10b981", "#6ee7b7"),
    "generating": ("#172554", "#3b82f6", "#93c5fd"),
    "needed": ("#2b2113", "#f59e0b", "#fcd34d"),
    "blocked": ("#2b2113", "#d97706", "#fcd34d"),
    "failed": ("#2e161b", "#ef4444", "#fca5a5"),
    "unsupported": ("#2e161b", "#ef4444", "#fca5a5"),
    "neutral": ("#1f232b", "#4b5563", "#cbd5e1"),
}


def _classify_status(text: str) -> str:
    t = text.strip()
    if t.startswith("生成済み"):
        return "generated"
    if t.startswith("生成中"):
        return "generating"
    if t.startswith("生成できません"):
        return "failed"
    if t.startswith("前のすき間"):
        return "blocked"
    if t.startswith("未生成"):
        return "needed"
    return "neutral"


class _StatusBadge(QLabel):
    """折り返し行数を正確に反映し、縦の見切れを防ぐステータスバッジ。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWordWrap(True)
        self.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)

    def minimumSizeHint(self) -> QSize:
        sh = super().minimumSizeHint()
        w = self.width()
        if w > 40 and self.hasHeightForWidth():
            h = self.heightForWidth(w)
            if h > 0:
                return QSize(min(sh.width(), 120), h + 4)
        return QSize(min(sh.width(), 120), sh.height() + 4)

    def sizeHint(self) -> QSize:
        sh = super().sizeHint()
        w = self.width()
        if w > 40 and self.hasHeightForWidth():
            h = self.heightForWidth(w)
            if h > 0:
                return QSize(sh.width(), h + 4)
        return QSize(sh.width(), sh.height() + 4)

    def resizeEvent(self, ev) -> None:
        super().resizeEvent(ev)
        self.updateGeometry()


class GapPanel(QWidget):
    """つなぎ目の種類と、すき間の設定。"""
    kindChanged = Signal(str)                 # 'blend' | 'gap'
    changed = Signal(dict)                    # set_joint に渡す変更
    generateRequested = Signal()
    generateAllRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.kind_combo = QComboBox()
        self.kind_combo.addItem("ブレンド(重ねる)", "blend")
        self.kind_combo.addItem("すき間(生成で埋める)", "gap")
        self.kind_combo.setMinimumHeight(24)

        self.len_combo = QComboBox()
        for g in sq.GAP_FRAMES:
            self.len_combo.addItem(f"{g} f ({g / 30.0:.2f} 秒)", g)
        self.len_combo.setMinimumHeight(24)

        self.targets_spin = QSpinBox()
        self.targets_spin.setRange(1, 4)
        self.targets_spin.setMinimumHeight(24)
        self.targets_spin.setToolTip("1 = 止まって着く、2 以上 = 後ろの動きの速さに合わせる")

        self.travel_spin = QSpinBox()
        self.travel_spin.setRange(0, 300)
        self.travel_spin.setSuffix(" %")
        self.travel_spin.setMinimumHeight(24)
        self.travel_spin.setToolTip("後ろのクリップを置く距離の倍率(100 % = 前後の速さから見積もった距離)")

        self.var_spin = QSpinBox()
        self.var_spin.setRange(0, MAX_VARIATION)
        self.var_spin.setMinimumHeight(24)
        self.var_spin.setToolTip("結果を変える番号(推論のときの向きを 30° ずつ変えます。0 が既定)")

        self.gen_btn = QPushButton("生成")
        self.gen_btn.setObjectName("primaryButton")
        self.gen_btn.setMinimumHeight(26)

        self.gen_all_btn = QPushButton("すべて生成")
        self.gen_all_btn.setObjectName("secondaryButton")
        self.gen_all_btn.setMinimumHeight(26)

        self.status = _StatusBadge()
        self.status.setObjectName("gapStatusBadge")

        f = QFormLayout(self)
        f.setContentsMargins(0, 0, 0, 0)
        f.setHorizontalSpacing(8)
        f.setVerticalSpacing(4)
        f.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        kind_lab = QLabel("種類")
        kind_lab.setMinimumWidth(82)
        self._kind_lab = kind_lab
        f.addRow(kind_lab, self.kind_combo)

        self.gap_rows = [("長さ", self.len_combo), ("target の枚数", self.targets_spin),
                         ("移動量", self.travel_spin), ("変化", self.var_spin)]
        self._labels = []
        for text, w in self.gap_rows:
            lab = QLabel(text)
            lab.setMinimumWidth(82)
            self._labels.append(lab)
            f.addRow(lab, w)

        bb = QWidget()
        hb = QHBoxLayout(bb)
        hb.setContentsMargins(0, 2, 0, 2)
        hb.setSpacing(6)
        hb.addWidget(self.gen_btn, 1)
        hb.addWidget(self.gen_all_btn, 1)
        self._btns = bb
        f.addRow(bb)
        f.addRow(self.status)

        self.kind_combo.currentIndexChanged.connect(lambda _i: self.kindChanged.emit(self.kind_combo.currentData()))
        self.len_combo.currentIndexChanged.connect(lambda _i: self.changed.emit({"gap": self.len_combo.currentData()}))
        self.targets_spin.valueChanged.connect(lambda v: self.changed.emit({"gap_targets": int(v)}))
        self.travel_spin.valueChanged.connect(lambda v: self.changed.emit({"gap_travel": round(v / 100.0, 4)}))
        self.var_spin.valueChanged.connect(lambda v: self.changed.emit({"gap_variation": int(v)}))
        self.gen_btn.clicked.connect(self.generateRequested)
        self.gen_all_btn.clicked.connect(self.generateAllRequested)
        self._apply_status_badge("")

    def _apply_status_badge(self, text: str) -> None:
        import html
        state = _classify_status(text)
        self.status.setProperty("status", state)
        bg, accent, fg = _STATUS_BADGE_STYLE[state]
        self.status.setStyleSheet(
            f"QLabel#gapStatusBadge {{"
            f" background-color: {bg};"
            f" color: {fg};"
            f" border: 1px solid #2e3440;"
            f" border-left: 3px solid {accent};"
            f" border-radius: 4px;"
            f" padding: 6px 8px;"
            f" font-size: 11px;"
            f"}}"
        )
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if len(lines) > 1:
            head = f"<span style='color:{fg}; font-weight:600;'>{html.escape(lines[0])}</span>"
            rest = "<br>".join(f"<span style='color:#b4bcc8;'>{html.escape(ln)}</span>" for ln in lines[1:])
            self.status.setTextFormat(Qt.RichText)
            self.status.setText(f"{head}<br>{rest}")
        else:
            self.status.setTextFormat(Qt.PlainText)
            self.status.setText(text)
        self.status.updateGeometry()
        self.updateGeometry()

    def widgets(self):
        return [self.kind_combo, self.len_combo, self.targets_spin, self.travel_spin, self.var_spin]

    def load(self, j: sq.Junction | None, status_text: str, can_generate: bool) -> None:
        for w in self.widgets():
            w.blockSignals(True)
        on = j is not None
        self.kind_combo.setEnabled(on)
        is_gap = on and j.gap > 0
        self.kind_combo.setCurrentIndex(1 if is_gap else 0)
        for lab, (_t, w) in zip(self._labels, self.gap_rows):
            lab.setVisible(is_gap)
            w.setVisible(is_gap)
        self._btns.setVisible(is_gap)
        self.status.setVisible(is_gap)
        if is_gap:
            self.len_combo.setCurrentIndex(max(0, self.len_combo.findData(j.gap)))
            self.targets_spin.setValue(j.gap_targets)
            self.travel_spin.setValue(int(round(j.gap_travel * 100)))
            self.var_spin.setValue(j.gap_variation)
            self.status.setText(status_text)
            self._apply_status_badge(status_text)
            self.gen_btn.setEnabled(can_generate)
        for w in self.widgets():
            w.blockSignals(False)

    def retranslate_ui(self) -> None:
        from .i18n import t
        self._kind_lab.setText(t("joint.kind"))
        self.kind_combo.blockSignals(True)
        self.kind_combo.setItemText(0, t("joint.kind_blend"))
        self.kind_combo.setItemText(1, t("joint.kind_gap"))
        self.kind_combo.blockSignals(False)
        for lab, key in zip(self._labels, ("joint.len", "joint.targets", "joint.travel", "joint.var")):
            lab.setText(t(key))
        self.gen_btn.setText(t("joint.gen"))
        self.gen_all_btn.setText(t("joint.gen_all"))


class GapMixin:
    """MainWindow に混ぜる。self.spec, self.media, self.settings, self.seq_timeline などを使う。"""

    # ---------------------------------------------------------------- 準備
    def _init_gaps(self) -> None:
        self.gens = GenStore()
        self.soma_ref: SomaRef | None = None
        try:
            if mbpaths.soma_ref_valid(None):
                self.soma_ref = SomaRef.load(mbpaths.soma_ref_path())
        except Exception:  # noqa: BLE001
            self.soma_ref = None
        self.mb = None
        self.gap_infos: list = []
        self._gap_fail: dict[str, str] = {}       # 要求の key → 失敗の理由
        self._gen_inflight: dict[int, str] = {}   # id → 要求の key
        self._mb_status = ""
        self._gen_all = False                     # 「すべて生成」の続き(自動生成がオフでも、連なるすき間を最後まで)
        self._gen_joint: int | None = None        # 基準骨格を取ったあとで生成するつなぎ目([生成] を押した)
        self._mb_ref = None                       # 基準骨格だけを取る、エンジンなしのワーカー
        self._ref_tried = False
        self._saved_gen_keys: set[str] = set()    # 保存した(または開いた)時点の生成結果の key
        self._saved_rename_takes: bool | None = None
        self.auto_timer = QTimer(self)
        self.auto_timer.setSingleShot(True)
        self.auto_timer.setInterval(300)
        self.auto_timer.timeout.connect(self._auto_generate)
        self.blink_timer = QTimer(self)
        self.blink_timer.setInterval(500)
        self.blink_timer.timeout.connect(self._blink)

    def _gap_menu(self) -> None:
        g = self.menuBar().addMenu("生成(&G)")
        self._menu_gen = g
        self.act["mb_start"] = self._action(g, "生成エンジンを起動", None, self.start_engine)
        self.act["mb_all"] = self._action(g, "すべてのすき間を生成", None, self.generate_all)
        self.act["mb_stop"] = self._action(g, "生成エンジンを停止", None, self.stop_engine)
        g.addSeparator()
        a_batch = self._action(g, "一括つなぎモーション生成…", None, self.open_batch_transition_dialog)
        self.act["mb_batch"] = a_batch
        if hasattr(self, "_tr_actions"):
            self._tr_actions.append((a_batch, "act.batch_transition"))
        g.addSeparator()
        a = self._action(g, "編集のたびに自動で生成", None, self._toggle_auto)
        a.setCheckable(True)
        a.setChecked(self.auto_enabled())
        self.act["mb_auto"] = a
        self._action(g, "MotionBricks の場所…", None, self._choose_mb_root)
        self._action(g, "TensorRT のキャッシュを消す…", None, self._clear_trt_cache)

    def open_batch_transition_dialog(self):
        from .batch_transition_dialog import BatchTransitionDialog
        dlg = getattr(self, "_batch_dialog", None)
        if dlg is not None:
            try:
                if dlg.isVisible():
                    dlg.refresh_from_window()
                    dlg.raise_()
                    dlg.activateWindow()
                    return dlg
                dlg.force_cancel_and_disconnect()
                dlg.deleteLater()
            except RuntimeError:
                pass
            self._batch_dialog = None
        dlg = BatchTransitionDialog(self)
        self._batch_dialog = dlg
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        return dlg

    def auto_enabled(self) -> bool:
        v = self.settings.value("mb/auto", True)
        return v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes")

    def _toggle_auto(self) -> None:
        on = not self.auto_enabled()
        self.settings.setValue("mb/auto", on)
        self.act["mb_auto"].setChecked(on)
        if on:
            self.auto_timer.start()

    def mb_root(self) -> str:
        saved = getattr(self, "_mb_root_override", None) or self.settings.value("mb/root") or None
        return mbpaths.mb_root(saved)

    def _choose_mb_root(self) -> None:
        cur = self.mb_root()
        d = QFileDialog.getExistingDirectory(self, "MotionBricks のフォルダ", cur)
        if d:
            self._mb_root_override = d
            self.settings.setValue("mb/root", d)
            self.settings.sync()
            self.stop_engine()
            if self.mb is not None:
                self.mb.root = d
            self._soma_mesh_tried = False
            err = mbpaths.check_installation(d)
            if err:
                self.statusBar().showMessage(f"MotionBricks: {err}", 8000)
            else:
                self.statusBar().showMessage(f"MotionBricks の場所を設定しました: {d}", 5000)

    def _clear_trt_cache(self) -> None:
        """MotionEdit 側の TensorRT のプランを消す(次の起動で作り直すかコピーし直す)。"""
        d = os.path.join(mbpaths.data_dir(), "trt-cache")
        files = [f for f in os.listdir(d) if os.path.isfile(os.path.join(d, f))]
        if not files:
            self.statusBar().showMessage("TensorRT のキャッシュはありません", 5000)
            return
        if not getattr(self, "quiet", False):
            ans = QMessageBox.question(self, "TensorRT のキャッシュ",
                                       f"{d} のファイル {len(files)} 個を消し、生成エンジンを停止します。\n"
                                       "次の起動でプランをコピーし直すか、作り直します(MotionBricks 側は変えません)。",
                                       QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if ans != QMessageBox.Yes:
                return
        self.stop_engine()
        for f in files:
            try:
                os.remove(os.path.join(d, f))
            except OSError:
                pass
        self.statusBar().showMessage("TensorRT のキャッシュを消しました", 5000)

    # ---------------------------------------------------------------- エンジン
    def _mb_precision(self) -> str:
        v = str(self.settings.value("mb/precision", "fp32") or "fp32")
        return v if v in ("fp32", "fp16") else "fp32"

    def mb_client(self):
        if self.mb is None:
            from ..mb.client import MbClient
            self.mb = MbClient(self, root=self.settings.value("mb/root") or None, precision=self._mb_precision())
            self.mb.ready.connect(self._mb_ready)
            self.mb.status.connect(self._mb_status_changed)
            self.mb.failed.connect(self._mb_failed)
            self.mb.skeletonReady.connect(self._mb_skeleton)
            self.mb.generated.connect(self._mb_generated)
            self.mb.generateFailed.connect(self._mb_generate_failed)
            self.mb.stateChanged.connect(lambda _s: self._refresh_gap_states())
        return self.mb

    def engine_running(self) -> bool:
        return self.mb is not None and self.mb.state in ("ready", "busy")

    def _prepare_plan(self) -> bool:
        """初回だけ、MotionBricks 側の既存のプランを MotionEdit 側へコピーするか聞く(§7.8)。"""
        if os.environ.get("MOTIONEDIT_MB_WORKER") or mbpaths.local_plans():
            return True
        root = mbpaths.mb_root(self.settings.value("mb/root") or None)
        src = mbpaths.mb_plans(root)
        if not src:
            if not getattr(self, "quiet", False):
                QMessageBox.information(self, "生成エンジン",
                                        "初回はプランの作成に 1〜数分かかります(GPU を使います)。")
            return True
        if getattr(self, "quiet", False):
            return True
        size = os.path.getsize(src[0]) / 1e6
        ans = QMessageBox.question(
            self, "生成エンジン",
            f"初回はプランの作成に 1〜数分かかります。\n既にある MotionBricks のプラン({size:.0f} MB)を"
            f"コピーして使いますか?\n(コピー先: {os.path.join(mbpaths.data_dir(), 'trt-cache')})",
            QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel, QMessageBox.Yes)
        if ans == QMessageBox.Cancel:
            return False
        if ans == QMessageBox.Yes:
            QApplication.setOverrideCursor(self.cursor())
            try:
                self.statusBar().showMessage("プランをコピー中…")
                QApplication.processEvents()
                mbpaths.copy_plan(src[0])
                self.settings.setValue("mb/copied_plan", os.path.basename(src[0]))
            except OSError as e:
                QMessageBox.warning(self, "生成エンジン", f"プランをコピーできませんでした: {e}")
            finally:
                QApplication.restoreOverrideCursor()
                self.statusBar().clearMessage()
        return True

    def start_engine(self) -> bool:
        c = self.mb_client()
        if c.state != "stopped":
            return True
        if not self._prepare_plan():
            return False
        self._mb_status = "生成エンジンを起動中…"
        self.statusBar().showMessage(self._mb_status)
        c.start(engine=True)
        return c.state != "stopped"

    def stop_engine(self) -> None:
        self._gen_inflight.clear()          # 先に消す(止める途中で届く失敗をすき間の失敗にしない)
        self._gen_all = False
        self._gen_joint = None
        if self.mb is not None:
            self.mb.stop()
        if self._mb_ref is not None:
            self._mb_ref.stop()
        self.blink_timer.stop()
        self._refresh_gap_states()

    def _mb_ready(self, info: dict) -> None:
        self._mb_status = f"生成エンジンの準備ができました({info.get('device', '')}、{info.get('startup_s', 0):.1f} 秒)"
        self.statusBar().showMessage(self._mb_status, 8000)
        if self.auto_enabled():
            self.auto_timer.start()

    def _mb_status_changed(self, stage: str, frac: float) -> None:
        label = {"import": "読み込み", "skeleton": "骨格", "engine": "エンジンの準備(初回はプランを作成)"}.get(stage, stage)
        pct = f" {frac * 100:.0f} %" if frac >= 0 else ""
        self.statusBar().showMessage(f"生成エンジンを準備中({label}{pct})")

    def _mb_failed(self, code: str, msg: str) -> None:
        text = {"NOT_FOUND": msg, "NO_CUDA": "生成には NVIDIA GPU が必要です"}.get(code, f"{code}: {msg}")
        self.statusBar().showMessage(f"生成エンジン: {text}", 10000)
        for i in list(self._gen_inflight):
            self._gap_fail[self._gen_inflight.pop(i)] = text
        self._gen_all = False
        self._gen_joint = None
        self._refresh_gap_states()
        if self.soma_ref is None:
            self._fetch_ref_light()          # GPU がなくても、基準骨格があれば保存済みの結果は使える
        if not getattr(self, "quiet", False):
            box = QMessageBox(QMessageBox.Warning, "生成エンジン", text, parent=self)
            if self.mb is not None and self.mb.stderr_tail:
                box.setDetailedText("\n".join(self.mb.stderr_tail))
            box.exec()

    def _mb_skeleton(self, ref: SomaRef) -> None:
        self.soma_ref = ref
        if self._mb_ref is not None:
            self._mb_ref.stop()
        self._recompute()

    def _reset_gen_state(self) -> None:
        """プロジェクトを開き直すとき: 生成結果・失敗の記録・送った要求を捨てる(履歴も消えるので戻る先はない)。"""
        self.gens.clear()
        self._gap_fail.clear()
        self._gen_inflight.clear()
        self._gen_all = False
        self._gen_joint = None
        if self.mb is not None:
            self.mb.cancel_pending()
        self.blink_timer.stop()

    def _fetch_ref_light(self) -> None:
        """基準骨格だけを、エンジンなし(GPU なし)のワーカーで取る。セッションで 1 回だけ。"""
        if self.soma_ref is not None or self._ref_tried:
            return
        self._ref_tried = True
        from ..mb.client import MbClient
        c = MbClient(self, root=self.settings.value("mb/root") or None, precision=self._mb_precision())
        c.skeletonReady.connect(self._mb_skeleton)
        c.failed.connect(lambda code, msg: self.statusBar().showMessage(f"生成エンジンの情報を取れません: {msg}", 8000))
        self._mb_ref = c
        c.start(engine=False)                # ready のあと、基準骨格がなければ自動で取る

    def _mb_generated(self, i: int, res) -> None:
        self._gen_inflight.pop(i, None)
        self.gens.put(res)
        self._gap_fail.pop(res.request.key, None)
        if not self._gen_inflight:
            self.blink_timer.stop()
        self.schedule_gap_recompute()

    def _mb_generate_failed(self, i: int, code: str, msg: str) -> None:
        key = self._gen_inflight.pop(i, None)
        if key:
            self._gap_fail[key] = f"{code}: {msg}"
        self._gen_all = False
        if not self._gen_inflight:
            self.blink_timer.stop()
        self.statusBar().showMessage(f"生成できませんでした: {msg}", 8000)
        self._refresh_gap_states()
        self._load_joint_ui()

    def schedule_gap_recompute(self) -> None:
        """生成結果が届いたら再計算(ドラッグ中は待つ)。"""
        if self.seq_timeline.dragging:
            QTimer.singleShot(200, self.schedule_gap_recompute)
            return
        self._recompute()

    def _blink(self) -> None:
        self.seq_timeline._blink = not self.seq_timeline._blink
        self.seq_timeline.update()

    # ---------------------------------------------------------------- 生成
    def _inflight_keys(self) -> set[str]:
        return set(self._gen_inflight.values())

    def _request_gap(self, info, *, retry: bool) -> bool:
        req = info.request
        if req is None or info.status != "needed":
            return False
        if req.key in self._inflight_keys() or (req.key in self._gap_fail and not retry):
            return False
        self._gap_fail.pop(req.key, None)
        i = self.mb_client().generate(req)
        self._gen_inflight[i] = req.key
        self.blink_timer.start()
        return True

    def waiting_for_ref(self, info) -> bool:
        """基準骨格がまだないだけで「生成できません」になっているすき間か(エンジンを起動すれば生成できる)。"""
        return (info.status == "unsupported" and self.soma_ref is None and info.message == sq.NO_REF_REASON
                and self.gap_ok(info.joint)[0])

    def generate_gap(self, k: int) -> None:
        if self.recalc_timer.isActive():
            self._recompute()
        info = next((g for g in self.gap_infos if g.joint == k), None)
        if info is None:
            return
        if self.waiting_for_ref(info):
            # 起動 → ready → 基準骨格 → 再計算 → このすき間を要求(_after_recompute)
            self._gen_joint = k
            self.start_engine()
            self._refresh_gap_states()
            return
        if info.status == "unsupported":
            self.statusBar().showMessage(info.message, 8000)
            return
        if info.status == "blocked":
            self.statusBar().showMessage("前のすき間を先に生成します", 5000)
            self.generate_all()
            return
        if not self.engine_running() and not self.start_engine():
            return
        self._request_gap(info, retry=True)
        self._refresh_gap_states()

    def generate_all(self) -> None:
        if self.recalc_timer.isActive():
            self._recompute()
        if not any(g.status in ("needed", "blocked") or self.waiting_for_ref(g) for g in self.gap_infos):
            self.statusBar().showMessage("生成が必要なすき間はありません", 4000)
            return
        if not self.engine_running() and not self.start_engine():
            return
        self._gen_all = True
        self._auto_generate(retry=True, force=True)

    def _auto_generate(self, retry: bool = False, force: bool = False) -> None:
        if self._gen_all and not any(g.status in ("needed", "blocked") or self.waiting_for_ref(g)
                                     for g in self.gap_infos):
            self._gen_all = False
        force = force or (self._gen_all and self.engine_running())
        if not (force or (self.auto_enabled() and self.engine_running())):
            return
        if self.seq_timeline.dragging or self.recalc_timer.isActive():
            self.auto_timer.start()
            return
        sent = False
        for g in self.gap_infos:      # 前から順に(blocked は前が終わって再計算した後に needed になる)
            sent |= self._request_gap(g, retry=retry)
        if sent:
            self._refresh_gap_states()

    # ---------------------------------------------------------------- 状態
    def gap_ok(self, k: int) -> tuple[bool, str]:
        """つなぎ目 k をすき間にできるか(SOMA 骨格どうしか)。"""
        segs = self.spec.segs
        if not (0 <= k < len(segs) - 1):
            return False, ""
        for s in (segs[0], segs[k], segs[k + 1]):
            c = self.media.get(s.path)
            if c is None:
                return False, "素材が読み込まれていません"
            why = soma_check(c, self.soma_ref) if self.soma_ref is not None else soma_precheck(c)
            if why:
                return False, f"すき間の生成は SOMA 骨格のクリップどうしだけです: {why}"
        return True, ""

    def gap_state(self, info) -> tuple[str, str]:
        """(表示の状態, 理由の文)。"""
        req = info.request
        if req is not None and req.key in self._inflight_keys():
            return "generating", "生成中…"
        if req is not None and info.status == "needed" and req.key in self._gap_fail:
            return "failed", self._gap_fail[req.key]
        return info.status, info.message

    def _refresh_gap_states(self) -> None:
        states = {}
        lay = self.seq_layout
        for g in self.gap_infos:
            st, _msg = self.gap_state(g)
            n = self.spec.joints[g.joint].gap if g.joint < len(self.spec.joints) else 0
            states[g.joint] = (st, STATUS_TEXT.get(st, st).format(g=n))
        # 計算がまだ / 失敗したときの既定(仮の補間)
        if lay is not None:
            for k, gj in enumerate(lay.junctions):
                if gj.kind == "gap" and k not in states:
                    states[k] = ("needed", STATUS_TEXT["needed"])
        self.seq_timeline.set_gap_states(states)

    def _after_recompute(self, res) -> None:
        self.gap_infos = list(res.gaps) if res is not None else []
        self._refresh_gap_states()
        if self._gen_joint is not None and self.engine_running() and self.soma_ref is not None:
            k, self._gen_joint = self._gen_joint, None
            info = next((g for g in self.gap_infos if g.joint == k), None)
            if info is not None and info.status == "needed":
                self._request_gap(info, retry=True)
                self._refresh_gap_states()
        if self.gap_infos and (self.auto_enabled() or self._gen_all) and self.engine_running():
            self.auto_timer.start()
        if self.soma_ref is None and any(self.waiting_for_ref(g) for g in self.gap_infos) \
                and (self.mb is None or self.mb.state == "stopped"):
            self._fetch_ref_light()
        self._update_title()

    def gap_status_text(self, k: int) -> tuple[str, bool]:
        """設定欄の文と、[生成] を押せるか。"""
        info = next((g for g in self.gap_infos if g.joint == k), None)
        if info is None:
            return "(計算中)", False
        st, msg = self.gap_state(info)
        if self.waiting_for_ref(info):
            return ("未生成(仮の補間で表示しています)\n生成エンジンを起動すると生成できます([生成] で起動します)",
                    True)
        head = {"generated": "生成済み", "needed": "未生成(仮の補間で表示しています)", "blocked": "前のすき間の生成待ち",
                "generating": "生成中…", "unsupported": "生成できません", "failed": "生成できませんでした"}[st]
        lines = [head]
        if st in ("unsupported", "failed") and msg:
            lines.append(msg)
        pl = info.placement or {}
        if pl and self.spec.joints[k].align != "none":
            lines.append(f"前の終点から {pl.get('distance_m', 0):.2f} m 先、向きの差 {pl.get('yaw_deg', 0):.0f}°")
        elif pl:
            lines.append(f"ファイルの座標のまま(前の終点から {pl.get('distance_m', 0):.2f} m)")
        if st == "generated" and info.result is not None:
            ms = (info.result.meta or {}).get("ms", {})
            if "total" in ms:
                lines.append(f"生成 {ms['total']:.0f} ms")
            if "endpoint_mm" in pl:
                lines.append(f"端点の誤差 {pl['endpoint_mm']:.3f} mm / {pl.get('endpoint_deg', 0):.3f}°")
            if info.message:
                lines.append(info.message)
        if self.mb is None or self.mb.state == "stopped":
            lines.append("(生成エンジンは停止中。[生成] で起動します)")
        return "\n".join(lines), st in ("needed", "failed", "blocked")

    def placeholder_gaps(self) -> int:
        return sum(1 for g in self.gap_infos if g.status != "generated")

    def set_gap(self, k: int, **changes) -> None:
        """プログラムからすき間を設定する(テスト用)。"""
        self._pull_st()
        if changes.get("gap", 0) > 0:
            ok, why = self.gap_ok(k)
            if not ok:
                raise ValueError(why)
        self.commit(sq.set_joint(self.spec, k, **changes), "すき間の変更")

    def _gap_kind_changed(self, kind: str) -> None:
        k = self.joint_combo.currentIndex()
        if not (0 <= k < len(self.spec.joints)):
            return
        j = self.spec.joints[k]
        if kind == "gap" and j.gap == 0:
            ok, why = self.gap_ok(k)
            if not ok:
                self.statusBar().showMessage(why, 8000)
                self._load_joint_ui()
                return
            self.commit(sq.set_joint(self.spec, k, gap=DEFAULT_GAP), "すき間にする")
        elif kind == "blend" and j.gap > 0:
            self.commit(sq.set_joint(self.spec, k, gap=0), "ブレンドに戻す")

    def _gap_fields_changed(self, changes: dict) -> None:
        self._pull_st()
        k = self.joint_combo.currentIndex()
        if not (0 <= k < len(self.spec.joints)) or self.spec.joints[k].gap == 0:
            return
        key = ("gapfield", k, tuple(sorted(changes)))
        self.commit(sq.set_joint(self.spec, k, **changes), "すき間の変更", key, later=True)
