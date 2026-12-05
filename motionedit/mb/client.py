"""MotionBricks のワーカーを呼ぶ側(docs/design_timeline.md §7.8)。

- run_blocking / fetch_soma_ref: subprocess で 1 回だけ動かす(CLI・テスト用)。
- MbClient: QProcess で常駐ワーカーを持つ(GUI 用。GUI スレッドをふさがない)。
"""
from __future__ import annotations

import datetime
import itertools
import json
import os
import subprocess
import time
from collections import deque

import numpy as np

from ..core.gen import GapRequest, GenResult
from ..core.soma import SomaRef
from . import paths

READY_TIMEOUT_S = 20 * 60       # ビルドを含む。status が来ている間は延長
STATUS_GRACE_S = 120            # 最後の status からこの時間なにも来なければ時間切れ
GENERATE_TIMEOUT_S = 60
_SEQ = itertools.count(1)


class MbError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _job_paths(tag: str) -> tuple[str, str]:
    n = f"{os.getpid()}_{next(_SEQ)}_{int(time.time() * 1000) % 100000000}"
    d = paths.worker_cwd()
    return os.path.join(d, f"req_{tag}_{n}.npz"), os.path.join(d, f"res_{tag}_{n}.npz")


def _now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def read_result(req: GapRequest, res_path: str, ev: dict, ready: dict | None) -> GenResult:
    with np.load(res_path, allow_pickle=False) as d:
        poses = np.array(d["poses"], dtype=np.float32)
        fc = np.array(d["foot_contacts"], dtype=np.float32)
    meta = {"ms": ev.get("ms", {}), "created": _now()}
    if ready:
        meta.update({k: ready.get(k) for k in ("tensorrt", "device", "motionbricks", "model")})
    if poses.shape != (req.frames, len(req.names), 7):
        raise MbError("CONTRACT", f"生成結果の形 {poses.shape} が期待 {(req.frames, len(req.names), 7)} と違います")
    return GenResult(req, poses, fc, meta)


def _cleanup(*ps: str) -> None:
    for p in ps:
        try:
            os.remove(p)
        except OSError:
            pass


# ---------------------------------------------------------------- 同期(subprocess)

class _Proc:
    def __init__(self, *, engine: bool, root: str | None = None):
        root = paths.mb_root(root)
        why = paths.check_installation(root)
        if why:
            raise MbError("NOT_FOUND", why)
        self.p = subprocess.Popen(paths.worker_command(root, engine=engine), cwd=paths.worker_cwd(),
                                  env=paths.worker_env(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.err: deque[str] = deque(maxlen=40)
        import threading
        threading.Thread(target=self._drain, daemon=True).start()
        self.ready = self.wait_for("ready", READY_TIMEOUT_S)

    def _drain(self):
        try:
            for line in self.p.stderr:
                self.err.append(line.rstrip())
        except (OSError, ValueError):
            pass

    def wait_for(self, kind: str, timeout: float) -> dict:
        import queue
        import threading
        q: queue.Queue = queue.Queue()

        def rd():
            try:
                line = self.p.stdout.readline()
            except (OSError, ValueError):
                line = ""
            q.put(line)
        # 期限は 2 本: 全体の上限(延ばさない)と、無音の上限(status が来るたびに延ばす)。
        # ワーカーは準備の間 1 秒おきに status を出すので、固まっても全体の上限で必ず抜ける
        total = time.monotonic() + timeout
        quiet = time.monotonic() + min(timeout, STATUS_GRACE_S)
        while True:
            t = threading.Thread(target=rd, daemon=True)
            t.start()
            try:
                line = q.get(timeout=max(0.1, min(total, quiet) - time.monotonic()))
            except queue.Empty:
                self.kill()
                raise MbError("TIMEOUT", f"ワーカーの応答がありません({timeout:.0f} 秒)") from None
            if not line:
                code = self.p.wait(5)
                tail = "\n".join(list(self.err)[-5:])
                raise MbError("CRASH", f"ワーカーが終了しました(終了コード {code})\n{tail}")
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if ev.get("event") == "status":
                quiet = time.monotonic() + STATUS_GRACE_S
                continue
            if ev.get("event") == "error":
                raise MbError(ev.get("code", "INTERNAL"), ev.get("message", ""))
            if ev.get("event") == kind:
                return ev

    def send(self, **cmd) -> None:
        self.p.stdin.write(json.dumps(cmd, ensure_ascii=False) + "\n")
        self.p.stdin.flush()

    def close(self) -> None:
        try:
            self.send(cmd="quit")
            self.p.stdin.close()
            self.p.wait(10)
        except Exception:  # noqa: BLE001
            self.kill()
        for f in (self.p.stdin, self.p.stdout, self.p.stderr):
            try:
                f.close()
            except Exception:  # noqa: BLE001
                pass

    def kill(self) -> None:
        try:
            self.p.kill()
        except Exception:  # noqa: BLE001
            pass


def fetch_soma_ref(*, root: str | None = None, use_cache: bool = True) -> SomaRef:
    """SOMA の基準骨格(GPU なしで取れる)。保存済みがあればそれを使う。"""
    if use_cache and paths.soma_ref_valid(None):
        return SomaRef.load(paths.soma_ref_path())
    pr = _Proc(engine=False, root=root)
    try:
        out = paths.soma_ref_path() + ".new.npz"
        pr.send(cmd="skeleton", out=out)
        pr.wait_for("skeleton", 60)
        os.replace(out, paths.soma_ref_path())
        paths.write_soma_ref_stamp(pr.ready)
    finally:
        pr.close()
    return SomaRef.load(paths.soma_ref_path())


class BlockingEngine:
    """常駐のワーカーを subprocess で持ち、1 件ずつ生成する(CLI・テスト用)。with で使う。"""

    def __init__(self, *, root: str | None = None):
        t0 = time.perf_counter()
        self._pr = _Proc(engine=True, root=root)
        self.ready = self._pr.ready
        self.startup_s = time.perf_counter() - t0
        self._n = 0

    def generate(self, req: GapRequest) -> GenResult:
        rq, rs = _job_paths("blk")
        req.save_npz(rq)
        try:
            self._n += 1
            self._pr.send(cmd="generate", id=self._n, request=rq, response=rs)
            ev = self._pr.wait_for("done", GENERATE_TIMEOUT_S)
            return read_result(req, rs, ev, self.ready)
        finally:
            _cleanup(rq, rs)

    def close(self) -> None:
        self._pr.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def run_blocking(requests: list[GapRequest], *, timeout: float = READY_TIMEOUT_S, root: str | None = None,
                 info: dict | None = None) -> list[GenResult]:
    """要求を順に生成する(CLI・テスト用)。info に ready の内容と所要時間を入れる。"""
    with BlockingEngine(root=root) as eng:
        if info is not None:
            info["ready"] = eng.ready
            info["startup_s"] = eng.startup_s
        return [eng.generate(req) for req in requests]


def load_fbx_with_mb(path: str, *, root: str | None = None) -> np.ndarray:
    """MotionBricks 自身の FBX 読み込み(Blender 経由)の姿勢 [F,77,7](テストの照合専用)。"""
    pr = _Proc(engine=False, root=root)
    try:
        out = _job_paths("fbx")[1]
        pr.send(cmd="load_fbx", path=os.path.abspath(path), out=out)
        pr.wait_for("loaded", 600)
        with np.load(out, allow_pickle=False) as d:
            poses = np.array(d["poses"], dtype=np.float32)
        _cleanup(out)
        return poses
    finally:
        pr.close()


# ---------------------------------------------------------------- 非同期(QProcess)

try:
    from PySide6.QtCore import QObject, QProcess, QTimer, Signal
except ImportError:  # pragma: no cover - GUI なしの環境
    QObject = object  # type: ignore[misc,assignment]


if QObject is not object:
    class MbClient(QObject):
        """常駐ワーカー。要求は 1 件ずつ順に送る。"""
        ready = Signal(dict)
        status = Signal(str, float)
        failed = Signal(str, str)                   # 起動・全体の失敗 (code, message)
        skeletonReady = Signal(object)              # SomaRef
        generated = Signal(int, object)             # (id, GenResult)
        generateFailed = Signal(int, str, str)      # (id, code, message)
        stateChanged = Signal(str)                  # 'stopped' | 'starting' | 'ready' | 'busy'

        def __init__(self, parent=None, *, root: str | None = None, precision: str = "fp32"):
            super().__init__(parent)
            self.root = root
            self.precision = precision
            self.proc: QProcess | None = None
            self.state = "stopped"
            self.ready_info: dict | None = None
            self.stderr_tail: deque[str] = deque(maxlen=40)
            self._buf = b""
            self._queue: deque[tuple[int, GapRequest]] = deque()
            self._current: tuple[int, GapRequest, str, str] | None = None
            self._want_skeleton = False
            self._skel_out = ""
            self._ids = itertools.count(1)
            self._restarted = False
            self._timer = QTimer(self)
            self._timer.setSingleShot(True)
            self._timer.timeout.connect(self._on_timeout)
            self._quiet = QTimer(self)          # 起動中の無音の上限(status が来るたびに延ばす)
            self._quiet.setSingleShot(True)
            self._quiet.timeout.connect(self._on_timeout)
            self._reported = False              # 起動の失敗を報告済み(終了で CRASH を重ねない)
            self._stopping = False              # 自分で止めた(終了を失敗にしない)
            # 時間切れ(秒)。テストで短くできるように属性にしておく
            self.ready_timeout_s = READY_TIMEOUT_S
            self.status_grace_s = STATUS_GRACE_S
            self.generate_timeout_s = GENERATE_TIMEOUT_S

        # -- 操作
        def start(self, *, engine: bool = True) -> None:
            if self.proc is not None:
                return
            root = paths.mb_root(self.root)
            why = paths.check_installation(root)
            if why:
                self.failed.emit("NOT_FOUND", why)
                return
            cmd = paths.worker_command(root, engine=engine, precision=self.precision)
            p = QProcess(self)
            p.setProgram(cmd[0])
            p.setArguments(cmd[1:])
            p.setWorkingDirectory(paths.worker_cwd())
            from PySide6.QtCore import QProcessEnvironment
            env = QProcessEnvironment()
            for k, v in paths.worker_env().items():
                env.insert(k, v)
            p.setProcessEnvironment(env)
            p.readyReadStandardOutput.connect(self._on_stdout)
            p.readyReadStandardError.connect(self._on_stderr)
            p.finished.connect(self._on_finished)
            p.errorOccurred.connect(self._on_error)
            self.proc = p
            self._buf = b""
            self._set_state("starting")
            self._timer.start(int(self.ready_timeout_s * 1000))
            self._quiet.start(int(min(self.ready_timeout_s, self.status_grace_s + 1) * 1000))
            self._reported = False
            self._stopping = False
            p.start()

        def request_skeleton(self) -> None:
            self._want_skeleton = True
            if self.state == "stopped":
                self.start(engine=True)
            elif self.state == "ready" and self._current is None:
                self._pump()

        def generate(self, req: GapRequest) -> int:
            i = next(self._ids)
            self._queue.append((i, req))
            if self.state == "stopped":
                self.start(engine=True)
            elif self.state == "ready":
                self._pump()
            return i

        def pending_keys(self) -> set[str]:
            ks = {r.key for _, r in self._queue}
            if self._current is not None:
                ks.add(self._current[1].key)
            return ks

        def cancel_pending(self) -> None:
            self._queue.clear()

        def stop(self) -> None:
            self._queue.clear()
            p = self.proc
            if p is None:
                return
            self._stopping = True
            try:
                p.write(b'{"cmd":"quit"}\n')
                p.closeWriteChannel()
                if not p.waitForFinished(3000):
                    p.kill()
                    p.waitForFinished(2000)
            except RuntimeError:
                pass

        # -- 内部
        def _set_state(self, s: str) -> None:
            if s != self.state:
                self.state = s
                self.stateChanged.emit(s)

        def _send(self, **cmd) -> None:
            self.proc.write((json.dumps(cmd, ensure_ascii=False) + "\n").encode("utf-8"))

        def _pump(self) -> None:
            if self.proc is None or self.state not in ("ready", "busy") or self._current is not None:
                return
            if self._want_skeleton:
                self._want_skeleton = False
                self._skel_out = paths.soma_ref_path() + f".{os.getpid()}.new.npz"
                self._current = (-1, None, "", "")
                self._set_state("busy")
                self._timer.start(int(max(60, self.generate_timeout_s) * 1000))
                self._send(cmd="skeleton", id=-1, out=self._skel_out)
                return
            if not self._queue:
                self._set_state("ready")
                return
            i, req = self._queue.popleft()
            rq, rs = _job_paths("gui")
            try:
                req.save_npz(rq)
            except OSError as e:
                self.generateFailed.emit(i, "INTERNAL", f"要求を書けません: {e}")
                QTimer.singleShot(0, self._pump)
                return
            self._current = (i, req, rq, rs)
            self._set_state("busy")
            self._timer.start(int(self.generate_timeout_s * 1000))
            self._send(cmd="generate", id=i, request=rq, response=rs)

        def _finish_current(self) -> None:
            cur = self._current
            self._current = None
            self._timer.stop()
            if cur is not None and cur[2]:
                _cleanup(cur[2], cur[3])

        def _on_stdout(self) -> None:
            self._buf += bytes(self.proc.readAllStandardOutput())
            while b"\n" in self._buf:
                line, self._buf = self._buf.split(b"\n", 1)
                try:
                    ev = json.loads(line.decode("utf-8"))
                except ValueError:
                    continue
                self._on_event(ev)

        def _on_event(self, ev: dict) -> None:
            kind = ev.get("event")
            if kind == "status":
                self.status.emit(str(ev.get("stage", "")), float(ev.get("fraction", -1.0)))
                if self.state == "starting":
                    self._quiet.start(int(self.status_grace_s * 1000) + 1000)
            elif kind == "ready":
                self._timer.stop()
                self._quiet.stop()
                self.ready_info = ev
                self._restarted = False
                self._set_state("ready")
                if not paths.soma_ref_valid(ev):
                    self._want_skeleton = True
                self.ready.emit(ev)
                self._pump()
            elif kind == "skeleton":
                self._finish_current()
                try:
                    os.replace(self._skel_out, paths.soma_ref_path())
                    if self.ready_info:
                        paths.write_soma_ref_stamp(self.ready_info)
                    self.skeletonReady.emit(SomaRef.load(paths.soma_ref_path()))
                except Exception as e:  # noqa: BLE001
                    self.failed.emit("INTERNAL", f"基準骨格を読めません: {e}")
                self._pump()
            elif kind == "done":
                cur = self._current
                if cur is None or cur[0] != ev.get("id"):
                    return
                try:
                    res = read_result(cur[1], cur[3], ev, self.ready_info)
                except Exception as e:  # noqa: BLE001
                    self._finish_current()
                    self.generateFailed.emit(cur[0], getattr(e, "code", "INTERNAL"), str(e))
                else:
                    self._finish_current()
                    self.generated.emit(cur[0], res)
                self._pump()
            elif kind == "error":
                code, msg = str(ev.get("code", "INTERNAL")), str(ev.get("message", ""))
                cur = self._current
                if cur is not None and ev.get("id") == cur[0] and cur[0] >= 0:
                    self._finish_current()
                    self.generateFailed.emit(cur[0], code, msg)
                    self._pump()
                elif cur is not None and cur[0] == -1:
                    self._finish_current()
                    self.failed.emit(code, msg)
                    self._pump()
                else:
                    if self.state == "starting":
                        # 起動の失敗(NO_CUDA など)。待ち行列もこのコードで失敗にし、終了で CRASH を重ねない
                        self._reported = True
                        for i, _ in list(self._queue):
                            self.generateFailed.emit(i, code, msg)
                        self._queue.clear()
                    self.failed.emit(code, msg)

        def _on_stderr(self) -> None:
            txt = bytes(self.proc.readAllStandardError()).decode("utf-8", "replace")
            for line in txt.splitlines():
                self.stderr_tail.append(line)

        def _on_timeout(self) -> None:
            if self.proc is None:
                return
            starting = self.state == "starting"
            msg = f"生成エンジンの{'起動' if starting else '生成'}が時間内に終わりませんでした"
            self._fail_all("TIMEOUT", msg)
            self._reported = True
            if starting:
                self.failed.emit("TIMEOUT", msg)
            self.proc.kill()

        def _fail_all(self, code: str, msg: str) -> None:
            cur = self._current
            if cur is not None:
                self._finish_current()
                if cur[0] >= 0:
                    self.generateFailed.emit(cur[0], code, msg)
            if self.state == "starting":
                for i, _ in list(self._queue):
                    self.generateFailed.emit(i, code, msg)
                self._queue.clear()

        def _on_error(self, err) -> None:
            if err == QProcess.FailedToStart:
                self._fail_all("NOT_FOUND", "生成エンジンを起動できませんでした")
                self.failed.emit("NOT_FOUND", "生成エンジンを起動できませんでした")
                self._reset()

        def _on_finished(self, code, _status) -> None:
            was = self.state
            tail = "\n".join(list(self.stderr_tail)[-5:])
            reported, self._reported = self._reported, False
            stopping, self._stopping = self._stopping, False
            if stopping:                    # 自分で止めた: 送っていた 1 件は黙って捨てる
                self._queue.clear()
                cur = self._current
                if cur is not None and cur[2]:
                    _cleanup(cur[2], cur[3])
                self._current = None
            elif not reported and (self._current is not None or was == "starting"):
                self._fail_all("CRASH", f"生成エンジンが終了しました(終了コード {code})\n{tail}")
                if was == "starting":
                    self.failed.emit("CRASH", f"生成エンジンが起動中に終了しました(終了コード {code})\n{tail}")
            self._reset()
            # 送っていない要求が残っていれば、1 回だけ起動し直す
            if self._queue and not self._restarted:
                self._restarted = True
                self.start(engine=True)

        def _reset(self) -> None:
            self._timer.stop()
            self._quiet.stop()
            if self.proc is not None:
                self.proc.deleteLater()
            self.proc = None
            self._current = None
            self._set_state("stopped")
