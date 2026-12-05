"""すき間の生成の入力と結果(docs/design_timeline.md §7.5)。Qt にも MotionBricks にも依存しない。

生成は決定的(同じプラン・同じ入力なら同じ出力)なので、結果は「入力 → 出力」の表として持つ。
有効かどうかは保存内容ではなく、今の入力と照合して決める(find)。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, field

import numpy as np

KEY_PREFIX = b"ME-GAP-1"
POS_TOL = 1e-5            # m
QUAT_TOL = 1e-9           # 1 − |内積|
VARIATION_STEP_DEG = 30.0
MAX_VARIATION = 11


def tokens_for_gap(gap: int) -> int:
    """すき間 G フレーム → トークン数 K(G = 4K − 8)。"""
    if gap % 4 != 0 or not (16 <= gap <= 56):
        raise ValueError(f"すき間の長さ {gap} は 16〜56 の 4 刻みにしてください")
    return (gap + 8) // 4


def frames_for_tokens(k: int) -> int:
    """トークン数 K → 有効フレーム V = 4K − 6(両端を含む)。"""
    return 4 * int(k) - 6


def heading_for_variation(v: int) -> tuple[float, float]:
    if v == 0:
        return (1.0, 0.0)
    a = math.radians(VARIATION_STEP_DEG * v)
    return (round(math.cos(a), 12), round(math.sin(a), 12))


@dataclass(frozen=True, eq=False)
class GapRequest:
    context: np.ndarray            # float32[4,J,7]  それまでの結果の最後の 4 フレーム(SOMA のローカル姿勢)
    target: np.ndarray             # float32[kT,J,7] 置いた後の B の最初の kT フレーム
    tokens: int
    heading: tuple[float, float]
    model: str
    names: tuple[str, ...]
    key: str = ""

    @classmethod
    def make(cls, context, target, tokens: int, heading, model: str, names) -> "GapRequest":
        c = np.ascontiguousarray(context, dtype=np.float32)
        t = np.ascontiguousarray(target, dtype=np.float32)
        hd = (float(heading[0]), float(heading[1]))
        return cls(c, t, int(tokens), hd, str(model), tuple(names), request_key(c, t, int(tokens), hd, str(model)))

    @property
    def frames(self) -> int:
        return frames_for_tokens(self.tokens)

    def save_npz(self, path: str) -> None:
        np.savez(path, context=self.context, target=self.target, tokens=np.int32(self.tokens),
                 heading=np.array(self.heading, dtype=np.float32), names=np.array(self.names))


def request_key(context: np.ndarray, target: np.ndarray, tokens: int, heading, model: str) -> str:
    h = hashlib.sha1()
    h.update(KEY_PREFIX)
    h.update(b"|" + model.encode("utf-8"))
    h.update(b"|%d" % tokens)
    h.update(("|%.6f,%.6f" % (heading[0], heading[1])).encode("ascii"))
    h.update(b"|" + np.round(np.asarray(context, np.float64), 6).astype(np.float64).tobytes())
    h.update(b"|" + np.round(np.asarray(target, np.float64), 6).astype(np.float64).tobytes())
    return h.hexdigest()


def same_poses(a: np.ndarray, b: np.ndarray) -> bool:
    """位置の差 POS_TOL 以内、クォータニオンの内積の絶対値 ≥ 1 − QUAT_TOL。"""
    if a.shape != b.shape:
        return False
    if np.abs(a[..., :3].astype(np.float64) - b[..., :3]).max(initial=0.0) > POS_TOL:
        return False
    qa = a[..., 3:].astype(np.float64)
    qb = b[..., 3:].astype(np.float64)
    qa /= np.linalg.norm(qa, axis=-1, keepdims=True)
    qb /= np.linalg.norm(qb, axis=-1, keepdims=True)
    dots = np.abs((qa * qb).sum(-1))
    return bool(dots.min(initial=1.0) >= 1.0 - QUAT_TOL)


@dataclass(eq=False)
class GenResult:
    request: GapRequest
    poses: np.ndarray              # float32[V,J,7]  両端を含む生成結果そのもの
    foot_contacts: np.ndarray      # float32[V,4]
    meta: dict = field(default_factory=dict)

    def save_npz(self, path: str) -> None:
        tmp = path + ".tmp.npz"
        r = self.request
        np.savez(tmp, poses=self.poses, foot_contacts=self.foot_contacts, context=r.context, target=r.target,
                 tokens=np.int32(r.tokens), heading=np.array(r.heading, dtype=np.float64),
                 model=np.array(r.model), names=np.array(r.names),
                 meta=np.array(json.dumps(self.meta, ensure_ascii=False)))
        os.replace(tmp, path)

    @classmethod
    def load_npz(cls, path: str) -> "GenResult":
        with np.load(path, allow_pickle=False) as d:
            req = GapRequest.make(d["context"], d["target"], int(d["tokens"]), tuple(d["heading"]),
                                  str(d["model"]), [str(n) for n in d["names"]])
            meta = json.loads(str(d["meta"])) if "meta" in d.files else {}
            return cls(req, np.asarray(d["poses"], np.float32), np.asarray(d["foot_contacts"], np.float32), meta)


class GenStore:
    """生成結果の表。消さない(元に戻して入力が前と同じになれば、前の結果がまた有効になる)。"""

    def __init__(self):
        self._by_key: dict[str, GenResult] = {}

    def __len__(self) -> int:
        return len(self._by_key)

    def put(self, res: GenResult) -> None:
        self._by_key[res.request.key] = res

    def remove(self, key: str) -> None:
        self._by_key.pop(key, None)

    def results(self) -> list[GenResult]:
        return list(self._by_key.values())

    def find(self, req: GapRequest) -> GenResult | None:
        hit = self._by_key.get(req.key)
        if hit is not None:
            return hit
        for res in self._by_key.values():
            q = res.request
            if (q.tokens == req.tokens and q.model == req.model and q.names == req.names
                    and abs(q.heading[0] - req.heading[0]) < 1e-9 and abs(q.heading[1] - req.heading[1]) < 1e-9
                    and same_poses(q.context, req.context) and same_poses(q.target, req.target)):
                return res
        return None

    def clear(self) -> None:
        self._by_key.clear()
