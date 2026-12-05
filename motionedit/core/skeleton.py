"""骨格(モデル階層と休止姿勢)。設計書 §4.1。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class Skeleton:
    names: tuple[str, ...]          # 全 Model。親が必ず先に来る順
    kinds: tuple[str, ...]          # 'LimbNode' | 'Null' | 'Mesh' | ...
    model_ids: tuple[int, ...]
    parents: np.ndarray             # int[B]。シーン直下は -1
    rest_t: np.ndarray              # float64[B,3]
    rest_r: np.ndarray              # float64[B,3](度)
    rest_s: np.ndarray              # float64[B,3]
    rot_order: tuple[str, ...]      # 'XYZ' など。RotationActive が偽なら 'XYZ'
    pre_q: np.ndarray               # float64[B,4]  PreRotation(w,x,y,z)
    post_q: np.ndarray              # float64[B,4]  PostRotation
    has_pivot: np.ndarray           # bool[B]
    inherit_type: tuple[int, ...]
    up_axis: int = 1
    up_sign: int = 1
    front_axis: int = 2
    front_sign: int = 1
    coord_axis: int = 0
    coord_sign: int = 1
    unit_scale: float = 1.0

    @property
    def n_bones(self) -> int:
        return len(self.names)

    def index(self, name: str) -> int:
        return self.names.index(name)

    def index_map(self) -> dict[str, int]:
        return {n: i for i, n in enumerate(self.names)}

    def limb_indices(self) -> list[int]:
        return [i for i, k in enumerate(self.kinds) if k == "LimbNode"]

    def up_vector(self) -> np.ndarray:
        u = np.zeros(3)
        u[self.up_axis] = 1.0 if self.up_sign >= 0 else -1.0
        return u

    def ancestors(self, b: int) -> list[int]:
        out = []
        p = int(self.parents[b])
        while p >= 0:
            out.append(p)
            p = int(self.parents[p])
        return out

    def children_of(self, b: int) -> list[int]:
        return [i for i, p in enumerate(self.parents) if p == b]
