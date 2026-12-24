"""Stack relations and start layouts of a dataset's episodes, from its ``object_position.<name>`` columns."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from ...dataset import OBJECT_POSITION_KEY_PREFIX

# Same limits as the success check, simulator/tasks/three_cup_stacking/mdp.py.
XY_TOLERANCE = 0.02
Z_RANGE = (0.08, 0.105)


@dataclass
class StackFacts:
    layout: str
    relations: list[tuple[str, str, int]] = field(default_factory=list)
    """(upper, lower, first frame from which upper stayed on lower until the end)."""


def layout_of(positions: dict[str, tuple[float, ...]]) -> str:
    """Object names in order of increasing x, separated by spaces."""
    return " ".join(sorted(positions, key=lambda name: positions[name][0]))


def settled_frame(upper: np.ndarray, lower: np.ndarray) -> int | None:
    """Row from which ``upper`` stayed on ``lower`` to the last row, or None when it is not on it at the end."""
    offset = upper - lower
    on = (np.abs(offset[:, :2]) <= XY_TOLERANCE).all(axis=1) & (offset[:, 2] >= Z_RANGE[0]) & (offset[:, 2] <= Z_RANGE[1])
    if not len(on) or not on[-1]:
        return None
    off = np.flatnonzero(~on)
    return int(off[-1]) + 1 if len(off) else 0


def read_stack_facts(root: Path) -> dict[int, StackFacts]:
    """Episode index -> facts. Reads every frame's object positions; no videos."""
    chunks: dict[int, list[tuple[np.ndarray, dict[str, np.ndarray]]]] = {}
    for shard in sorted((Path(root) / "data").glob("**/*.parquet")):
        keys = [k for k in pq.read_schema(shard).names if k.startswith(OBJECT_POSITION_KEY_PREFIX)]
        table = pq.read_table(shard, columns=["episode_index", "frame_index", *keys]).to_pydict()
        episodes, frames = np.array(table["episode_index"]), np.array(table["frame_index"])
        values = {k[len(OBJECT_POSITION_KEY_PREFIX) :]: np.array(table[k], dtype=np.float64) for k in keys}
        for episode in np.unique(episodes):
            rows = episodes == episode
            chunks.setdefault(int(episode), []).append((frames[rows], {n: v[rows] for n, v in values.items()}))

    result = {}
    for episode, parts in sorted(chunks.items()):
        frames = np.concatenate([f for f, _ in parts])
        order = np.argsort(frames)
        tracks = {n: np.concatenate([v[n] for _, v in parts])[order] for n in parts[0][1]}
        facts = StackFacts(layout_of({n: t[0] for n, t in tracks.items()}))
        for upper in sorted(tracks):
            for lower in sorted(tracks):
                row = settled_frame(tracks[upper], tracks[lower]) if upper != lower else None
                if row is not None:
                    facts.relations.append((upper, lower, int(frames[order][row])))
        result[episode] = facts
    return result
