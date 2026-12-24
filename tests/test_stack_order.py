"""Stack Order axis through the store, on synthetic LeRobot v3 layouts (no simulator)."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from data_verification import compare_store, format_check, format_comparison, ingest_dataset, verify_store
from data_verification.rollout_log import OBJECT_POSITION_FACTOR, ROLLOUT_LOG_VERSION

ROOT = Path(__file__).resolve().parents[1]
SPEC = (ROOT / "specs/three_cup_stacking/stack_order.ttl").read_text().replace('"TODO"', "1")
CUPS = ("pink_cup", "blue_cup", "green_cup")
FLOOR = 0.969
LEVEL = 0.096


def demo(left: str = "blue_cup", tower=CUPS, settle=(2, 4), frames: int = 6) -> list[dict[str, list[float]]]:
    """Positions per frame: ``tower[1]`` jumps onto ``tower[0]`` at ``settle[0]``, ``tower[2]`` onto it at ``settle[1]``."""
    right = "green_cup" if left == "blue_cup" else "blue_cup"
    start = {left: [8.78, 6.46, FLOOR], "pink_cup": [9.0, 6.42, FLOOR], right: [9.22, 6.46, FLOOR]}
    base = start[tower[0]]
    rows = []
    for frame in range(frames):
        row = {name: list(p) for name, p in start.items()}
        for level, at in enumerate(settle, 1):
            if at is not None and frame >= at:
                row[tower[level]] = [base[0], base[1], FLOOR + level * LEVEL]
        rows.append(row)
    return rows


def check(tmp_path: Path, demos, spec: str = SPEC):
    root = tmp_path / "ds"
    features = {f"object_position.{n}": {"dtype": "float32", "shape": [3], "names": ["x", "y", "z"]} for n in CUPS}
    (root / "meta").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    (root / "meta/info.json").write_text(json.dumps({"codebase_version": "v3.0", "fps": 60, "features": features}))
    columns: dict[str, list] = {"episode_index": [], "frame_index": [], **{k: [] for k in features}}
    for i, rows in enumerate(demos):
        for f, row in enumerate(rows):
            columns["episode_index"].append(i)
            columns["frame_index"].append(f)
            for name in CUPS:
                columns[f"object_position.{name}"].append(row[name])
    pq.write_table(pa.table(columns), root / "data/chunk-000/file-000.parquet")
    store, _ = ingest_dataset(root, tmp_path / "stores")
    path = tmp_path / "stack_order.ttl"
    path.write_text(spec)
    (report,) = verify_store(store, [path]).checks
    return store, path, report


def messages(report) -> list[str]:
    return report.errors + [f.message for f in report.violations]


def test_correct_towers_from_both_layouts_pass(tmp_path: Path) -> None:
    _, _, report = check(tmp_path, [demo("blue_cup"), demo("green_cup")])
    assert report.passed, messages(report)
    assert "built by 2/2 episodes" in format_check(report)


def test_exchanged_cups_are_a_violation(tmp_path: Path) -> None:
    _, _, report = check(tmp_path, [demo("blue_cup"), demo("green_cup", tower=("pink_cup", "green_cup", "blue_cup"))])
    text = messages(report)
    assert "Episode 1 does not end with 'blue_cup' on 'pink_cup'" in text
    assert "Episode 1 ends with 'green_cup' on 'pink_cup', which is not part of the required order" in text
    assert not any("Episode 0" in m for m in text)


def test_unfinished_tower_is_a_violation(tmp_path: Path) -> None:
    _, _, report = check(tmp_path, [demo("blue_cup"), demo("green_cup", settle=(2, None))])
    assert messages(report) == ["Episode 1 does not end with 'green_cup' on 'blue_cup'"]


def test_top_settling_before_the_middle_is_a_violation(tmp_path: Path) -> None:
    _, _, report = check(tmp_path, [demo("blue_cup"), demo("green_cup", settle=(3, 3))])
    (message,) = messages(report)
    assert message.startswith("Episode 1: 'green_cup' settled at frame 3, not after 'blue_cup' at frame 3")


def test_missing_start_layout_is_a_violation(tmp_path: Path) -> None:
    _, _, report = check(tmp_path, [demo("blue_cup"), demo("blue_cup")])
    assert messages(report) == ["Start layout 'green_cup pink_cup blue_cup' has 0 episode(s); needs at least 1"]


def test_level_gap_and_todo_are_reported(tmp_path: Path) -> None:
    _, _, report = check(tmp_path, [demo("blue_cup"), demo("green_cup")], SPEC.replace("cp:levelIndex 2", "cp:levelIndex 3"))
    assert any("Level 3 has no level below it" in m for m in messages(report))
    _, _, report = check(tmp_path / "b", [demo()], (ROOT / "specs/three_cup_stacking/stack_order.ttl").read_text())
    assert report.errors[0].startswith("Spec still has TODO values")


def test_rollout_runs_are_split_by_start_layout(tmp_path: Path) -> None:
    store, spec, _ = check(tmp_path, [demo("blue_cup")])
    log = tmp_path / "run.jsonl"
    lines = [{"type": "header", "version": ROLLOUT_LOG_VERSION, "eval_file": "eval/x.py", "eval_sha256": "0" * 64, "seed": 1}]
    for i, (left, status) in enumerate([("blue_cup", "succeeded"), ("green_cup", "failed")]):
        lines.append({"type": "episode", "episode": i, "status": status, "factors": {OBJECT_POSITION_FACTOR: demo(left)[0]}})
    log.write_text("".join(json.dumps(line) + "\n" for line in lines))
    (result,) = compare_store(store, [spec], [log]).comparisons
    assert result.passed, result.errors
    assert result.inside_runs == [0]
    assert "'green_cup pink_cup blue_cup': 0 / 1 unseen, 0/1" in format_comparison(result)


def test_filled_specs_have_no_spec_errors() -> None:
    from rdflib import Graph

    from data_verification import registry

    for path in (ROOT / "eval/specs/three_cup_stacking").glob("*.ttl"):
        spec = Graph().parse(path, format="turtle")
        verifier = registry.verifier_named(path.stem)
        assert any(spec.subjects(None, verifier.axis_class))
        assert verifier.spec_errors(spec) == []
