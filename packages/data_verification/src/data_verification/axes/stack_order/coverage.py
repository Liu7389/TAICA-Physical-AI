"""Episodes per required start layout (verify) and the start layouts of rollout runs (compare)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from rdflib import RDF, Graph, Literal, URIRef

from ...graph import CP, index_literal
from ...verifier import AxisCheck, AxisComparison, Finding, ReportTable, rate
from .facts import layout_of


@dataclass
class LayoutRow:
    iri: URIRef
    arrangement: str
    needed: int
    episodes: int
    runs: int = 0
    successes: int = 0

    @property
    def seen(self) -> bool:
        return self.episodes >= self.needed


@dataclass
class Tower:
    iri: URIRef
    order: list[str]
    layouts: list[LayoutRow]


def towers(graph: Graph, dataset: URIRef) -> list[Tower]:
    """The stack order requirements of ``dataset`` with the episodes of each start layout."""
    counts = Counter(str(graph.value(e, CP.startLayout)) for e in graph.objects(dataset, CP.hasEpisode))
    result = []
    for axis in graph.objects(dataset, CP.hasGeneralizationAxis):
        for req in graph.objects(axis, CP.hasRequirement):
            if (req, RDF.type, CP.StackOrderRequirement) not in graph:
                continue
            levels = sorted(
                (int(graph.value(level, CP.levelIndex)), str(graph.value(graph.value(level, CP.hasTaskObject), CP.name)))
                for level in graph.objects(req, CP.hasStackLevel)
            )
            needed = int(graph.value(req, CP.minEpisodesPerLayout))
            layouts = []
            for node in graph.objects(req, CP.hasStartLayout):
                arrangement = " ".join(str(graph.value(node, CP.arrangement)).split())
                layouts.append(LayoutRow(node, arrangement, needed, counts[arrangement]))
            result.append(Tower(req, [name for _, name in levels], sorted(layouts, key=lambda r: r.arrangement)))
    return sorted(result, key=lambda t: str(t.iri))


def level_names(graph: Graph, dataset: URIRef) -> set[str]:
    return {name for tower in towers(graph, dataset) for name in tower.order}


@dataclass
class StackOrderCheck(AxisCheck):
    towers: list[Tower] = field(default_factory=list)
    complete: int = 0
    episodes: int = 0

    def lines(self) -> list[str]:
        lines = []
        for tower in self.towers:
            lines.append(f"[stack order] {' < '.join(tower.order)} (bottom to top): built by {self.complete}/{self.episodes} episodes")
            for row in tower.layouts:
                lines.append(f"  start layout '{row.arrangement}': {row.episodes} / {row.needed}  " + ("seen" if row.seen else "unseen"))
            lines.append("")
        return lines

    def tables(self) -> list[ReportTable]:
        return [
            ReportTable(
                f"Stack Order: {' < '.join(tower.order)} (bottom to top)",
                ["Start layout (left to right)", "Episodes", "Needed", "Status"],
                [[r.arrangement, str(r.episodes), str(r.needed), "seen" if r.seen else "unseen"] for r in tower.layouts],
                [f"tower built by {self.complete}/{self.episodes} episodes"],
            )
            for tower in self.towers
        ]


def check_layouts(graph: Graph, dataset: URIRef, axis: str) -> StackOrderCheck:
    result = StackOrderCheck(axis, towers=towers(graph, dataset))
    episodes = list(graph.objects(dataset, CP.hasEpisode))
    result.episodes = len(episodes)
    for tower in result.towers:
        pairs = set(zip(tower.order[1:], tower.order))
        result.complete = sum(
            pairs <= {(str(graph.value(r, CP.upperObject)), str(graph.value(r, CP.lowerObject))) for r in graph.objects(e, CP.hasStackRelation)}
            for e in episodes
        )
        for row in tower.layouts:
            result.derived.add((row.iri, CP.episodeCount, index_literal(row.episodes)))
            if not row.seen:
                message = f"Start layout '{row.arrangement}' has {row.episodes} episode(s); needs at least {row.needed}"
                result.findings.append(Finding("Violation", message, [str(row.iri)], axis))
    return result


@dataclass
class StackOrderComparison(AxisComparison):
    towers: list[Tower] = field(default_factory=list)

    def lines(self) -> list[str]:
        lines = []
        for tower in self.towers:
            lines.append("[stack order] per start layout: dataset episodes / needed, rollout successes / runs")
            for row in tower.layouts:
                state = "seen" if row.seen else "unseen"
                lines.append(f"  '{row.arrangement}': {row.episodes} / {row.needed} {state}, {rate(row.successes, row.runs)}")
            lines.append("")
        return lines


def compare_layouts(graph: Graph, rollout: URIRef, dataset: URIRef, comparison: URIRef, axis: str) -> StackOrderComparison:
    result = StackOrderComparison(axis, {}, towers=towers(graph, dataset))
    for run in graph.objects(rollout, CP.hasRun):
        status = str(graph.value(run, CP.status))
        if status == "aborted":
            continue
        index = int(graph.value(run, CP["index"]))
        positions = {
            str(graph.value(obj, CP.name)): (float(graph.value(graph.value(obj, CP.hasPosition), CP.positionX)),)
            for obj in graph.objects(run, CP.hasTaskObject)
        }
        layout = layout_of(positions)
        result.run_covered[index] = True
        for tower in result.towers:
            row = next((r for r in tower.layouts if r.arrangement == layout), None)
            covered = row is not None and row.seen
            if row is not None:
                row.runs += 1
                row.successes += status == "succeeded"
            else:
                result.findings.append(Finding("Warning", f"A run starts in layout '{layout}', which the spec does not list", [str(run)], axis))
            result.run_covered[index] &= covered
            placement = URIRef(f"{comparison}/layout/{index}")
            result.derived.add((comparison, CP.hasPlacement, placement))
            result.derived.add((placement, RDF.type, CP.LayoutPlacement))
            result.derived.add((placement, CP.ofRun, run))
            result.derived.add((placement, CP.ofRequirement, tower.iri))
            result.derived.add((placement, CP.covered, Literal(covered)))
    return result
