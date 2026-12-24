"""Stack Order axis (three-cup stacking): does every demonstration build the required tower, bottom to top, from balanced start layouts?

Files:
  ontology.ttl  StackOrderAxis, its requirement, stack levels, start layouts, stack relations
  shapes.ttl    SHACL rules on the dataset (tower complete, no wrong pair, built bottom to top, spec well-formed)
  facts.py      stack relations and start layouts read from the recorded object positions (ingest)
  coverage.py   episodes per start layout (verify) and the layouts of rollout runs (compare)
"""

from __future__ import annotations

from pathlib import Path

from rdflib import RDF, Graph, Literal, URIRef

from ...graph import CP, index_literal
from ...spec_template import number, todo_fields, value_type_errors
from ...verifier import AxisCheck, AxisComparison, Verifier
from .coverage import check_layouts, compare_layouts, level_names
from .facts import read_stack_facts


class StackOrderVerifier(Verifier):
    name = "stack_order"
    axis_class = CP.StackOrderAxis
    package = __name__

    def ingest_dataset(self, root: Path, graph: Graph, dataset: URIRef) -> list[str]:
        for index, facts in read_stack_facts(root).items():
            episode = URIRef(f"{dataset}/episode/{index}")
            graph.add((episode, CP.startLayout, Literal(facts.layout)))
            for upper, lower, frame in facts.relations:
                node = URIRef(f"{episode}/stack/{upper}/{lower}")
                graph.add((episode, CP.hasStackRelation, node))
                graph.add((node, RDF.type, CP.StackRelation))
                graph.add((node, CP.upperObject, Literal(upper)))
                graph.add((node, CP.lowerObject, Literal(lower)))
                graph.add((node, CP.settledFrame, index_literal(frame)))
        return []

    def spec_errors(self, spec: Graph) -> list[str]:
        if not any(spec.subjects(None, CP.StackOrderAxis)):
            return []

        def label(node):
            return spec.value(node, CP.arrangement) or str(node).rsplit("#", 1)[-1]

        todo = todo_fields(spec, label)
        if todo:
            return ["Spec still has TODO values: " + ", ".join(todo)]
        errors = value_type_errors(spec, [], [CP.levelIndex, CP.minEpisodesPerLayout], label)
        for req in spec.subjects(None, CP.StackOrderRequirement):
            minimum = number(spec, req, CP.minEpisodesPerLayout)
            if not errors and minimum is not None and minimum < 1:
                errors.append(f"{label(req)}: minEpisodesPerLayout must be at least 1, got {minimum:g}")
        if not errors and not any(spec.subjects(None, CP.StackOrderRequirement)):
            errors.append("Spec declares no cp:StackOrderRequirement; nothing to check")
        return errors

    def dataset_errors(self, graph: Graph, dataset: URIRef) -> list[str]:
        recorded = {str(n) for n in graph.objects(dataset, CP.recordedObject)}
        return [
            f"Dataset has no 'object_position.{name}' column, which the required tower needs"
            for name in sorted(level_names(graph, dataset) - recorded)
        ]

    def check(self, graph: Graph, dataset: URIRef) -> AxisCheck:
        return check_layouts(graph, dataset, self.name)

    def compare(self, graph: Graph, rollout: URIRef, dataset: URIRef, comparison: URIRef) -> AxisComparison:
        return compare_layouts(graph, rollout, dataset, comparison, self.name)
