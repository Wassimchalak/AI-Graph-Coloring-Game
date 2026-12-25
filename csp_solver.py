from __future__ import annotations

from time import perf_counter

from dataclasses import dataclass, asdict

from typing import Dict, Hashable, List, Optional, Tuple

import networkx as nx


@dataclass
class SolverMetrics:

    assignments: int = 0

    backtracks: int = 0

    recursive_calls: int = 0

    time_ms: float = 0.0

    solved: bool = False

    aborted: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


class GraphColoringCSPSolver:

    def __init__(self) -> None:
        self.graph: Optional[nx.Graph] = None
        self.num_colors: int = 0
        self.metrics = SolverMetrics()

    def solve(
        self,
        graph: nx.Graph,
        num_colors: int,
        initial_assignment: Optional[Dict[Hashable, int]] = None,
        max_assignments: Optional[int] = None,
        time_limit_ms: Optional[float] = None,
    ) -> Tuple[Optional[Dict[Hashable, int]], SolverMetrics]:

        if num_colors < 1:
            raise ValueError("num_colors must be at least 1")

        self.graph = graph
        self.num_colors = num_colors

        self.metrics = SolverMetrics()

        self._max_assignments = max_assignments
        self._deadline = (
            perf_counter() + (time_limit_ms / 1000.0)
            if time_limit_ms is not None
            else None
        )

        domains: Dict[Hashable, List[int]] = {
            vertex: list(range(num_colors)) for vertex in graph.nodes()
        }

        assignment: Dict[Hashable, int] = dict(initial_assignment or {})

        if assignment:
            if not self._prepare_initial_assignment(assignment, domains):
                self.metrics.solved = False
                return None, self.metrics

        start_time = perf_counter()

        solution = self._backtrack(assignment, domains)

        self.metrics.time_ms = (perf_counter() - start_time) * 1000.0

        self.metrics.solved = solution is not None

        return solution, self.metrics

    def _prepare_initial_assignment(
        self,
        assignment: Dict[Hashable, int],
        domains: Dict[Hashable, List[int]],
    ) -> bool:

        assert self.graph is not None

        for vertex, color in assignment.items():
            if vertex not in self.graph:
                return False

            if color < 0 or color >= self.num_colors:
                return False

            domains[vertex] = [color]

        for u, v in self.graph.edges():
            if u in assignment and v in assignment:
                if assignment[u] == assignment[v]:
                    return False

        for vertex, color in assignment.items():
            if not self._forward_check(vertex, color, assignment, domains):
                return False

        return True

    def _backtrack(
        self,
        assignment: Dict[Hashable, int],
        domains: Dict[Hashable, List[int]],
    ) -> Optional[Dict[Hashable, int]]:

        if self._limit_reached():
            self.metrics.aborted = True
            return None

        self.metrics.recursive_calls += 1

        if len(assignment) == len(self.graph):
            return dict(assignment)

        vertex = self._select_unassigned_variable(assignment, domains)

        ordered_colors = self._order_domain_values(vertex, assignment, domains)

        for color in ordered_colors:
            if self._limit_reached():
                self.metrics.aborted = True
                return None

            self.metrics.assignments += 1

            if not self._is_consistent(vertex, color, assignment):
                continue

            assignment[vertex] = color

            next_domains = {
                node: list(values) for node, values in domains.items()
            }

            next_domains[vertex] = [color]

            still_possible = self._forward_check(
                vertex,
                color,
                assignment,
                next_domains,
            )

            if still_possible:
                result = self._backtrack(assignment, next_domains)

                if result is not None:
                    return result

            assignment.pop(vertex, None)

            self.metrics.backtracks += 1

        return None


    def _limit_reached(self) -> bool:

        if self._max_assignments is not None:
            if self.metrics.assignments >= self._max_assignments:
                return True

        if self._deadline is not None and perf_counter() >= self._deadline:
            return True

        return False

    def _select_unassigned_variable(
        self,
        assignment: Dict[Hashable, int],
        domains: Dict[Hashable, List[int]],
    ) -> Hashable:

        assert self.graph is not None

        unassigned = [
            vertex for vertex in self.graph.nodes() if vertex not in assignment
        ]

        smallest_domain = min(len(domains[v]) for v in unassigned)

        mrv_candidates = [
            v for v in unassigned if len(domains[v]) == smallest_domain
        ]

        def unassigned_degree(vertex: Hashable) -> int:
            return sum(
                1
                for neighbor in self.graph.neighbors(vertex)
                if neighbor not in assignment
            )

        return max(mrv_candidates, key=unassigned_degree)

    def _order_domain_values(
        self,
        vertex: Hashable,
        assignment: Dict[Hashable, int],
        domains: Dict[Hashable, List[int]],
    ) -> List[int]:

        assert self.graph is not None

        def eliminated_neighbor_values(color: int) -> int:
            eliminated = 0

            for neighbor in self.graph.neighbors(vertex):
                if neighbor in assignment:
                    continue

                if color in domains[neighbor]:
                    eliminated += 1

            return eliminated

        return sorted(domains[vertex], key=eliminated_neighbor_values)

    def _is_consistent(
        self,
        vertex: Hashable,
        color: int,
        assignment: Dict[Hashable, int],
    ) -> bool:

        assert self.graph is not None

        return all(
            assignment.get(neighbor) != color
            for neighbor in self.graph.neighbors(vertex)
        )

    def _forward_check(
        self,
        vertex: Hashable,
        color: int,
        assignment: Dict[Hashable, int],
        domains: Dict[Hashable, List[int]],
    ) -> bool:

        assert self.graph is not None

        for neighbor in self.graph.neighbors(vertex):
            if neighbor in assignment:
                continue

            if color in domains[neighbor]:
                domains[neighbor].remove(color)

            if len(domains[neighbor]) == 0:
                return False

        return True


def validate_coloring(
    graph: nx.Graph,
    assignment: Dict[Hashable, int],
    num_colors: int,
) -> Tuple[bool, str]:

    if len(assignment) != graph.number_of_nodes():
        missing = [v for v in graph.nodes() if v not in assignment]
        return False, f"Please color every vertex. Missing: {missing}"

    for vertex, color in assignment.items():
        if color < 0 or color >= num_colors:
            return False, f"Vertex {vertex} has an invalid color."

    for u, v in graph.edges():
        if assignment[u] == assignment[v]:
            return (
                False,
                f"Incorrect: adjacent vertices {u} and {v} have the same color.",
            )

    return True, "Correct! This is a valid graph coloring."
