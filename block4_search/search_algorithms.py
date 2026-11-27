"""
Block 4: Search & Intelligent Resource Allocation — UCS and A* Algorithms.

Provides `ResourceAllocator.solve(env, reqs, algo)` (Integration Point 4).
"""

from __future__ import annotations

import heapq
import time
from typing import Dict, List, Tuple

from block4_search.problem_formulation import (
    AllocationState,
    ResourceAllocationProblem,
)
from shared.constants import ALGO_ASTAR, ALGO_UCS
from shared.schemas import EnvironmentState, PatientRequirement, SearchOutput


def _run_best_first_search(
    problem: ResourceAllocationProblem,
    use_heuristic: bool,
    algorithm_name: str,
) -> SearchOutput:
    """
    Unified priority-queue search engine:
      - use_heuristic=False -> Uniform Cost Search (UCS): priority = g(n)
      - use_heuristic=True  -> A* Search:                 priority = g(n) + h(n)
    """
    t0 = time.perf_counter()
    start = problem.initial_state
    h0 = problem.heuristic(start) if use_heuristic else 0.0

    # Heap entries: (f_score, g_score, tie_breaker, state)
    counter = 0
    frontier: List[Tuple[float, float, int, AllocationState]] = [
        (h0, 0.0, counter, start)
    ]
    best_g: Dict[AllocationState, float] = {start: 0.0}
    explored_states = 0

    while frontier:
        f_val, g_val, _, current = heapq.heappop(frontier)

        # Skip stale queue entries superseded by a strictly cheaper path
        if g_val > best_g.get(current, float("inf")):
            continue

        explored_states += 1

        if problem.is_goal(current):
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            allocs = current.to_allocations_dict()
            n_assigned = sum(1 for a in allocs.values() if not a.deferred)
            n_deferred = sum(1 for a in allocs.values() if a.deferred)
            return SearchOutput(
                algorithm_name=algorithm_name,
                allocations=allocs,
                total_cost=round(g_val, 4),
                explored_states=explored_states,
                execution_time_ms=round(elapsed_ms, 3),
                success=True,
                message=(
                    f"{algorithm_name} found optimal allocation "
                    f"({n_assigned} assigned, {n_deferred} deferred, cost={g_val:.1f})."
                ),
            )

        for action in problem.get_actions(current):
            next_state = problem.transition(current, action)
            new_g = g_val + problem.step_cost(current, action)

            if new_g < best_g.get(next_state, float("inf")):
                best_g[next_state] = new_g
                h_val = problem.heuristic(next_state) if use_heuristic else 0.0
                counter += 1
                heapq.heappush(frontier, (new_g + h_val, new_g, counter, next_state))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return SearchOutput(
        algorithm_name=algorithm_name,
        allocations={},
        total_cost=float("inf"),
        explored_states=explored_states,
        execution_time_ms=round(elapsed_ms, 3),
        success=False,
        message=f"{algorithm_name} failed to find a feasible allocation.",
    )


class ResourceAllocator:
    """Facade exposing UCS and A* for ER resource allocation."""

    @staticmethod
    def solve(
        env: EnvironmentState,
        reqs: Dict[str, PatientRequirement],
        algo: str = ALGO_ASTAR,
    ) -> SearchOutput:
        """
        Integration Point 4 (KB -> Search -> Plan):
        Solve the ER resource-allocation problem using `ALGO_UCS` ("UCS") or `ALGO_ASTAR` ("A*").
        """
        normalized = algo.strip().upper()
        problem = ResourceAllocationProblem(env=env, requirements=reqs)

        if normalized == ALGO_UCS.upper():
            return _run_best_first_search(
                problem=problem, use_heuristic=False, algorithm_name=ALGO_UCS
            )
        if normalized in {ALGO_ASTAR.upper(), "ASTAR"}:
            return _run_best_first_search(
                problem=problem, use_heuristic=True, algorithm_name=ALGO_ASTAR
            )
        raise ValueError(
            f"Unsupported search algorithm '{algo}'. Expected '{ALGO_UCS}' or '{ALGO_ASTAR}'."
        )
