from dataclasses import dataclass
from itertools import chain, pairwise


@dataclass(frozen=True)
class Instance:
    name: str
    demands: tuple[int, ...]
    distances: tuple[tuple[int, ...], ...]
    capacity: int
    route_count: int | None

    @property
    def customers(self):
        return range(1, len(self.demands))


def route_cost(instance, route):
    return sum(instance.distances[a][b] for a, b in pairwise([0, *route, 0]))


def solution_cost(instance, routes):
    """Return the cost of a feasible solution, or None."""
    if not all(routes):
        return None
    if instance.route_count is not None and len(routes) != instance.route_count:
        return None
    if sorted(chain.from_iterable(routes)) != list(instance.customers):
        return None
    if any(sum(instance.demands[i] for i in route) > instance.capacity for route in routes):
        return None
    return sum(route_cost(instance, route) for route in routes)


@dataclass
class SearchResult:
    routes: list[list[int]] | None
    steps: int
