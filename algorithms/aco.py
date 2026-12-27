"""Ant System for CVRP with capacity-aware route construction."""
from itertools import pairwise
from random import Random
from time import perf_counter

from cvrp import SearchResult, solution_cost


def _distance_penalties(instance, beta):
    return [[max(1, distance) ** beta for distance in row]
            for row in instance.distances]


def construct(instance, pheromone, rng, alpha, beta, *, distance_penalties=None):
    if distance_penalties is None:
        distance_penalties = _distance_penalties(instance, beta)
    unvisited = list(instance.customers)
    routes = []
    demands = instance.demands
    capacity = instance.capacity
    fixed_count = instance.route_count
    free_routes = fixed_count is None
    max_routes = len(unvisited) if free_routes else fixed_count
    for index in range(max_routes):
        if free_routes and not unvisited:
            break
        route = []
        load = 0
        current = 0
        remaining_routes = 0 if free_routes else max_routes - index - 1
        while len(unvisited) > remaining_routes:
            candidates = [
                i for i in unvisited if load + demands[i] <= capacity
            ]
            if free_routes and route:
                candidates.append(0)
            if not candidates:
                break
            trail = pheromone[current]
            penalties = distance_penalties[current]
            weights = [trail[i] ** alpha / penalties[i] for i in candidates]
            current = rng.choices(candidates, weights=weights, k=1)[0]
            if current == 0:
                break
            route.append(current)
            unvisited.remove(current)
            load += demands[current]
        if free_routes and not route:
            break
        routes.append(route)
    return routes


def _two_opt(route, distances):
    """Apply the first improving reversal and return its cost reduction."""
    for left in range(len(route) - 1):
        before = route[left - 1] if left else 0
        first = route[left]
        for right in range(left + 1, len(route)):
            last = route[right]
            after = route[right + 1] if right + 1 < len(route) else 0
            reduction = (
                distances[before][first] + distances[last][after]
                - distances[before][last] - distances[first][after]
            )
            if reduction > 0:
                route[left:right + 1] = reversed(route[left:right + 1])
                return reduction
    return 0


def solve(instance, *, seed, time_limit_s, modified=False, ants=30, alpha=1.0,
          beta=2.0, evaporation=0.2, on_improvement=None):
    if ants < 1 or alpha < 0 or beta < 0 or not 0 < evaporation < 1:
        raise ValueError("Invalid Ant System parameters")

    deadline = perf_counter() + time_limit_s
    rng = Random(seed)
    size = len(instance.demands)
    pheromone = [[1.0] * size for _ in range(size)]
    distance_penalties = _distance_penalties(instance, beta)
    retention = 1 - evaporation
    best_routes, best_cost = None, float("inf")
    steps = 0

    while perf_counter() < deadline:
        feasible_solutions = []
        for _ in range(ants):
            if perf_counter() >= deadline:
                return SearchResult(best_routes, steps)
            routes = construct(instance, pheromone, rng, alpha, beta,
                               distance_penalties=distance_penalties)
            cost = solution_cost(instance, routes)
            if cost is None:
                continue
            if cost < best_cost:
                best_routes, best_cost = routes, cost
                if on_improvement is not None:
                    on_improvement(steps + 1, cost)
            feasible_solutions.append((cost, routes))

        if modified and feasible_solutions and perf_counter() < deadline:
            index = min(range(len(feasible_solutions)),
                        key=lambda i: feasible_solutions[i][0])
            cost, routes = feasible_solutions[index]
            cost -= sum(_two_opt(route, instance.distances) for route in routes)
            feasible_solutions[index] = cost, routes
            if cost < best_cost:
                best_routes, best_cost = routes, cost
                if on_improvement is not None:
                    on_improvement(steps + 1, cost)

        for row in pheromone:
            for i, value in enumerate(row):
                row[i] = max(1e-12, value * retention)
        for cost, routes in feasible_solutions:
            amount = 1 / max(1, cost)
            for route in routes:
                for a, b in pairwise([0, *route, 0]):
                    pheromone[a][b] += amount
                    pheromone[b][a] += amount
        steps += 1

    return SearchResult(best_routes, steps)
