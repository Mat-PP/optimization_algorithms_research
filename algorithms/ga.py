"""Generational GA with tournament selection, order crossover and mutation."""
from math import inf
from random import Random
from time import perf_counter

from cvrp import SearchResult


def _extend_routes(instance, order, prefix_costs, costs, parents, stop):
    """Append one feasible route to each reachable prefix."""
    distances = instance.distances
    demands = instance.demands
    capacity = instance.capacity
    for start in range(stop):
        prefix_cost = prefix_costs[start]
        if prefix_cost == inf:
            continue
        load = length = previous = 0
        for end in range(start + 1, stop + 1):
            customer = order[end - 1]
            load += demands[customer]
            if load > capacity:
                break
            length += distances[previous][customer]
            cost = prefix_cost + length + distances[customer][0]
            if cost < costs[end]:
                costs[end] = cost
                parents[end] = start
            previous = customer


def split_free(instance, order):
    """Find the least-cost split without fixing the number of routes."""
    size = len(order)
    costs = [0] + [inf] * size
    parents = [None] * (size + 1)
    # Reuse the same cost table so each newly reached prefix can be extended.
    _extend_routes(instance, order, costs, costs, parents, size)
    if costs[size] == inf:
        return None, inf

    routes = []
    end = size
    while end > 0:
        start = parents[end]
        routes.append(order[start:end])
        end = start
    return routes[::-1], costs[size]


def split(instance, order):
    """Find the least-cost split of this permutation under the instance's rules."""
    if instance.route_count is None:
        return split_free(instance, order)

    size = len(order)
    count = instance.route_count
    costs = [0] + [inf] * size
    parents = []
    for routes in range(count):
        next_costs = [inf] * (size + 1)
        boundaries = [None] * (size + 1)
        stop = size - (count - routes - 1)
        _extend_routes(instance, order, costs, next_costs, boundaries, stop)
        costs = next_costs
        parents.append(boundaries)

    if not parents or costs[size] == inf:
        return None, inf

    result = []
    end = size
    for boundaries in reversed(parents):
        start = boundaries[end]
        result.append(order[start:end])
        end = start
    return result[::-1], costs[size]


def order_crossover(first, second, rng):
    left, right = sorted(rng.sample(range(len(first) + 1), 2))
    segment = first[left:right]
    taken = set(segment)
    remaining = [i for i in second[right:] + second[:right] if i not in taken]
    tail_length = len(first) - right
    return remaining[tail_length:] + segment + remaining[:tail_length]


def _invert_segment(order, first, second):
    left, right = sorted((first, second))
    order[left:right + 1] = reversed(order[left:right + 1])


def solve(instance, *, seed, time_limit_s, modified=False, population_size=30,
          tournament_size=3, crossover_rate=0.9, mutation_rate=0.2,
          on_improvement=None):
    if not 2 <= tournament_size <= population_size:
        raise ValueError("Invalid tournament or population size")
    if not 0 <= crossover_rate <= 1 or not 0 <= mutation_rate <= 1:
        raise ValueError("Rates must be between 0 and 1")

    deadline = perf_counter() + time_limit_s
    rng = Random(seed)
    best_routes, best_cost = None, inf
    steps = 0

    def evaluate(order, step):
        nonlocal best_routes, best_cost
        routes, cost = split(instance, order)
        if cost < best_cost:
            best_routes, best_cost = routes, cost
            if on_improvement is not None:
                on_improvement(step, cost)
        return cost, order

    population = []
    while len(population) < population_size and perf_counter() < deadline:
        order = rng.sample(instance.customers, len(instance.customers))
        population.append(evaluate(order, 0))

    while len(population) == population_size and perf_counter() < deadline:
        next_population = [min(population)]
        while len(next_population) < population_size and perf_counter() < deadline:
            first = min(rng.sample(population, tournament_size))[1]
            second = min(rng.sample(population, tournament_size))[1]
            child = (
                order_crossover(first, second, rng)
                if rng.random() < crossover_rate else first.copy()
            )
            if len(child) >= 2 and rng.random() < mutation_rate:
                i, j = rng.sample(range(len(child)), 2)
                if modified:
                    _invert_segment(child, i, j)
                else:
                    child[i], child[j] = child[j], child[i]
            next_population.append(evaluate(child, steps + 1))
        if len(next_population) < population_size:
            break
        steps += 1
        population = next_population

    return SearchResult(best_routes, steps)
