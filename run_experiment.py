#!/usr/bin/env python3
import argparse
import csv
import json
import math
from fcntl import LOCK_EX, LOCK_NB, flock
from itertools import product
from pathlib import Path
from time import perf_counter

from algorithms import aco, ga
from cvrp import solution_cost
from cvrplib import read_instance, read_solution, write_solution

SOLVERS = {
    "aco_classic": (aco.solve, False),
    "aco_modified": (aco.solve, True),
    "ga_classic": (ga.solve, False),
    "ga_modified": (ga.solve, True),
}
KEY_FIELDS = ("instance", "algorithm", "seed")
RUN_FIELDS = [
    *KEY_FIELDS, "time_limit_s", "elapsed_s", "stop_reason", "iterations",
    "generations", "feasible", "cost", "reference_cost", "gap_pct", "solution_path",
]
HISTORY_FIELDS = [*KEY_FIELDS, "step", "elapsed_s", "cost", "gap_pct"]


def run_key(row):
    return row["instance"], row["algorithm"], int(row["seed"])


def gap_pct(cost, reference):
    return 100 * (cost - reference) / reference if cost is not None and reference else ""


def read_csv(path, fields):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != fields:
            raise ValueError(f"Unexpected CSV header in {path}")
        return list(reader)


def write_csv(path, fields, rows):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def load_datasets(filenames):
    datasets = {}
    for filename in filenames:
        path = Path(filename)
        instance = read_instance(path)
        if Path(instance.name).name != instance.name or instance.name in datasets:
            raise ValueError(f"Invalid or duplicate instance name: {instance.name}")
        routes, reference = read_solution(path.with_suffix(".sol"))
        if solution_cost(instance, routes) != reference:
            raise ValueError(f"Reference solution failed validation: {path}")
        datasets[instance.name] = (instance, reference)
    return datasets


def run_search(instance, reference, algorithm, params, seed, limit, output):
    solve, modified = SOLVERS[algorithm]
    key = {"instance": instance.name, "algorithm": algorithm, "seed": seed}
    history = []

    def record_improvement(step, cost):
        history.append({
            **key,
            "step": step,
            "elapsed_s": perf_counter() - started,
            "cost": cost,
            "gap_pct": gap_pct(cost, reference),
        })

    started = perf_counter()
    result = solve(
        instance, seed=seed, time_limit_s=limit, modified=modified,
        on_improvement=record_improvement, **params,
    )
    elapsed = perf_counter() - started
    cost = None
    solution_path = ""
    if result.routes is not None:
        cost = solution_cost(instance, result.routes)
        if cost is None:
            raise ValueError(f"{algorithm} returned invalid routes for {instance.name}")
        solution_path = Path(instance.name) / algorithm / f"seed_{seed}" / "solution.sol"
        write_solution(output / solution_path, result.routes, cost)
        solution_path = solution_path.as_posix()

    return {
        **key,
        "time_limit_s": limit,
        "elapsed_s": elapsed,
        "stop_reason": "time_limit",
        "iterations": result.steps if algorithm.startswith("aco_") else "",
        "generations": result.steps if algorithm.startswith("ga_") else "",
        "feasible": cost is not None,
        "cost": cost,
        "reference_cost": reference,
        "gap_pct": gap_pct(cost, reference),
        "solution_path": solution_path,
    }, history


def write_results(output, config, datasets):
    snapshot_path = output / "config.json"
    run_path = output / "run.csv"
    history_path = output / "history.csv"
    if not run_path.exists() and (output / "runs.csv").exists():
        raise ValueError("This folder contains legacy runs.csv. Use a new --result folder.")
    if snapshot_path.exists():
        if json.loads(snapshot_path.read_text(encoding="utf-8")) != config:
            raise ValueError("This folder has a different config. Use a new --result folder.")
    elif run_path.exists() or history_path.exists():
        raise ValueError(f"Missing experiment config in {output}")
    else:
        temporary = snapshot_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        temporary.replace(snapshot_path)

    runs = read_csv(run_path, RUN_FIELDS)
    completed = {run_key(row) for row in runs}
    if runs and not history_path.exists():
        raise ValueError(f"Missing history.csv in {output}")
    history = [
        row for row in read_csv(history_path, HISTORY_FIELDS)
        if run_key(row) in completed
    ]
    if not history_path.exists():
        write_csv(history_path, HISTORY_FIELDS, history)
    if not run_path.exists():
        write_csv(run_path, RUN_FIELDS, runs)

    jobs = product(datasets.values(), config["algorithms"].items(), config["seeds"])
    for (instance, reference), (algorithm, params), seed in jobs:
        key = (instance.name, algorithm, seed)
        if key in completed:
            continue
        row, improvements = run_search(
            instance, reference, algorithm, params, seed, config["time_limit_s"], output,
        )
        history.extend(improvements)
        runs.append(row)
        # Commit the summary last. A retry discards history for uncommitted runs.
        write_csv(history_path, HISTORY_FIELDS, history)
        write_csv(run_path, RUN_FIELDS, runs)
        completed.add(key)
        print(f"{instance.name} {algorithm} seed={seed} cost={row['cost']}", flush=True)


def run(config_path, output, algorithms=None):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    limit = config["time_limit_s"]
    seeds = config["seeds"]
    parameters = config["algorithms"]
    selected = list(parameters) if algorithms is None else algorithms
    if not isinstance(limit, (int, float)) or isinstance(limit, bool):
        raise ValueError("time_limit_s must be a finite positive number")
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError("time_limit_s must be a finite positive number")
    if not seeds or any(type(seed) is not int for seed in seeds):
        raise ValueError("seeds must contain at least one integer")
    if not selected:
        raise ValueError("Select at least one algorithm")
    for algorithm in selected:
        if algorithm not in SOLVERS or algorithm not in parameters:
            raise ValueError(f"Algorithm {algorithm} is unavailable in this config")

    datasets = load_datasets(config["instances"])
    if not datasets:
        raise ValueError("Select at least one instance")

    config["algorithms"] = {name: parameters[name] for name in selected}
    if any(instance.route_count is None for instance, _ in datasets.values()):
        config["route_counts"] = {
            name: instance.route_count for name, (instance, _) in datasets.items()
        }

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"An experiment is already writing to {output}") from None
        write_results(output, config, datasets)


def main():
    parser = argparse.ArgumentParser(description="Run CVRP experiments and record convergence")
    parser.add_argument("--config", type=Path, default=Path("experiment.json"))
    parser.add_argument("--algorithms", "--algorythms", nargs="+", choices=SOLVERS)
    parser.add_argument(
        "--result", "--output", "--reslut", type=Path,
        default=Path("results/last_experiment"),
    )
    args = parser.parse_args()
    try:
        run(args.config, args.result, args.algorithms)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
