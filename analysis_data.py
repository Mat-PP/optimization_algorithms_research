import csv
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class RunGroup:
    folder: str
    algorithm: str
    runs: list[dict] = field(default_factory=list)
    history: dict = field(default_factory=lambda: defaultdict(list))

    @property
    def label(self):
        return f"{self.algorithm} ({self.folder})"


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        yield from csv.DictReader(stream)


def load_groups(folders, algorithms, *, with_history=False):
    folders = list(dict.fromkeys(path.resolve() for path in folders))
    names = Counter(folder.name for folder in folders)
    by_instance = defaultdict(list)
    found_algorithms = set()
    for folder in folders:
        name = folder.name if names[folder.name] == 1 else str(folder)
        summary = folder / "run.csv"
        legacy_summary = folder / "runs.csv"
        if not summary.exists() and legacy_summary.exists():
            if with_history:
                raise ValueError(f"В {folder} есть только runs.csv. Для сходимости нужен новый прогон с history.csv")
            summary = legacy_summary
        groups = {}
        for run in read_rows(summary):
            algorithm = run["algorithm"]
            if algorithms and algorithm not in algorithms:
                continue
            found_algorithms.add(algorithm)
            instance = run["instance"]
            key = (instance, algorithm)
            if key not in groups:
                groups[key] = RunGroup(name, algorithm)
                by_instance[instance].append(groups[key])
            groups[key].runs.append(run)

        if with_history and groups:
            # Ignore any observations that were written before their summary.
            completed = {
                (instance, algorithm, run["seed"])
                for (instance, algorithm), group in groups.items()
                for run in group.runs
            }
            for point in read_rows(folder / "history.csv"):
                key = (point["instance"], point["algorithm"], point["seed"])
                if key in completed and point["gap_pct"]:
                    groups[key[:2]].history[key[2]].append(point)

    missing = set(algorithms or ()) - found_algorithms
    if missing:
        raise ValueError(f"Нет прогонов для алгоритмов: {', '.join(sorted(missing))}")
    if not by_instance:
        raise ValueError("В выбранных папках нет завершённых прогонов")
    return by_instance


def add_common_arguments(parser):
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--algorithms", "--algorythms", nargs="+")
    parser.add_argument("--result", type=Path, required=True)


def png_path(result):
    if result.suffix.lower() != ".png":
        result = result.with_name(f"{result.name}.png")
    result.parent.mkdir(parents=True, exist_ok=True)
    return result


def plotting():
    try:
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot
    except ImportError as error:
        raise ValueError("Для построения графиков установите matplotlib") from error
    return pyplot


def series_colors(plt, instances):
    labels = dict.fromkeys(group.label for groups in instances.values() for group in groups)
    palette = plt.get_cmap("tab10" if len(labels) <= 10 else "tab20").colors
    return {label: palette[index % len(palette)] for index, label in enumerate(labels)}
