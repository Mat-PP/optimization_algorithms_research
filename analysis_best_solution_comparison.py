#!/usr/bin/env python3
import argparse
from textwrap import fill

from analysis_data import add_common_arguments, load_groups, plotting, png_path, series_colors


def analyze(data, algorithms, result):
    instances = load_groups(data, algorithms)
    plt = plotting()
    colors = series_colors(plt, instances)
    figure, axes = plt.subplots(
        len(instances), 1, squeeze=False, layout="constrained",
        figsize=(max(8, 1.55 * max(map(len, instances.values()))), 4.4 * len(instances)),
    )
    try:
        for (instance, groups), (axis,) in zip(instances.items(), axes):
            axis.set(title=instance, xlabel="Алгоритм (папка)", ylabel="Лучшее отклонение, %")
            labels = [f"{group.algorithm}\n{fill(f'({group.folder})', 25)}" for group in groups]
            axis.set_xticks(range(len(groups)), labels, fontsize=8)
            axis.axhline(0, color="gray", linewidth=0.8)
            axis.grid(axis="y", alpha=0.2)
            for index, group in enumerate(groups):
                gaps = [float(run["gap_pct"]) for run in group.runs if run["gap_pct"]]
                if gaps:
                    best = min(gaps)
                    bar = axis.bar(index, best, color=colors[group.label])
                    axis.bar_label(bar, labels=[f"{best:.4g}%"], padding=3)
                else:
                    axis.annotate("Нет решения", (index, 0), xytext=(0, 4),
                                  textcoords="offset points", ha="center", fontsize=8)
            axis.margins(y=0.2)
        path = png_path(result)
        figure.savefig(path, dpi=150)
        return path
    finally:
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Сравнение лучших решений ACO и GA")
    add_common_arguments(parser)
    parser.add_argument("--resource", choices=("time", "step"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        print(analyze(args.data, args.algorithms, args.result))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
