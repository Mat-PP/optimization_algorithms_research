#!/usr/bin/env python3
import argparse
from statistics import median

from analysis_data import add_common_arguments, load_groups, plotting, png_path, series_colors

THRESHOLDS = (200, 100, 50)
RESOURCE_LABELS = {"time": "Время, с", "step": "Номер итерации ACO / поколения GA"}


def plot_group(axis, group, resource, color):
    column = "elapsed_s" if resource == "time" else "step"
    hits = {threshold: [] for threshold in THRESHOLDS}
    for run in group.runs:
        points = group.history.get(run["seed"])
        if not points:
            if run["gap_pct"]:
                raise ValueError(f"Нет истории для {group.label}, seed={run['seed']}")
            continue
        curve = {float(point[column]): float(point["gap_pct"]) for point in points}
        x, gaps = zip(*sorted(curve.items()))
        for threshold in THRESHOLDS:
            first_hit = next((value for value, gap in zip(x, gaps) if gap <= threshold), None)
            if first_hit is not None:
                hits[threshold].append(first_hit)

        end_column = "elapsed_s" if resource == "time" else (
            "iterations" if group.algorithm.startswith("aco_") else "generations"
        )
        end = max(x[-1], float(run[end_column]))
        axis.step([*x, end], [*gaps, gaps[-1]], where="post", color=color, alpha=0.45)
        axis.scatter(x, gaps, color=color, alpha=0.45, s=8, zorder=3)

    axis.plot([], [], color=color, label=group.label)
    summary = []
    count = len(group.runs)
    for threshold, values in hits.items():
        if values:
            middle = median(values)
            axis.scatter(middle, threshold, color=color, edgecolor="white",
                         linewidth=0.7, marker="D", s=50, zorder=4)
            summary.append(f"{min(values):.4g} / {middle:.4g}  ({len(values)}/{count})")
        else:
            summary.append(f"—  (0/{count})")
    return [group.label, *summary]


def analyze(data, algorithms, resource, result):
    instances = load_groups(data, algorithms, with_history=True)
    plt = plotting()
    colors = series_colors(plt, instances)
    column_labels = ["Алгоритм (папка)", *(f"{threshold}%" for threshold in THRESHOLDS)]
    column_unit = 1 / (3 + len(THRESHOLDS))
    column_widths = [3 * column_unit, *([column_unit] * len(THRESHOLDS))]
    figure = plt.figure(
        figsize=(max(11, max(len(g.label) for groups in instances.values() for g in groups) / 6),
                 sum(4.6 + 0.32 * len(groups) for groups in instances.values())),
        layout="constrained",
    )
    try:
        panels = figure.subfigures(len(instances), 1, squeeze=False)
        for (instance, groups), (panel,) in zip(instances.items(), panels):
            axis, table_axis = panel.subplots(
                2, 1, gridspec_kw={"height_ratios": [3.7, 0.45 + 0.32 * len(groups)]},
            )
            axis.set(title=instance, xlabel=RESOURCE_LABELS[resource], ylabel="Отклонение, %")
            axis.grid(alpha=0.2)
            for threshold in THRESHOLDS:
                axis.axhline(threshold, color="gray", linestyle=":", linewidth=0.8)
            rows = [
                plot_group(axis, group, resource, colors[group.label])
                for group in groups
            ]
            axis.set_xlim(left=0)
            axis.legend(loc="best", fontsize=8)
            table_axis.axis("off")
            table_axis.set_title(
                "Первое достижение порога: минимум / медиана среди достигших (достигли / всего)",
                fontsize=10,
            )
            table = table_axis.table(
                cellText=rows, colLabels=column_labels, colWidths=column_widths,
                cellLoc="center", bbox=[0, 0, 1, 0.95],
            )
            table.auto_set_font_size(False)
            table.set_fontsize(9)
        path = png_path(result)
        figure.savefig(path, dpi=150)
        return path
    finally:
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Сравнение сходимости ACO и GA")
    add_common_arguments(parser)
    parser.add_argument("--resource", choices=RESOURCE_LABELS, required=True)
    args = parser.parse_args()
    try:
        print(analyze(args.data, args.algorithms, args.resource, args.result))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
