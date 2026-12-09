# SPDX-FileCopyrightText: 2026 open-energy-transition/gpu-benchmark contributors
# SPDX-License-Identifier: MIT

from pathlib import Path

import click
import pandas as pd
import plotly.graph_objects as go
import pypsa
from plotly.subplots import make_subplots

REFERENCE = ("gurobi", "barrier")
ERROR_FLOOR = 1e-9
CONFIGS = {
    ("cuopt", "pdlp"): ("cuOpt PDLP", "#f47230"),
}
GROUPBY = ["country", "carrier"]
TARGETS = {"dispatch": 1.0, "capacity": 1e-3}
CATEGORIES = {
    "generators": ("Generators: dispatch", [("Generator", "p")]),
    "storage": (
        "Stores and storage units: dispatch",
        [("Store", "p"), ("StorageUnit", "p")],
    ),
    "lines": ("Lines: flow", [("Line", "p0")]),
    "links": ("Links: flow", [("Link", "p0")]),
    "store_level": ("Stores: energy level", [("Store", "e")]),
    "storage_unit_level": (
        "Storage units: state of charge",
        [("StorageUnit", "state_of_charge")],
    ),
}
ALL = "all"
DISPATCH_CATEGORIES = ["generators", "storage", "lines", "links"]
LABELS = {ALL: "All dispatch and flows (generators, storage, lines, links)"} | {
    key: label for key, (label, _) in CATEGORIES.items()
}
SUMMARY_METRICS = {
    "objective_error": "Objective: |run − ref| / |ref|",
    "capacity_error": "Capacity: Σ|run − ref| / Σ|ref| over country and carrier",
}
DISPATCH_METRICS = {
    "error": "Annual: Σ|run − ref| / Σ|ref| over assets",
    "ts_error": "Per snapshot: Σ|run − ref| / Σ|ref| over assets and snapshots",
    "ts_one_minus_r": "Per snapshot: 1 − Pearson r over time,<br>mean over assets weighted by reference energy",
}


def errors(run: pd.Series, ref: pd.Series, target: float) -> dict[str, float]:
    run, ref = run.align(ref, fill_value=0)
    diff = (run - ref).abs()
    return {
        "error": diff.sum() / ref.abs().sum(),
        "max_abs": diff.max(),
        "within_target": (diff <= target).mean(),
    }


def timeseries_errors(
    run: pd.DataFrame, ref: pd.DataFrame, target: float
) -> dict[str, float]:
    run, ref = run.align(ref, fill_value=0)
    result = errors(run.stack(), ref.stack(), target)
    varies = ref.std(axis=1) > 0
    r = run[varies].T.corrwith(ref[varies].T).fillna(0)
    weight = ref[varies].abs().sum(axis=1)
    result["pearson"] = (r * weight).sum() / weight.sum()
    result["one_minus_r"] = 1 - result["pearson"]
    return result


def dispatch_errors(
    run: pd.DataFrame, ref: pd.DataFrame, target: float
) -> dict[str, float]:
    annual = errors(run.sum(axis=1), ref.sum(axis=1), target)
    per_snapshot = timeseries_errors(run, ref, target)
    return annual | {f"ts_{key}": value for key, value in per_snapshot.items()}


def timeseries(n: pypsa.Network, parts: list[tuple[str, str]]) -> pd.DataFrame:
    frames = {c: n.components[c].dynamic[attr] for c, attr in parts}
    return pd.concat(frames, axis=1).T.mul(n.snapshot_weightings.objective, axis=1)


def summarise(path: Path) -> tuple[dict, pd.Series, dict[str, pd.DataFrame]]:
    n = pypsa.Network(path)
    meta = n.meta["benchmark"] | {"objective": n.objective, "file": path.name}
    dispatch = {key: timeseries(n, parts) for key, (_, parts) in CATEGORIES.items()}
    dispatch[ALL] = pd.concat({key: dispatch[key] for key in DISPATCH_CATEGORIES})
    return meta, n.statistics.optimal_capacity(groupby=GROUPBY), dispatch


def compare_all(
    comparable: pd.Series, stats: dict, func, target: float, prefix: str
) -> pd.DataFrame:
    return pd.DataFrame.from_dict(
        {
            file: func(stats[file], stats[ref_file], target)
            for file, ref_file in comparable.items()
        },
        orient="index",
    ).add_prefix(prefix)


def compare(results_dir: Path) -> pd.DataFrame:
    runs, capacity, dispatch = {}, {}, {}
    for path in sorted(results_dir.glob("*.nc")):
        runs[path.name], capacity[path.name], dispatch[path.name] = summarise(path)
    df = pd.DataFrame.from_dict(runs, orient="index")
    df["ok"] = df.condition == "optimal"
    ref = df[
        df.ok
        & (df.solver == REFERENCE[0])
        & (df.method == REFERENCE[1])
        & ~df.crossover
    ].set_index(["model", "noisy_costs"])
    keys = list(zip(df.model, df.noisy_costs, strict=True))
    df["reference_runtime"] = ref.runtime.reindex(keys).values
    df["reference_file"] = ref.file.reindex(keys).values
    ref_objective = ref.objective.reindex(keys).values
    df["objective_error"] = (df.objective - ref_objective).abs() / abs(ref_objective)
    comparable = df.loc[df.reference_file.notna(), "reference_file"]
    df = df.join(
        compare_all(comparable, capacity, errors, TARGETS["capacity"], "capacity_")
    )
    for category in LABELS:
        stats = {file: frames[category] for file, frames in dispatch.items()}
        result = compare_all(
            comparable, stats, dispatch_errors, TARGETS["dispatch"], f"{category}_"
        )
        df = df.join(result)
    return df


def config_runs(df: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, str, bool]]:
    return {
        f"{label}{', noisy costs' if noisy else ''}": (
            df[
                (df.solver == solver)
                & (df.method == method)
                & ~df.crossover
                & (df.noisy_costs == noisy)
            ],
            colour,
            noisy,
        )
        for (solver, method), (label, colour) in CONFIGS.items()
        for noisy in (False, True)
    }


def headline(df: pd.DataFrame) -> str:
    totals = {name: runs for name, (runs, _, _) in config_runs(df).items()}
    runs = {
        name: total[total.ok & total.reference_file.notna()]
        for name, total in totals.items()
    }
    overview = pd.DataFrame(
        {
            name: {
                "Runs optimal / total": f"{ok.shape[0]} / {totals[name].shape[0]}",
                "Median objective error": f"{ok.objective_error.median():.2g}",
                "Median capacity error": f"{ok.capacity_error.median():.2g}",
            }
            for name, ok in runs.items()
        }
    ).T
    dispatch = pd.DataFrame(
        {
            (name, column): {
                label: fmt.format(ok[f"{category}_{metric}"].median())
                for category, label in LABELS.items()
            }
            for name, ok in runs.items()
            for column, metric, fmt in (
                ("Annual error", "error", "{:.2g}"),
                ("Per-snapshot error", "ts_error", "{:.2g}"),
                ("Pearson r", "ts_pearson", "{:.4f}"),
            )
        }
    )
    return (
        "<h3>Medians over runs that reached optimality and have a reference</h3>"
        + overview.to_html(border=0)
        + "<h3>Dispatch, flows and storage levels per asset</h3>"
        + dispatch.to_html(border=0)
    )


def plot(df: pd.DataFrame) -> go.Figure:
    titles = [
        "Runtime against reference (Gurobi barrier)",
        *SUMMARY_METRICS.values(),
        *DISPATCH_METRICS.values(),
    ]
    fig = make_subplots(
        rows=3,
        cols=2,
        subplot_titles=titles,
        horizontal_spacing=0.1,
        vertical_spacing=0.1,
    )
    dispatch_panels = {
        category: [
            ("runtime", f"{category}_{metric}") for metric in DISPATCH_METRICS
        ]
        for category in LABELS
    }
    trace_categories = []
    for name, (runs, colour, noisy) in config_runs(df).items():
        marker = {
            "color": "white" if noisy else colour,
            "size": 8,
            "symbol": runs.ok.map({True: "circle", False: "diamond"}),
            "line": {"color": colour, "width": 2},
        }
        hover = (
            runs.model
            + "<br>"
            + runs.status
            + " / "
            + runs.condition
            + "<br>solved with "
            + runs.solved_with
        )
        panels = [
            (None, 0, "reference_runtime", "runtime"),
            *((None, i, "runtime", y) for i, y in enumerate(SUMMARY_METRICS, start=1)),
            *(
                (category, i, x, y)
                for category, axes in dispatch_panels.items()
                for i, (x, y) in enumerate(axes, start=1 + len(SUMMARY_METRICS))
            ),
        ]
        for category, i, x, y in panels:
            fig.add_trace(
                go.Scatter(
                    x=runs[x],
                    y=runs[y] if i == 0 else runs[y].clip(lower=ERROR_FLOOR),
                    mode="markers",
                    marker=marker,
                    name=name,
                    legendgroup=name,
                    showlegend=i == 0,
                    visible=category in (None, ALL),
                    text=hover,
                    hovertemplate="%{text}<br>x: %{x:.3g}<br>y: %{y:.3g}<extra>"
                    + name
                    + "</extra>",
                ),
                row=i // 2 + 1,
                col=i % 2 + 1,
            )
            trace_categories.append(category)
    bounds = [df.runtime.min(), df.runtime.max()]
    fig.add_trace(
        go.Scatter(
            x=bounds,
            y=bounds,
            mode="lines",
            line={"color": "grey", "dash": "dash", "width": 1},
            showlegend=False,
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    trace_categories.append(None)
    fig.update_xaxes(type="log", title_text="Reference runtime [s]", row=1, col=1)
    fig.update_yaxes(type="log", title_text="Runtime [s]", row=1, col=1)
    for i, metric in enumerate([*SUMMARY_METRICS, *DISPATCH_METRICS], start=1):
        quantity = "1 − r" if metric == "ts_one_minus_r" else "Error"
        fig.update_xaxes(
            type="log", title_text="Runtime [s]", row=i // 2 + 1, col=i % 2 + 1
        )
        fig.update_yaxes(
            type="log",
            dtick=1,
            exponentformat="power",
            title_text=f"{quantity} (floor {ERROR_FLOOR:g})",
            row=i // 2 + 1,
            col=i % 2 + 1,
        )
    buttons = [
        {
            "label": label,
            "method": "restyle",
            "args": [{"visible": [c in (None, key) for c in trace_categories]}],
        }
        for key, label in LABELS.items()
    ]
    n_stopped = (~df.ok).sum()
    return fig.update_layout(
        template="simple_white",
        height=1500,
        width=1400,
        title=f"OET benchmark models: runtime and error per run, against Gurobi with the same costs<br><sup>Diamonds mark the {n_stopped} runs stopped before optimality, for example by the time limit; their errors use the last solution the solver returned</sup>",
        legend={"orientation": "h", "y": -0.08},
        updatemenus=[
            {
                "buttons": buttons,
                "direction": "down",
                "x": 1,
                "xanchor": "right",
                "y": 0.69,
                "yanchor": "bottom",
            }
        ],
        annotations=[
            *fig.layout.annotations,
            {
                "text": "Dispatch panels below show:",
                "x": 0.62,
                "xanchor": "right",
                "y": 0.7,
                "yanchor": "bottom",
                "xref": "paper",
                "yref": "paper",
                "showarrow": False,
            },
        ],
    )


@click.command()
@click.option(
    "--results_dir",
    default="results/benchmark",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
)
@click.option(
    "--output",
    default="analysis/figures/benchmark_comparison.html",
    type=click.Path(dir_okay=False, path_type=Path),
)
def main(results_dir: Path, output: Path) -> None:
    df = compare(results_dir)
    df.to_csv(output.with_suffix(".csv"))
    figure = plot(df).to_html(full_html=False)
    output.write_text(
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<style>body{font-family:sans-serif;margin:2em}"
        "table{border-collapse:collapse;margin-bottom:1.5em}"
        "th,td{padding:4px 10px;text-align:right}"
        "tr:nth-child(even){background:#f4f4f4}</style></head><body>"
        f"{headline(df)}{figure}</body></html>"
    )


if __name__ == "__main__":
    main()
