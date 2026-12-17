# SPDX-FileCopyrightText: 2026 open-energy-transition/gpu-benchmark contributors
# SPDX-License-Identifier: MIT

import logging
import re
import sys
from pathlib import Path
from time import time
from typing import Any

import click
import linopy
import numpy as np
import pandas as pd
import pypsa
import yaml

sys.path.append(str(Path(__file__).parent / "extras"))
from extras import dispatch_fn, redispatch_fn

SMALL_N = 0.1
SMALL_N_STORAGE = 1e-3
TIMELIMIT = 3600
NOISE: dict[str, Any] = yaml.safe_load(
    (Path(__file__).parent / "noisy_costs.yaml").read_text()
)

# Cutoffs for very small and very large values, to help with scaling
EPS = 1e-5
CAP = 1e8

BUS_SCALING = 1e-3
GLOBAL_CONSTRAINT_SCALING = 1e-6
OBJECTIVE_SCALING = 2e-3

SOLVER_OPTIONS: dict[str, dict[str, Any]] = {
    "cupdlpx": {
        "OptimalityTol": 1e-5,
        "FeasibilityTol": 1e-6,
        "FeasibilityPolishing": True,
        "FeasibilityPolishingTol": 1e-8,
        "TimeLimit": TIMELIMIT,
    },
    "cuopt": {
        "method": 1,
        "time_limit": TIMELIMIT,
    },
    "gurobi": {
        "threads": 8,
        "method": 2,
        "crossover": 0,
        "BarConvTol": 1e-5,
        "FeasibilityTol": 1e-6,
        "OptimalityTol": 1e-6,
        "Seed": 123,
        "AggFill": 0,
        "PreDual": 0,
        "TimeLimit": TIMELIMIT,
        "GURO_PAR_BARDENSETHRESH": 200,
        "DualReductions": 0,
    },
    "highs": {
        "solver": "hipo",
        "threads": 8,
        "parallel": "on",
        "primal_feasibility_tolerance": 1.0e-05,
        "dual_feasibility_tolerance": 1.0e-05,
        "random_seed": 123,
        "run_crossover": "off",
        "time_limit": TIMELIMIT,
        "user_bound_scale": -9,
    },
}
CROSSOVER_OPTIONS: dict[str, dict[str, Any]] = {
    "gurobi": {"crossover": -1},
    "cuopt": {"crossover": True},
}
METHODS: dict[str, dict[str, int]] = {
    "gurobi": {"auto": -1, "simplex": 1, "barrier": 2},
    "cuopt": {"auto": 0, "pdlp": 1, "simplex": 2, "barrier": 3},
}
CUSTOM_CONSTRAINTS_PATH = {
    "dispatch": dispatch_fn,
    "redispatch": redispatch_fn,
}

logging.basicConfig(level=logging.INFO)


def draw_noise(spec: dict[str, Any], size: int, rng: np.random.Generator) -> np.ndarray:
    return spec["mean"] + spec["spread"] * (rng.random(size) - 0.5)


def away_from_zero(
    cost: pd.Series | pd.DataFrame, noise: pd.Series
) -> pd.Series | pd.DataFrame:
    return cost + np.where(cost >= 0, 1, -1) * noise.to_numpy()


def smallest_cost(n: pypsa.Network, attr: str, components: list[str]) -> float:
    values = np.concatenate(
        [
            np.concatenate(
                [
                    n.components[c].static[attr].to_numpy(),
                    n.components[c].dynamic[attr].to_numpy().ravel(),
                ]
            )
            for c in components
        ]
    )
    values = np.abs(values)
    return values[values > 0].min()


def add_noisy_costs(n: pypsa.Network) -> None:
    """Add small random noise to every cost listed in noisy_costs.yaml.

    Each asset gets one noise value per cost, added to its static cost and, if it has one, to its time-varying cost.
    The noise takes the sign of the cost, so that it moves every cost away from zero.
    A cost with `relative_to` gets noise in proportion to the smallest non-zero value of that other cost in the model,
    measured after its own noise, so that the noise widens the range of objective coefficients by a fixed factor.

    Args:
        n (pypsa.Network): PyPSA network to modify in place
    """
    rng = np.random.default_rng(NOISE["seed"])
    costs = NOISE["costs"]
    for attr, spec in costs.items():
        scale = (
            smallest_cost(n, spec["relative_to"], costs[spec["relative_to"]]["components"])
            if "relative_to" in spec
            else 1.0
        )
        for c in spec["components"]:
            component = n.components[c]
            noise = pd.Series(
                scale * draw_noise(spec, len(component.static), rng),
                index=component.static.index,
            )
            component.static[attr] = away_from_zero(component.static[attr], noise)
            if attr in component.dynamic:
                dynamic = component.dynamic[attr]
                component.dynamic[attr] = away_from_zero(dynamic, noise[dynamic.columns])


def match_gurobi_tolerances(m: linopy.Model) -> dict[str, float]:
    """Translate Gurobi's per-row tolerances into cuOpt's whole-vector tolerances.

    cuOpt accepts a residual vector r when ||r||_2 <= absolute + relative * ||rhs||_2.
    Gurobi accepts it when every entry of r is within its tolerance, so the closest match
    is no relative part and an absolute part equal to the 2-norm of a vector with every entry at Gurobi's limit.

    Args:
        m (linopy.Model): Model to be solved, with all constraints added

    Returns:
        dict[str, float]: cuOpt tolerance options
    """
    gurobi = SOLVER_OPTIONS["gurobi"]
    return {
        "absolute_primal_tolerance": float(gurobi["FeasibilityTol"] * np.sqrt(m.ncons)),
        "absolute_dual_tolerance": float(gurobi["OptimalityTol"] * np.sqrt(m.nvars)),
        "absolute_gap_tolerance": 0.0,
        "relative_primal_tolerance": 0.0,
        "relative_dual_tolerance": 0.0,
        "relative_gap_tolerance": gurobi["BarConvTol"],
    }


def optimize(
    n: pypsa.Network,
    solver_name: str,
    custom_constraints: str | None,
    log_path: Path,
    condition_dispatch: bool,
    condition_storage: bool,
    scale: bool,
    small_n: float,
    noisy_costs: bool,
    crossover: bool,
    linearized_unit_commitment: bool,
    method: str | None,
    threads: int | None,
) -> tuple[float, str, str]:
    """Optimize a network with the given solver.

    Args:
        n (pypsa.Network): PyPSA network to optimize
        solver_name (str): Solver name to use for optimization
        custom_constraints (str | None): Name of custom constraints function, if required
        log_path (Path): Path to log file for solver output
        condition_dispatch (bool): Whether to condition the dispatch of generators and links by setting their marginal costs to a small value
        condition_storage (bool): Whether to condition the storage of generators and links by setting their marginal costs to a small value
        scale (bool): Whether to scale the network before optimization
        small_n (float): Marginal cost given to zero-cost flows and spillage when conditioning
        noisy_costs (bool): Whether to add small random noise to every cost listed in noisy_costs.yaml, after any conditioning
        crossover (bool): Whether to run crossover after the barrier or PDLP solve
        linearized_unit_commitment (bool): Whether to relax unit commitment to a linear problem
        method (str | None): Algorithm to use instead of the one in SOLVER_OPTIONS, as named in METHODS
        threads (int | None): Number of solver threads to use instead of the one in SOLVER_OPTIONS

    Returns:
        tuple[float, str, str]: Optimization time (including time to send to and receive from the solver), solver status and termination condition
    """
    if condition_dispatch:
        for c in (n.generators, n.storage_units, n.stores):
            c.loc[c.marginal_cost == 0, "marginal_cost"] = small_n
        directional_links = (
            n.get_switchable_as_dense("Link", "p_min_pu")
            .min()
            .where(lambda x: x >= 0)
            .dropna()
            .index
        )
        n.links.loc[
            (n.links.marginal_cost == 0) & n.links.index.isin(directional_links),
            "marginal_cost",
        ] = small_n
    if condition_storage:
        n.storage_units.marginal_cost_storage = SMALL_N_STORAGE
        n.storage_units.spill_cost = small_n
        n.stores.marginal_cost_storage = SMALL_N_STORAGE
    if noisy_costs:
        add_noisy_costs(n)
    if scale:
        n.buses["scaling"] = BUS_SCALING
        n.global_constraints["scaling"] = GLOBAL_CONSTRAINT_SCALING
        for c in (n.generators, n.links, n.stores, n.storage_units):
            for col in ("p_min_pu", "p_max_pu"):
                if col in c.columns:
                    c[col] = c[col].where(c[col].abs() > EPS / 100, 0)
        for c in (n.generators, n.links, n.lines, n.stores, n.storage_units):
            for col in ("p_nom", "s_nom", "e_nom"):
                if col in c.columns:
                    c[col] = c[col].where(c[col].abs() > EPS, 0)
                    c[col] = c[col].where(c[col].abs() < CAP, CAP)

        n.generators_t.p_max_pu = n.generators_t.p_max_pu.where(
            lambda x: x.abs() > EPS / 100, 0
        )
        n.links_t.p_max_pu = n.links_t.p_max_pu.where(lambda x: x.abs() > EPS / 100, 0)
        n.storage_units_t.p_max_pu = n.storage_units_t.p_max_pu.where(
            lambda x: x.abs() > EPS / 100, 0
        )

        for c in ("Generator", "Link", "StorageUnit"):
            p_max = n.get_switchable_as_dense(c, "p_max_pu")
            p_min = n.get_switchable_as_dense(c, "p_min_pu")
            n.c[c].dynamic.p_min_pu = p_min.clip(upper=p_max)

    solver_options = SOLVER_OPTIONS[solver_name] | (
        CROSSOVER_OPTIONS[solver_name] if crossover else {}
    )
    if method:
        solver_options = solver_options | {"method": METHODS[solver_name][method]}
    if threads:
        solver_options = solver_options | {"threads": threads}
    if scale:
        solver_options = {
            k: v for k, v in solver_options.items() if k != "user_bound_scale"
        }

    ts = time()
    m = n.optimize.create_model(
        include_objective_constant=False,
        objective_scaling=OBJECTIVE_SCALING if scale else 1.0,
        linearized_unit_commitment=linearized_unit_commitment,
    )
    if custom_constraints:
        CUSTOM_CONSTRAINTS_PATH[custom_constraints](n, n.snapshots)
    if solver_name == "cuopt":
        solver_options = solver_options | match_gurobi_tolerances(m)
    logging.info(f"Solver options: {solver_options}")
    status, condition = n.optimize.solve_model(
        solver_name=solver_name,
        solver_options=solver_options,
        io_api="direct",
        log_fn=log_path,
    )
    te = time()
    opt_time = te - ts
    return opt_time, status, condition


@click.command()
@click.argument("solver_name", type=click.Choice(list(SOLVER_OPTIONS.keys())))
@click.argument(
    "model_path",
    type=click.Path(exists=True, dir_okay=False, file_okay=True, path_type=Path),
)
@click.option(
    "--custom_constraints", type=click.Choice(list(CUSTOM_CONSTRAINTS_PATH.keys()))
)
@click.option(
    "--log_dir",
    default="logs",
    type=click.Path(exists=True, dir_okay=True, file_okay=False, path_type=Path),
)
@click.option(
    "--output_dir",
    default="results",
    type=click.Path(exists=True, dir_okay=True, file_okay=False, path_type=Path),
)
@click.option("--dump_mps", is_flag=True, default=False)
@click.option("--condition_dispatch", is_flag=True, default=False)
@click.option("--condition_storage", is_flag=True, default=False)
@click.option("--scale", is_flag=True, default=False)
@click.option("--segment", type=int)
@click.option("--small_n", type=float, default=SMALL_N, show_default=True)
@click.option("--noisy_costs", is_flag=True, default=False)
@click.option("--crossover", is_flag=True, default=False)
@click.option("--linearized_unit_commitment", is_flag=True, default=False)
@click.option("--method", type=click.Choice(["auto", "pdlp", "simplex", "barrier"]))
@click.option("--threads", type=click.IntRange(min=1))
def main(
    solver_name: str,
    model_path: Path,
    custom_constraints: str | None,
    log_dir: Path,
    output_dir: Path,
    dump_mps: bool,
    condition_dispatch: bool,
    condition_storage: bool,
    scale: bool,
    segment: int | None,
    small_n: float,
    noisy_costs: bool,
    crossover: bool,
    linearized_unit_commitment: bool,
    method: str | None,
    threads: int | None,
):
    network = pypsa.Network(model_path)
    if segment is not None:
        network = network.cluster.temporal.segment(segment)

    conditioned = (
        f"_conditioned-{'dispatch' if condition_dispatch else ''}{',storage' if condition_storage else ''}-{small_n:g}"
        if condition_dispatch or condition_storage
        else ""
    )
    segmented = f"_segmented-{segment}" if segment is not None else ""
    scaled = "_scaled" if scale else ""
    noisy = "_noisy" if noisy_costs else ""
    crossed = "_crossover" if crossover else ""
    method_suffix = f"_{method}" if method else ""
    threaded = f"_threads-{threads}" if threads else ""
    filename = f"{model_path.stem}_{solver_name}{method_suffix}{crossed}{conditioned}{noisy}{segmented}{scaled}{threaded}.nc"

    log_path = (log_dir / filename).with_suffix(".log")
    opt_time, status, condition = optimize(
        network,
        solver_name,
        custom_constraints,
        log_path,
        condition_dispatch,
        condition_storage,
        scale,
        small_n,
        noisy_costs,
        crossover,
        linearized_unit_commitment,
        method,
        threads,
    )
    solved_with = re.findall(r"Solved with (.+)", log_path.read_text())
    network.meta["benchmark"] = {
        "model": model_path.stem,
        "solver": solver_name,
        "crossover": crossover,
        "method": method,
        "threads": threads,
        "solved_with": solved_with[-1].strip() if solved_with else "not in log",
        "noisy_costs": noisy_costs,
        "runtime": opt_time,
        "status": status,
        "condition": condition,
    }
    outpath = output_dir / filename
    network.export_to_netcdf(outpath)
    yaml.safe_dump(
        [{filename: opt_time}],
        (output_dir / "timings.yaml").open("a"),
        default_flow_style=False,
    )
    if dump_mps:
        network.model.to_file(outpath.with_suffix(".mps"))


def benchmark_matrix():
    for solver_name in SOLVER_OPTIONS:
        for condition_dispatch in [False, True]:
            for condition_storage in [False, True]:
                model_path = Path("models", "test_model.nc")
                log_dir = Path("logs")
                output_dir = Path("results")
                segment = None
                main(
                    solver_name=solver_name,
                    model_path=model_path,
                    log_dir=log_dir,
                    output_dir=output_dir,
                    condition_dispatch=condition_dispatch,
                    condition_storage=condition_storage,
                    segment=segment,
                )


if __name__ == "__main__":
    main()
