import argparse
import csv
import math
from pathlib import Path
from typing import Literal, TypedDict

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

ROOT = Path(__file__).resolve().parents[1]
SIM_CSV = ROOT / "outputs" / "simulation_results.csv"
ACTUAL_CSV = ROOT / "outputs" / "actual_results.csv"

# Stored names, legend labels, color, marker, and dashed/open-marker flag.
BLUE, ORANGE, GREEN = "#0072B2", "#D55E00", "#009E73"
SERIES = (
    ("PROWL deterministic", "PROWL, deterministic", BLUE, "o", False),
    ("PROWL randomized", "PROWL, randomized", BLUE, "o", True),
    ("Lower-value selection", "Lower-value selection", ORANGE, "s", False),
    ("Recorded-value selection", "Recorded-value selection", ORANGE, "s", True),
    ("OWL(R)", r"OWL ($R$)", GREEN, "^", False),
    ("OWL(lower)", r"OWL ($\underline{R}$)", GREEN, "^", True),
)
CLINICAL = (
    ["Always alert"]
    + [
        f"{method}({reward})"
        for reward in ("R", "lower")
        for method in ("OWL", "RWL", "Q-learning", "Policy tree")
    ]
    + [
        "Lower-value selection",
        "Recorded-value selection",
        "PROWL, deterministic",
        "PROWL, randomized",
    ]
)
SCENARIOS = ("linear", "circular")
OMEGAS = (0.5, 1.0)
RHOS = (0.0, 0.5, 1.0, 2.0)
SIZES = (400, 1000, 2000, 5000)


type SimulationResults = dict[tuple[str, float, int, float, str], tuple[float, float]]


class LineStyle(TypedDict):
    color: str
    marker: str
    linewidth: float
    linestyle: Literal["--", "-"]
    markersize: float
    markeredgewidth: float
    markerfacecolor: str
    markeredgecolor: str


def style() -> None:
    mpl.rcParams.update(
        {
            "pgf.texsystem": "pdflatex",
            "pgf.rcfonts": False,
            "text.usetex": True,
            "font.family": "serif",
            "font.size": 8,
            "axes.titlesize": 8.3,
            "axes.labelsize": 8.3,
            "legend.fontsize": 7.2,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.48,
            "axes.edgecolor": "#848484",
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 2.1,
            "ytick.major.size": 2.1,
            "xtick.major.width": 0.45,
            "ytick.major.width": 0.45,
            "xtick.major.pad": 2.5,
            "ytick.major.pad": 2.5,
            "axes.axisbelow": True,
            "savefig.facecolor": "white",
        }
    )


def read_simulation() -> SimulationResults:
    data = {}
    with SIM_CSV.open(newline="") as f:
        for row in csv.DictReader(f):
            key = (
                row["scenario"],
                float(row["omega"]),
                int(row["N"]),
                float(row["rho"]),
                row["method"],
            )
            if (
                key in data
                or int(row["replications"]) != 500
                or row["envelope"] != "treatment_specific"
            ):
                raise ValueError(f"Unexpected simulation row: {key}")
            data[key] = (float(row["target_regret"]), 1.96 * float(row["mcse"]))
    return data


def line_style(color: str, marker: str, open_marker: bool) -> LineStyle:
    return LineStyle(
        color=color,
        marker=marker,
        linewidth=0.88,
        linestyle="--" if open_marker else "-",
        markersize=3.8 if open_marker else 3.0,
        markeredgewidth=0.72,
        markerfacecolor="none" if open_marker else color,
        markeredgecolor=color,
    )


def simulation_figure(
    data: SimulationResults, output_dir: Path, *, by_size: bool
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(5.0, 3.55), sharex=True, sharey=True)
    fig.subplots_adjust(
        left=0.135, right=0.975, top=0.804, bottom=0.133, wspace=0.13, hspace=0.32
    )
    handles = [
        Line2D([], [], **line_style(color, marker, dashed), label=label)
        for _, label, color, marker, dashed in SERIES
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.994),
        ncol=3,
        frameon=False,
        columnspacing=1.15,
        handlelength=2.05,
        handletextpad=0.45,
        labelspacing=0.22,
        borderaxespad=0.1,
    )
    x = SIZES if by_size else RHOS
    points = [(n, 1.0) for n in SIZES] if by_size else [(1000, rho) for rho in RHOS]
    for i, scenario in enumerate(SCENARIOS):
        for j, omega in enumerate(OMEGAS):
            ax = axes[i, j]
            ax.set_title(rf"Scenario {i + 1}, $\omega={['1/2', '1'][j]}$", pad=3.5)
            if by_size:
                ax.set_xscale("log")
                ax.set_xlim(345, 5800)
                ax.xaxis.set_minor_locator(NullLocator())
            else:
                ax.set_xlim(-0.12, 2.12)
            ax.set_xticks(
                x, [str(v) for v in SIZES] if by_size else ["0", "$1/2$", "1", "2"]
            )
            ax.grid(axis="y", color="#dfdfdf", linewidth=0.4)
            for method, _, color, marker, dashed in SERIES:
                series = [data[scenario, omega, n, rho, method] for n, rho in points]
                y, err = zip(*series, strict=True)
                ax.errorbar(
                    x,
                    y,
                    yerr=err,
                    elinewidth=0.62,
                    capsize=1.35,
                    capthick=0.62,
                    **line_style(color, marker, dashed),
                )
            if i == 1:
                ax.set_xlabel(
                    r"Total sample size $N$" if by_size else r"$\rho$", labelpad=2
                )
            if j == 0:
                ax.set_ylabel("Target regret", labelpad=3)
    # One scale across both figures and all four panels.
    ymax = max(v + err for v, err in data.values())
    ymax = math.ceil(ymax / 0.002) * 0.002
    axes[0, 0].set_ylim(0, ymax)
    ticks = np.arange(0, ymax + 1e-8, 0.01).tolist()
    axes[0, 0].yaxis.set_major_locator(FixedLocator(ticks))
    fig.savefig(
        output_dir
        / ("fig-simulation-size.pdf" if by_size else "fig-simulation-rho.pdf")
    )
    plt.close(fig)


def clinical_label(name: str) -> str:
    return name.replace("(R)", r" ($R$)").replace("(lower)", r" ($\underline{R}$)")


def actual_figure(output_dir: Path) -> None:
    with ACTUAL_CSV.open(newline="") as f:
        records = {r["method"]: r for r in csv.DictReader(f)}
    if set(records) != set(CLINICAL):
        raise ValueError("Unexpected Figure 5 methods")
    fig, ax = plt.subplots(figsize=(5.0, 2.75))
    fig.subplots_adjust(left=0.328, right=0.97, top=0.976, bottom=0.168)
    ax.axvline(0, color="#858585", linewidth=0.65, zorder=1)
    for i, name in enumerate(CLINICAL):
        r = records[name]
        if (
            r["reference"] != "Never alert"
            or r["seed"] != "20261203"
            or int(r["n_eval"]) != 1809
        ):
            raise ValueError(f"Unexpected primary trial data for {name}")
        y = float(r["difference"])
        lo, hi = float(r["ci_low"]), float(r["ci_high"])
        color = BLUE if name.startswith("PROWL,") else "#343c40"
        ax.errorbar(
            y,
            i,
            xerr=((y - lo,), (hi - y,)),
            fmt="o",
            color=color,
            markersize=3.3,
            markerfacecolor="white" if name.endswith("randomized") else color,
            elinewidth=0.78,
            markeredgewidth=0.72,
            capsize=2.0,
            capthick=0.7,
        )
    ax.set_yticks(range(len(CLINICAL)), [clinical_label(n) for n in CLINICAL])
    ax.set_ylim(len(CLINICAL) - 0.35, -0.65)
    bound = max(
        abs(float(row[key]))
        for row in records.values()
        for key in ("ci_low", "ci_high")
    )
    limit = math.ceil(1.06 * bound / 0.005) * 0.005
    ax.set_xlim(-limit, limit)
    ax.set_xticks(
        [-0.02, -0.01, 0, 0.01, 0.02], [r"$-0.02$", r"$-0.01$", "0", "0.01", "0.02"]
    )
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.set_xlabel("Difference in lower value from Never alert", labelpad=3)
    fig.savefig(output_dir / "fig-actual.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot Figures 3 to 5 from the simulation and ELAIA-1 result CSVs."
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figs")
    output_dir = parser.parse_args().output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    mpl.use("pgf")
    style()
    simulation = read_simulation()
    simulation_figure(simulation, output_dir, by_size=False)
    simulation_figure(simulation, output_dir, by_size=True)
    actual_figure(output_dir)


if __name__ == "__main__":
    main()
