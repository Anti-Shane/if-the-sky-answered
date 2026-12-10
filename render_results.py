"""Generate the report table and budget figure from the recorded evaluations."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
DAYS = json.loads((ROOT / "rankings.json").read_text())
NAMES = ["Target only", "ON/OFF rule", "Target minus reference", "Logistic",
         "RBF SVM", "Boosted trees", "Logistic without OFF"]


def result(day, method, budget=20, background=None):
    rows = day["rows"]
    if background is None:
        background = max(row["background_tiles"] for row in rows)
    return next(row for row in rows if row["method"] == method and
                row["background_tiles"] == background and row["budget"] == budget)


def table():
    draws = json.loads((ROOT / "robustness.json").read_text())["draws"]
    def draw_summary(name):
        values = [d["matched_length"] if name == "matched length" else
                  d["cells"]["1024/20"][name] for d in draws]
        return f"{np.mean(values):.2f} ({min(values)}--{max(values)})"

    columns = "l" + "r" * (len(DAYS) + 2)
    headings = " & ".join(day["day"].removeprefix("parkes-").removeprefix("2025-") for day in DAYS)
    lines = [
        r"\begin{table}[h!]", r"\centering\small",
        r"\caption{Injected signals recovered with up to 20 reviews per held-out date. "
        r"Date columns and totals use the original draw (36 injections per date). The last column gives the mean and range of three-date totals over 20 draws on the same backgrounds. The ceiling counts search matches before ranking.}",
        rf"\begin{{tabular}}{{{columns}}}", r"\toprule",
        rf"Ranking & {headings} & Total & Mean (range) \\", r"\midrule",
    ]
    for name in NAMES:
        cells = [result(day, name)["recovered"] for day in DAYS]
        lines.append(" & ".join([name, *map(str, cells), str(sum(cells)), draw_summary(name)]) + r" \\")
    matched_length = []
    for day in DAYS:
        occupied = result(day, "ON/OFF rule")["reviewed"]
        matched_length.append(sum(
            entry["matched"] and 1 <= entry["rank"]["Boosted trees"] <= occupied
            for entry in day["injection_ledger"]
        ))
    hybrid = [result(day, "Rule then boosting")["recovered"] for day in DAYS]
    lines.append(r"\midrule")
    for label, cells in [("Boosted trees, cut to rule length", matched_length),
                         ("Rule with boosted fill (post hoc)", hybrid)]:
        lines.append(" & ".join([label, *map(str, cells), str(sum(cells)),
                                   draw_summary("matched length" if cells is matched_length else "Rule then boosting")]) + r" \\")
    cells = [day["search_matches"] for day in DAYS]
    lines.extend([
        r"\midrule",
        " & ".join(["Search ceiling", *map(str, cells), str(sum(cells)), "---"]) + r" \\",
        r"\bottomrule", r"\end{tabular}", r"\end{table}",
    ])
    (ROOT / "results_table.tex").write_text("\n".join(lines) + "\n")


def plot():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
        "axes.spines.right": False, "text.color": "#271c2b", "axes.labelcolor": "#271c2b",
        "axes.titleweight": "bold", "axes.axisbelow": True,
    })
    colors = {"Target only": "#747386", "ON/OFF rule": "#ba7e34",
              "Target minus reference": "#387c79", "Logistic": "#683459", "RBF SVM": "#3e6397", "Boosted trees": "#8f4839"}
    budgets = [5, 10, 20, 40]
    pools = sorted({row["background_tiles"] for row in DAYS[0]["rows"]})
    denominator = sum(day["n_planted"] for day in DAYS)
    trial_sizes = [DAYS[0]["n_planted"] + n for n in pools]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.75), layout="constrained")
    for marker, (name, color) in zip("os^DPX", colors.items()):
        left = [sum(result(day, name, k)["recovered"] for day in DAYS) for k in budgets]
        right = [sum(result(day, name, background=n)["recovered"] for day in DAYS) for n in pools]
        axes[0].plot(budgets, np.array(left) / denominator * 100,
                     label=name, color=color, marker=marker, lw=1.5, ms=4)
        axes[1].plot(trial_sizes, np.array(right) / denominator * 100,
                     color=color, marker=marker, lw=1.5, ms=4)
    draws = json.loads((ROOT / "robustness.json").read_text())["draws"]
    panels = [(axes[0], budgets, [f"{trial_sizes[-1]}/{k}" for k in budgets]),
              (axes[1], trial_sizes, [f"{n}/20" for n in trial_sizes])]
    for axis, ticks, keys in panels:
        curves = np.array([[draw["cells"][key]["Boosted trees"] for key in keys]
                           for draw in draws]) * (100 / denominator)
        axis.fill_between(ticks, curves.min(axis=0), curves.max(axis=0),
                          color=colors["Boosted trees"], alpha=0.15, linewidth=0)
    search_counts = [day["search_matches"] for day in DAYS]
    search_ceiling = 100 * sum(search_counts) / denominator
    for axis in axes:
        axis.grid(axis="y", color="#eae4eb", linewidth=0.6)
        axis.set_ylim(0, min(105, max(search_ceiling, 30) + 7))
        axis.axhline(search_ceiling, color="#938497", linewidth=1.1, ls=":",
                     label="Search limit", zorder=0)

    budget_grid = np.arange(budgets[0], budgets[-1] + 1)
    budget_ceilings = [sum(min(k, n) for n in search_counts) for k in budget_grid]
    axes[0].plot(budget_grid, 100 * np.array(budget_ceilings) / denominator,
                 color="#302a38", linewidth=1, ls="--", label="Search and review limit", zorder=0)
    primary_ceiling = 100 * sum(min(20, n) for n in search_counts) / denominator
    axes[1].axhline(primary_ceiling, color="#302a38", linewidth=1, ls="--", zorder=0)
    axes[0].set(xlabel="Review slots per date", ylabel="Injected signals recovered (%)", xticks=budgets,
                title="A  Change the review budget")
    axes[1].set(xlabel="Candidates per date (log scale)",
                title="B  Add background candidates")
    axes[1].set_xscale("log")
    axes[1].set_xticks(trial_sizes, [str(value) for value in trial_sizes])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="outside lower center", ncol=4, fontsize=7.5)
    fig.savefig(ROOT / "budget_curves.pdf", bbox_inches="tight")


def plot_track_example(cache):
    """Show the first target/reference pair for the July 31 track used in the text."""
    day = next(day for day in DAYS if day["day"] == "parkes-2025-07-31")
    track = next(item for item in day["injection_ledger"] if item["tile"] == 250)
    with np.load(cache / (day["day"] + ".npz")) as data:
        raw = data["power"][track["tile"], :2].astype(float)
        seconds = data["hours"] * 3600
        channel_hz = float(data["channel_hz"])

    median = np.median(raw, axis=-1, keepdims=True)
    scale = 1.4826 * np.median(abs(raw - median), axis=-1, keepdims=True)
    power = (raw - median) / scale
    elapsed = (seconds[:2] - seconds.min()) / np.ptp(seconds)
    start = track["at_bin"]
    centers = start + track["sweep_bins"] * elapsed
    channels = np.arange(power.shape[-1])
    power[0] += track["amplitude"] * np.sinc(channels - centers[0, :, None]) ** 2

    window = slice(round(start) - 8, round(start) + 9)
    offset = channel_hz * (channels[window] - start)
    step = seconds[0, 1] - seconds[0, 0]
    duration = step * power.shape[1]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.15), sharey=True, layout="constrained")
    extent = (offset[0] - channel_hz / 2, offset[-1] + channel_hz / 2, 0, duration)
    titles = ("Target scan with injection", "Nearby reference scan")
    for scan, (axis, title) in enumerate(zip(axes, titles)):
        mesh = axis.imshow(power[scan, :, window], cmap="magma", origin="lower", aspect="auto",
                           extent=extent, interpolation="nearest", vmin=-1, vmax=4.5)
        axis.plot((centers[scan] - start) * channel_hz + 4.0,
                  seconds[scan] - seconds[scan, 0] + step / 2,
                  color="#c6e7ed", alpha=0.8, lw=0.85, ls=(0, (2, 3)))
        axis.set(title=title, xlabel="Frequency offset (Hz)", xticks=[-12, 0, 12])
    axes[0].set_ylabel("Seconds from scan start")
    fig.colorbar(mesh, ax=axes, label="Standardized power", ticks=[-1, 0, 2, 4], pad=0.025)
    fig.savefig(ROOT / "parkes_track.pdf", bbox_inches="tight")
    plt.close(fig)

    # Reuse the plotted data for the title image. The report identifies it as an injection.
    fig = plt.figure(figsize=(3.0, 0.9), facecolor="#17243d")
    axis = fig.add_axes((0, 0, 1, 1))
    axis.imshow(power[0, :, window].T, cmap="magma", origin="lower", aspect="auto",
                interpolation="nearest", vmin=-1, vmax=4.5)
    axis.set_axis_off()
    fig.savefig(ROOT / "cover_trace.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spectra", type=Path, help="Cache directory used for the Parkes track figure")
    args = parser.parse_args()
    table()
    plot()
    if args.spectra is not None:
        plot_track_example(args.spectra)
