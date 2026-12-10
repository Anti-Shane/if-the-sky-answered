"""Exploratory search-grid and ranking-loss checks on the existing Parkes dates."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from experiment import REVIEW_BUDGET, SWEEPS, assess, load_day, review, scores

FINE_SWEEPS = np.arange(-24, 25)


def grid_check(cache, day):
    """Reuse the stored injection paths and vary only the search grid."""
    entries = day["injection_ledger"]
    with np.load(cache / (day["day"] + ".npz")) as data:
        raw = data["power"][[entry["tile"] for entry in entries]]
        seconds = data["hours"] * 3600
    times = (seconds - seconds.min()) / np.ptp(seconds)
    start, drift, amplitude = (
        np.array([entry[key] for entry in entries])
        for key in ("at_bin", "sweep_bins", "amplitude")
    )
    injection = (np.arange(len(entries)), start, drift, amplitude)
    _, coarse = scores(raw, times, injection, sweeps=SWEEPS)
    _, fine = scores(raw, times, injection, sweeps=FINE_SWEEPS)
    assert np.array_equal(coarse, [entry["matched"] for entry in entries])
    weak = amplitude == amplitude.min()
    return {
        "day": day["day"],
        "coarse": int(coarse.sum()),
        "fine": int(fine.sum()),
        "weak_coarse": int(coarse[weak].sum()),
        "weak_fine": int(fine[weak].sum()),
        "gained": int((fine & ~coarse).sum()),
        "lost": int((coarse & ~fine).sum()),
    }


def pairwise_rank(day, train):
    """Use a linear logistic loss on positive/negative pairs from the same date."""
    x = np.concatenate([d["features"] for d in train])
    scaler = StandardScaler().fit(np.arcsinh(x))
    differences = []
    for group in train:
        z = scaler.transform(np.arcsinh(group["features"]))
        positive = z[group["detected"]]
        negative = z[~group["detected"]]
        differences.append((positive[:, None, :] - negative[None, :, :]).reshape(-1, z.shape[1]))
    pairs = np.concatenate(differences)
    labels = np.repeat([1, 0], len(pairs))
    # Keep total loss weight comparable to the pointwise C=1 fit.
    model = LogisticRegression(fit_intercept=False, C=len(x) / len(labels))
    model.fit(np.concatenate([pairs, -pairs]), labels)
    score = model.decision_function(scaler.transform(np.arcsinh(day["features"])))
    ids = np.arange(len(score))
    chosen = review(score, np.ones(len(score), dtype=bool), ids)[:20]
    return int(day["detected"][chosen].sum())


def ranking_comparison(coarse, fine):
    """Compare the same full pools after fitting separately for each search grid."""
    methods = ("ON/OFF rule", "Boosted trees")
    comparisons = []
    for coarse_date, fine_date in zip(coarse, fine):
        result = {"day": fine_date["day"]}
        for name in methods:
            outputs = []
            for date in (coarse_date, fine_date):
                row = next(r for r in date["rows"] if r["method"] == name
                           and r["budget"] == REVIEW_BUDGET
                           and r["background_tiles"] == date["n_tiles"] - date["n_planted"])
                outputs.append({metric: row[metric] for metric in ("reviewed", "recovered", "by_strength")})
            result[name] = dict(zip(("coarse", "fine"), outputs))
        comparisons.append(result)
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--rankings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base = json.loads(args.rankings.read_text())
    grid = [grid_check(args.data, d) for d in base]
    print("Drift-grid check:", grid, flush=True)
    days = [load_day(args.data / (d["day"] + ".npz")) for d in base]
    paired = []
    for day, recorded in zip(days, base):
        baseline = next(row["recovered"] for row in recorded["rows"]
                        if row["method"] == "Logistic" and row["budget"] == 20
                        and row["background_tiles"] == 988)
        recovered = pairwise_rank(day, [d for d in days if d is not day])
        paired.append({"day": day["name"], "pointwise": baseline, "pairwise": recovered})
    print("Pairwise ranking check:", paired, flush=True)
    fine_days = [load_day(args.data / (d["day"] + ".npz"), sweeps=FINE_SWEEPS) for d in base]
    fine_runs = [assess(day, [d for d in fine_days if d is not day]) for day in fine_days]
    assert [r["search_matches"] for r in fine_runs] == [r["fine"] for r in grid]
    end_to_end = ranking_comparison(base, fine_runs)
    print("Fixed-budget grid comparison:", end_to_end, flush=True)
    args.output.write_text(json.dumps({"grid": grid, "pairwise": paired,
                                       "end_to_end_grid": end_to_end}, indent=2) + "\n")


if __name__ == "__main__":
    main()
