"""Measure fixed-budget recovery of planted tracks on held-out observing dates."""
import argparse
from heapq import nsmallest
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

TILE = 256
STARTS = np.arange(28, TILE - 28)
SWEEPS = np.arange(-24, 25, 3)
FEATURES = ["target", "reference_max", "target_min", "target_spread", "contrast"]
BUDGETS = [5, 10, 20, 40]
STRENGTHS = np.array([0.75, 1.5, 3.0])
REVIEW_BUDGET = 20


def scores(spectra, times, injection=None, *, add_signal=True, sweeps=SWEEPS, off_fraction=0.0):
    """Return one candidate per tile and flag matches to injected trajectories."""
    median = np.median(spectra, axis=-1, keepdims=True)
    scale = 1.4826 * np.median(abs(spectra - median), axis=-1, keepdims=True)
    if np.any(~np.isfinite(scale)) or np.any(scale <= 0):
        raise ValueError("Invalid local noise scale. Check raw spectra.")
    power = (spectra - median) / scale
    if injection is not None and add_signal:
        tiles, start, sweep, amplitudes = injection
        centers = start[:, None, None] + sweep[:, None, None] * times
        profile = np.sinc(np.arange(TILE) - centers[..., None]) ** 2
        power[tiles[:, None], np.arange(0, 6, 2)] += (
            amplitudes[:, None, None, None] * profile[:, ::2]
        )

        if np.any(off_fraction):
            off_amplitudes = amplitudes * off_fraction
            power[tiles[:, None], np.arange(1, 6, 2)] += (
                off_amplitudes[:, None, None, None] * profile[:, 1::2]
            )

    offsets = np.rint(times[..., None] * sweeps).astype(int)
    columns = STARTS + offsets[..., None]
    row = np.arange(power.shape[2])
    by_scan = np.stack([
        power[:, scan, row[:, None, None], columns[scan]].sum(axis=1) / np.sqrt(len(row))
        for scan in range(6)
    ], axis=1)
    target_grid = by_scan[:, ::2].mean(axis=1) * np.sqrt(3)
    sweep_index, start_index = np.unravel_index(
        target_grid.reshape(len(spectra), -1).argmax(axis=1), target_grid.shape[1:]
    )
    tile = np.arange(len(spectra))
    chosen = by_scan[tile, :, sweep_index, start_index]
    on = chosen[:, ::2]
    off = np.maximum.reduce([
        by_scan[tile, :, sweep_index, np.clip(start_index + dx, 0, len(STARTS) - 1)][:, 1::2]
        for dx in [-1, 0, 1]
    ])
    target = target_grid[tile, sweep_index, start_index]
    reference = off.max(axis=1)
    context = np.column_stack([
        target, reference, on.min(axis=1), on.std(axis=1), target - np.sqrt(3) * reference
    ])
    matched = np.zeros(len(spectra), dtype=bool)
    if injection is not None:
        tiles, start, sweep, _ = injection
        start_error = STARTS[start_index[tiles]] - start
        end_error = start_error + sweeps[sweep_index[tiles]] - sweep
        matched[tiles] = (abs(start_error) <= 2) & (abs(end_error) <= 2)
    return context, matched


def read_epoch(path):
    with np.load(path) as data:
        raw = data["power"]
        time = data["hours"] * 3600
        frequencies = data["tile_mhz"]
        channel_hz = float(data["channel_hz"])
        source_urls = data["urls"].tolist()
    span = np.ptp(time)
    return dict(name=path.stem, raw=raw, times=(time - time.min()) / span,
                time_span=span, tile_mhz=frequencies, channel_hz=channel_hz,
                source_urls=source_urls)


def background_scores(epoch, sweeps):
    raw = epoch["raw"]
    return np.concatenate([
        scores(raw[first:first + 128], epoch["times"], sweeps=sweeps)[0]
        for first in range(0, len(raw), 128)
    ])


def simulate_day(epoch, background, seed_offset=0, *, sweeps=SWEEPS):
    # Scoring is local to each window. Recompute only those with new power.
    raw = epoch["raw"]
    times = epoch["times"]
    date_seed = int(epoch["name"].removeprefix("parkes-").replace("-", ""))
    rng = np.random.default_rng(3289 + date_seed + seed_offset)
    tiles = rng.permutation(len(raw))
    planted, extra = tiles[:36], tiles[36:]
    strength_ids = np.tile(np.arange(3), 12)
    rng.shuffle(strength_ids)
    start = rng.uniform(46, TILE - 46, len(planted))
    sweep = rng.uniform(-22, 22, len(planted))
    injection = (np.arange(len(planted)), start, sweep, STRENGTHS[strength_ids])
    injected_raw = raw[planted]
    planted_scores, matches = scores(injected_raw, times, injection, sweeps=sweeps)
    _, background_matches = scores(injected_raw, times, injection, add_signal=False, sweeps=sweeps)
    features = background.copy()
    features[planted] = planted_scores
    detected = np.zeros(len(raw), dtype=bool)
    detected[planted] = matches
    tiers = np.full(len(raw), -1, dtype=int)
    tiers[planted] = strength_ids
    return dict(name=epoch["name"], features=features, detected=detected, tiers=tiers,
                planted=planted, extra=extra, start=start, sweep=sweep,
                background_matches=background_matches,
                tile_mhz=epoch["tile_mhz"], integration_rows=raw.shape[2],
                scan_span_minutes=float(epoch["time_span"] / 60),
                max_search_drift_hz_s=float(np.max(np.abs(sweeps)) * abs(epoch["channel_hz"])
                                            / epoch["time_span"]),
                channel_hz=epoch["channel_hz"], source_urls=epoch["source_urls"])


def load_day(path, seed_offset=0, *, sweeps=SWEEPS):
    epoch = read_epoch(path)
    return simulate_day(epoch, background_scores(epoch, sweeps), seed_offset, sweeps=sweeps)


def review(scores, eligible, ids):
    allowed = ids[eligible[ids]]
    return allowed[np.lexsort((allowed, -scores[allowed]))]


def assess(day, training):
    x = day["features"]
    train_x = np.concatenate([d["features"] for d in training])
    train_y = np.concatenate([d["detected"] for d in training])
    # Heavy tails in power are compressed before fitting or standardizing.
    transform = np.arcsinh
    linear = make_pipeline(StandardScaler(), LogisticRegression(C=1, class_weight="balanced"))
    svm = make_pipeline(StandardScaler(), SVC(C=1, gamma="scale", class_weight="balanced"))
    trees = HistGradientBoostingClassifier(
        max_iter=80, learning_rate=0.08, max_leaf_nodes=7, min_samples_leaf=15,
        l2_regularization=1, class_weight="balanced", random_state=0, early_stopping=False,
    )
    without_off = make_pipeline(StandardScaler(), LogisticRegression(C=1, class_weight="balanced"))
    for model in (linear, svm, trees):
        model.fit(transform(train_x), train_y)
    target_columns = [0, 2, 3]
    without_off.fit(transform(train_x[:, target_columns]), train_y)

    all_eligible = np.ones(len(x), dtype=bool)
    gate = (x[:, 2] >= 3) & (x[:, 1] < 3)
    tree_scores = trees.decision_function(transform(x))
    # Disjoint score intervals ensure that all eligible rule entries come first.
    # Within each interval, the original score order is preserved.
    rule_first = np.where(gate, 1 + np.arctan(x[:, 0]) / np.pi, np.arctan(tree_scores) / np.pi)
    predictions = {
        "Target only": (x[:, 0], all_eligible),
        "ON/OFF rule": (x[:, 0], gate),
        "Target minus reference": (x[:, 4], all_eligible),
        "Logistic": (linear.decision_function(transform(x)), all_eligible),
        "RBF SVM": (svm.decision_function(transform(x)), all_eligible),
        "Boosted trees": (tree_scores, all_eligible),
        "Rule then boosting": (rule_first, all_eligible),
        "Logistic without OFF": (without_off.decision_function(transform(x[:, target_columns])), all_eligible),
    }
    matched = day["detected"]
    tiers = day["tiers"]
    pools = [min(n, len(day["extra"])) for n in [64, 256, len(day["extra"])]]
    pools = sorted(set(pools))
    rows = []
    ledger = []
    for n in pools:
        ids = np.r_[day["planted"], day["extra"][:n]]
        for name, (priority, eligible) in predictions.items():
            # Keep only the review budget while consuming scores. Compare with
            # the full sort used to retain the audit ranks.
            shortlist = np.array(nsmallest(max(BUDGETS), (i for i in ids if eligible[i]),
                                          key=lambda i: (-priority[i], i)), dtype=int)
            if not np.array_equal(shortlist, review(priority, eligible, ids)[:max(BUDGETS)]):
                raise ValueError("Streaming and full-sort review orders differ.")
            for k in BUDGETS:
                picked = shortlist[:k]
                rows.append(dict(background_tiles=n, method=name, budget=k, reviewed=len(picked),
                                 recovered=int(matched[picked].sum()),
                                 by_strength=[int(matched[picked[tiers[picked] == j]].sum()) for j in range(3)]))
            if n == pools[-1]:
                ordered = review(priority, eligible, ids)
                positions = np.zeros(len(x), dtype=int)
                positions[ordered] = np.arange(1, len(ordered) + 1)
                ledger.append(positions)
    gate_checks = []
    for threshold in (2, 3, 4):
        eligible = (x[:, 2] >= threshold) & (x[:, 1] < threshold)
        picked = review(x[:, 0], eligible, np.arange(len(x)))[:REVIEW_BUDGET]
        gate_checks.append({"threshold": threshold, "eligible": int(eligible.sum()),
                            "reviewed": len(picked), "recovered": int(matched[picked].sum())})
    records = []
    for index, tile in enumerate(day["planted"]):
        records.append(dict(tile=int(tile), tile_mhz=float(day["tile_mhz"][tile]),
                            amplitude=float(STRENGTHS[tiers[tile]]), at_bin=float(day["start"][index]),
                            sweep_bins=float(day["sweep"][index]), matched=bool(matched[tile]),
                            matched_before_injection=bool(day["background_matches"][index]),
                            features=dict(zip(FEATURES, x[tile].tolist())),
                            rank={method: int(position[tile]) for method, position in zip(predictions, ledger)}))
    return dict(day=day["name"], n_tiles=len(x), n_planted=len(day["planted"]),
                search_matches=int(sum(matched)),
                background_matches=int(sum(day["background_matches"])),
                search_by_strength=[int(sum(matched & (tiers == j))) for j in range(3)],
                **{k: day[k] for k in ["integration_rows", "scan_span_minutes",
                                       "channel_hz", "max_search_drift_hz_s", "source_urls"]},
                gate_checks=gate_checks, rows=rows, injection_ledger=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = sorted(args.data.glob("parkes-*.npz"))
    if len(paths) < 2:
        raise ValueError("At least two independent observing dates are required.")
    days = [load_day(path) for path in paths]
    result = [assess(day, [d for d in days if d is not day]) for day in days]
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for day in result:
        full = max(row["background_tiles"] for row in day["rows"])
        summary = {row["method"]: (row["recovered"], row["reviewed"]) for row in day["rows"]
                   if row["background_tiles"] == full and row["budget"] == REVIEW_BUDGET}
        print(day["day"], day["n_tiles"], day["search_matches"], day["search_by_strength"], summary)


if __name__ == "__main__":
    main()
