"""Resample injections on fixed dates; stress the fixed gate with reference leakage."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiment import (REVIEW_BUDGET, STRENGTHS, SWEEPS, assess, background_scores,
                        read_epoch, scores, simulate_day)
from followup import FINE_SWEEPS


def leakage_test(day, data):
    ids = day["planted"]
    tiers = day["tiers"][ids]
    rng = np.random.default_rng(108)
    exposed = np.zeros(len(ids), dtype=bool)
    for tier in np.unique(tiers):
        exposed[rng.choice(np.flatnonzero(tiers == tier), 6, replace=False)] = True
    with np.load(data / (day["name"] + ".npz")) as cache:
        seconds = cache["hours"] * 3600
        raw = cache["power"][ids]
    times = (seconds - seconds.min()) / np.ptp(seconds)
    inj = (np.arange(len(ids)), day["start"], day["sweep"], STRENGTHS[tiers])
    clean = day["features"][ids]
    altered, y = scores(raw, times, inj, off_fraction=0.5 * exposed)
    assert np.array_equal(y, day["detected"][ids]) and np.allclose(clean[:, 0], altered[:, 0])
    before = exposed & y & (clean[:, 2] >= 3) & (clean[:, 1] < 3)
    after = before & (altered[:, 1] < 3)
    return dict(exposed=int(exposed.sum()), matched=int((exposed & y).sum()),
                eligible_before=int(before.sum()), eligible_after=int(after.sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = []
    baseline = json.loads(Path(__file__).with_name("rankings.json").read_text())
    epochs = [read_epoch(args.data / (date["day"] + ".npz")) for date in baseline]
    coarse = [background_scores(epoch, SWEEPS) for epoch in epochs]
    fine = [background_scores(epoch, FINE_SWEEPS) for epoch in epochs]
    for seed in range(20):
        days = [simulate_day(epoch, background, seed) for epoch, background in zip(epochs, coarse)]
        runs = [assess(day, [d for d in days if d is not day]) for day in days]
        if seed == 0:
            assert runs == baseline
            leakage = [leakage_test(d, args.data) for d in days]
            x = np.concatenate([d["features"] for d in days])
            y = np.concatenate([d["detected"] for d in days])
            strata = []
            for lo, hi in [(0, 5), (5, 10), (10, np.inf)]:
                band = (x[:, 0] < hi) & ((x[:, 0] >= lo) if lo else True)
                strata.append([[int((band & (y == label) & (x[:, 1] < 3)).sum()),
                                int((band & (y == label)).sum())] for label in [1, 0]])
        cells = {}
        matched_length = 0
        for day in runs:
            rows = day["rows"]
            occupied = next(r["reviewed"] for r in rows if r["method"] == "ON/OFF rule"
                            and r["budget"] == 20 and r["background_tiles"] == 988)
            matched_length += sum(i["matched"] and 0 < i["rank"]["Boosted trees"] <= occupied
                                  for i in day["injection_ledger"])
            for r in rows:
                key = f'{r["background_tiles"] + 36}/{r["budget"]}'
                methods = cells.setdefault(key, {})
                name = r["method"]
                methods[name] = methods.get(name, 0) + r["recovered"]
        fine_days = [simulate_day(epoch, background, seed, sweeps=FINE_SWEEPS)
                     for epoch, background in zip(epochs, fine)]
        fine_recovery = {}
        for day in fine_days:
            run = assess(day, [d for d in fine_days if d is not day])
            for row in run["rows"]:
                if row["budget"] == REVIEW_BUDGET and row["background_tiles"] == len(day["extra"]):
                    method = row["method"]
                    fine_recovery[method] = fine_recovery.get(method, 0) + row["recovered"]
        records.append(dict(seed_offset=seed, cells=cells, matched_length=matched_length,
                            fine_recovery=fine_recovery))
        print("Completed draw", seed + 1, flush=True)
    args.output.write_text(json.dumps(dict(draws=records, leakage=leakage,
                                           quiet_by_target_band=strata), indent=2) + "\n")


if __name__ == "__main__":
    main()
