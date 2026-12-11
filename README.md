# If the Sky Answered

Shane Tao · Advanced Machine Learning · MSc DSBA · 2026–2027

This project compares narrowband radio candidate rankings under a fixed follow-up budget. It injects known tracks into three public Parkes observations and evaluates each ranking on a held-out date. A separate MeerKAT archive count measures the volume of raw triggers.

## Notebook

[Read the executed notebook](If_the_Sky_Answered.ipynb) · [Run in Colab](https://colab.research.google.com/github/Anti-Shane/if-the-sky-answered/blob/main/If_the_Sky_Answered.ipynb)

The notebook reads the saved results. It can run from a downloaded repository or fetch its project files from GitHub in Colab. Open the notebook in the repository directory if running locally. The default analysis needs NumPy and Matplotlib.

## Full replay

Use Python 3.12 or newer. The report results were generated with Python 3.14.3. From an extracted [GitHub download](https://github.com/Anti-Shane/if-the-sky-answered/archive/refs/heads/main.zip), run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

python fetch_spectra.py --data data
curl -fL https://bldata.berkeley.edu/ATLAS/MeerKAT/atlas_hits_2025_11.json.gz -o data/atlas_hits_2025_11.json.gz
mkdir -p replay
python audit_archive.py data/atlas_hits_2025_11.json.gz replay/archive_counts.json
python experiment.py --data data --output replay/rankings.json
python followup.py --data data --rankings replay/rankings.json --output replay/followup_results.json
python robustness.py --data data --output replay/robustness.json

python - <<'PY'
import json
from pathlib import Path

for name in ('archive_counts.json', 'rankings.json', 'followup_results.json', 'robustness.json'):
    recorded = json.loads(Path(name).read_text())
    replayed = json.loads((Path('replay') / name).read_text())
    assert recorded == replayed, f'Results differ in {name}'
    print(f'{name}: matched')
PY
```

The [Breakthrough Listen archive](https://bldata.berkeley.edu/ATLAS/) supplies the observations. The fetcher retrieves bounded frequency and time slices and stores about 100 MB per Parkes date. HDF5 chunks, network speed and compute affect replay time. On macOS, if the Python runtime needs the system CA file, use `export SSL_CERT_FILE=/etc/ssl/cert.pem` when that file exists.

If the archive times out, rerun `python fetch_spectra.py --data data`. Completed dates are kept. To retry a single date, add `--epoch YYYY-MM-DD`.

To regenerate the table and figures from the recorded results and downloaded spectra, run `python render_results.py --spectra data`.

## What the outputs measure

| File | Contents |
| --- | --- |
| `rankings.json` | Original draw with the candidate rankings, review budgets, rule-threshold sensitivity and injection ledger. |
| `followup_results.json` | Drift-grid checks, end-to-end reranking after changing the grid, and the pairwise ranking comparison. |
| `robustness.json` | Twenty paired injection draws on the same recorded backgrounds, reference-leakage stress test, and quiet-reference counts by target-score band. |
| `archive_counts.json` | Counts of MeerKAT triggers by archive block. |

The reported recoveries are simulated tracks in real Parkes backgrounds. The three dates share a single frequency slice. The hybrid review policy was designed after examining those dates. The independent MeerKAT archive provides workload context.

## Author contribution and AI use

Shane Tao selected and directed the project, shaped the research question and report, and reviewed the experimental comparisons and claims. OpenAI Codex assisted with research, mathematics, experimental design, code, analysis, interpretation and drafting. Google Gemini and Anthropic Claude edited prose and proposed methodological checks.
