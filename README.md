# benthic-ipp

Code, pre-registration documents and analysis for the study
**"Does Calibration Matter for Informative Path Planning? A Controlled Study of In-Mission Benthic Substrate Mapping"**
(Emre Aydemir; preprint in preparation).

Simulated camera-equipped AUV missions over 1 km windows of real multibeam bathymetry and backscatter from the
USGS California State Waters Mapping Program. A three-class substrate model (sparse variational GP; ensemble and
evidential variants) is learned from scratch along the track, and adaptive planners are compared with a
budget-matched lawnmower under controlled calibration, label noise, learned features and navigation drift.

## Layout

| Path | Contents |
|---|---|
| `src/benthic/` | data preparation, features, models, IPP simulator, experiment runners |
| `configs/` | data manifest and experiment configurations (absolute paths must be adapted to your machine) |
| `scripts/` | command-line entry points (`download.py`, `prepare_data.py`, `make_features.py`, `m5_run.py` … `m9_run.py`) |
| `tests/` | unit tests; tests marked `data` need the processed data |
| `docs/specs/` | dated pre-registration documents (hypotheses, tests and deviations), fixed before each experiment |
| `docs/reports/` | experiment reports |
| `docs/prompts/` | task prompts given to the coding agent |
| `paper/` | manuscript source, independent analysis scripts and the derived statistics (`paper/data/`) |

Raw data, processed rasters and per-run results are not in the repository (see `.gitignore`).

## Reproducing

```
uv sync
uv run python scripts/download.py        # USGS CSMP files listed in configs/data_manifest.yaml
uv run python scripts/prepare_data.py
uv run python scripts/make_features.py
uv run python scripts/m5_run.py --help
uv run pytest -q
```

The independent statistics behind every number in the paper can be recomputed from the run results with the scripts in
`paper/scripts/` (for example `python paper/scripts/m9_analysis.py <m5_results> <m9_results> <out_dir>`).
Python 3.11; a CUDA build of PyTorch is configured but the experiments ran on CPU.

## Use of AI tools

Experiment code was written by coding agents (Google Antigravity) from the pre-registered specifications; statistics
were recomputed independently and the text edited with Anthropic Claude. The study design, hypotheses and all reported
numbers were checked by the author.

## Data

Bathymetry, backscatter and habitat maps: U.S. Geological Survey, California State Waters Mapping Program (public domain).

## License

Code: MIT (see `LICENSE`).
