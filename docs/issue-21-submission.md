# Issue #21 · Submission for Anish

The [final report](issue-21-final.md) covers 2023–2025 same-season AAA/MLB pitch comparisons, exact four-seam misses per swing and breaking-ball chase rate, and four strikeout forecasts. Training uses 2023–2024 AAA cohorts and the following MLB seasons. The 2026 test is retrospective, with a January 1 feature cutoff and scoring on identical players.

**Unchanged results:** 798 labeled development player-seasons, 406 scored hitters, and 60 with no recorded prior MLB PA. Overall MAE was **5.908 pp** for the history-aware baseline, **6.083 pp** for pitch-enhanced ridge and **6.300 pp** for the shallow boosted-tree model. The pitch models missed the prespecified 5% improvement threshold.

## Minimal proposed PR

| Role | Files |
| --- | --- |
| Reports | `docs/issue-21-final.md`, `docs/issue-21-submission.md` |
| Offline runner and its source loader | `scripts/analyze_issue21_final.py`, `scripts/analyze_strikeout.py` |
| Models, exact splits and small scoring helpers | `callup/strikeout.py`, `callup/strikeout_original.py`, `callup/strikeout_review.py` |
| Historical protocol and compact input checksums | `validation/references/strikeout_original_spec_v1.json`, `validation/references/strikeout_original_inputs_v1.json` |
| Focused tests | `tests/test_strikeout_original.py` |

The final runner imports Python's standard library, NumPy, pandas, the tracked `callup/statsapi.py`, and the analysis files listed above. The original baseline and exact model code use scikit-learn and the tracked event vocabulary in `scripts/features_basic.py`. The source loader imports the tracked `callup/ingest.py`, which uses pandas and the cache client. The small scoring module holds the existing matched outcome join and influence/bootstrap calculations. No Phase 2–6 exploratory module or intermediate export is needed. The historical freeze remains unchanged as the record of the earlier run. The new checksum manifest verifies the compact inputs and the historical freeze itself.

## Offline reproduction

Use Python 3.11 or newer and the repository analysis dependencies. The verified environment was Python **3.13.0**, NumPy **2.5.5**, pandas **3.1.2**, SciPy **1.18.1** (via scikit-learn), and scikit-learn **1.9.1**. Test tools were pytest **9.2.0** and Ruff **0.17.6**. Byte-level checks were verified in that environment.

### Compact frozen inputs

Copy the following three files to `data/processed/strikeout-original-inputs-v1/` through an approved data channel. The total is **232,354 bytes (about 227 KiB)**. The bundle contains counts and aggregates. It omits player names, pitch-level records, intermediate experiment exports and fitted predictions.

| File | Contents | Bytes |
| --- | --- | ---: |
| `hitter_inputs.csv` | Player-season keys, AAA and prior MLB K/PA, development outcomes, and exact AAA pitch counts. All 2025 MLB labels are blank here. | 187,555 |
| `pitch_type_comparison_2023_2025.csv` | Frozen side-by-side pitch aggregates, counts and measurement denominators | 24,958 |
| `outcomes_2026.csv` | MLB K and PA for the 895 frozen forecast keys, read after forecasts are saved | 19,841 |

The bundle was extracted locally from the original completed Issue #21 run without fitting. Its [SHA-256 checksums](../validation/references/strikeout_original_inputs_v1.json) are checked during reproduction. An authorized collaborator can provide exact copies through an approved team channel and place them at the local path above. The files are ignored by Git. The [dataset card](dataset-card.md) records unresolved source redistribution clearance. Keep these CSVs out of the PR unless the team confirms permission covers the intended recipients and distribution. A fresh clone by itself lacks them. An isolated copy of only the proposed runtime source, already-tracked helper files and the compact bundle successfully reproduced all eight outputs offline. The same isolated copy produced a missing-input error before the bundle was added.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/analyze_issue21_final.py
```

The default writes to `data/processed/strikeout-original-final-v1-review/`. The runner requires a new output directory on each invocation. Use `--output data/processed/strikeout-original-final-v1-review-team` for a separate reviewer run. With the original completed outputs already in the worktree, `--export-inputs --output data/processed/strikeout-original-inputs-v1-team` extracts the compact bundle without fitting. Pass `--inputs data/processed/strikeout-original-inputs-v1-team` to use that copy. `--prepare-only` still fits on the development labels and leaves the separate 2026 scoring file unopened.

### Source-cache reproduction

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/analyze_issue21_final.py --raw --output data/processed/strikeout-original-final-v1-review-raw-team
```

This path rebuilds the compact inputs in memory, verifies their hashes, and then produces the same final outputs. It needs no old analysis exports and no pre-built bundle. Its source inventory is:

- **Tracked in `data/shared/pitches/`** — `aaa_2023.csv.gz`, `aaa_2024.csv.gz`, and `mlb_2023.csv.gz` through `mlb_2025.csv.gz`.
- **Ignored in `data/raw/AAA/`** — 152 scheduled 2025 dates of daily gzip files (about 171 MiB).
- **Ignored in `data/cache/`** — 2025 AAA schedule `3bc40c982c99b42deaf2.json` and the 2025 AAA/AA/A+/A team maps `a7f94d75e26214ca7b19.json`, `af7d2583d7f3e786bb55.json`, `7ce093432dedb627a99a.json`, and `63dec81170865ac3ea15.json`.
- **Ignored in `data/cache/strikeout/`** — cached `playerPool=ALL` season hitting responses, including pagination, for AAA 2023–2025 and MLB 1990–2026. The 2026 regular-season schedule is `a4d1f84279fa76784872.json` and batting response is `df510687057669af9b44.json`. Those two are accessed only when scoring. The raw route independently confirms 2,430 finalized games and 751 complete official batting splits.

## Verification and review outputs

**42 targeted tests passed and Ruff passed.** The raw-cache and compact runs matched all eight generated files byte for byte. Both pitch tables and the full evaluation JSON also matched the historical run byte for byte. Every matched A–D forecast value was exactly equal to the historical forecast. The new hitter and forecast exports carry fewer unrelated columns. No historical output was replaced.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/pytest tests/test_strikeout_original.py tests/test_strikeout.py tests/test_ingest.py tests/test_cohort.py
.venv/bin/ruff check callup/strikeout_original.py callup/strikeout_review.py callup/strikeout.py scripts/analyze_issue21_final.py scripts/analyze_strikeout.py tests/test_strikeout_original.py
diff -qr data/processed/strikeout-original-final-v1-review data/processed/strikeout-original-final-v1-review-raw-team
```

Generated review files are the 2025 and 2023–2025 pitch-type comparisons, AAA hitter splits, development report, pre-scoring manifest, pre-scoring forecasts, player scores, and evaluation JSON. Keep them and duplicate run directories local. Earlier exploratory work, the profile pilot, the browser preview, and their artifacts are outside the focused PR and remain in the worktree.

The review is ready from the report and frozen results. Independent reproduction requires access to either the compact bundle or the specified caches. Earlier project work already inspected the 2026 outcomes, so this is a retrospective evaluation conditional on subsequent MLB PA. Historical coverage starts in 1990.

## Draft PR

**Title:** Complete Issue #21 strikeout forecasting analysis

**Description:** Adds the 2023–2025 AAA/MLB pitch comparison and evaluates exact four-seam whiff and breaking-ball chase rates on a retrospective 2026 cohort. The history-aware baseline led at 5.908 pp MAE across 406 hitters. Includes the frozen protocol, results, and two verified offline reproduction paths. A fresh clone requires the compact input bundle or the specified raw caches.
