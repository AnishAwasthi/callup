# Player summaries (issue #10)

A local Hugging Face language model turns one player-season's statistics and saved model prediction into three short sections: **Strengths**, **Concerns** and **MLB outlook**. The language model only describes the supplied facts. The prediction itself comes from #4's saved run (`scripts/train_models.py`).

The summary appears at the top of the **Scouting report** tab on the dashboard's Player Profiles page. The key-statistics strip sits directly above it.

Reports are generated before the demo and saved in ignored `data/processed/player_reports/`. The app only loads them: no model runs while someone is browsing, and there are no paid API calls.

## Setup

```bash
pip install -r requirements-lock.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or the CUDA build from pytorch.org
pip install -r requirements-llm.txt
hf download Qwen/Qwen2.5-1.5B-Instruct            # about 3 GB, cached outside the project
```

Default model: `Qwen/Qwen2.5-1.5B-Instruct` (Apache-2.0). It runs on a laptop CPU, or in fp16 on a 4 GB GPU. Pin the commit you used with `--llm-revision <sha>`; the model card lists commits under "Files and versions". Fallback: `HuggingFaceTB/SmolLM2-1.7B-Instruct` (Apache-2.0).

## Generate

```bash
python scripts/combine_features.py --rebuild         # #8's player_features.csv, which the profile shows
python scripts/train_models.py                       # #4's saved predictions + metrics
python scripts/generate_player_reports.py --player-id <id> --season 2024 --llm-revision <sha>
python scripts/generate_player_reports.py --llm-revision <sha>          # every row with a saved prediction
python scripts/generate_player_reports.py --all --llm-revision <sha>    # all 926 player-seasons (hours on CPU)
python scripts/generate_player_reports.py --player-id <id> --season 2024 --print-prompt   # no model needed
```

Reruns skip reports whose inputs are unchanged; `--force` regenerates them anyway.

## Facts

The facts come from the dashboard's own table (`dashboard_analytics.load_data()`), with its formatting, so every number in a summary is one the profile page shows. The reasoning is done in code, not by the language model:

- **Statistics:** batting average, home runs, strikeout rate, walk rate, contact rate, hard-hit rate, and average and 90th-percentile exit velocity, with the percentiles from the profile's "Relative performance" chart (`dashboard_analytics.percentiles`). The comparison group is same-season study hitters with at least 100 Triple-A plate appearances (the chart's default benchmark). As on the chart, a higher strikeout-rate percentile means fewer strikeouts. Swing rate is left out because "swing" is a rejected topic.
- **Sorting:** a statistic at or above the 60th percentile is listed under Strengths and one at or below the 40th under Concerns. Statistics in between are not given to the model. Each listed statistic carries a plain-words direction, such as "strikes out less often than most study hitters".
- **Prediction:** the saved prediction and baseline, and how they compare in words ("slightly below" when within .005). The observed MLB wOBA is not given to the model; the MLB outcomes tab shows it.
- **Context:** the player's name, season and plate appearances, and a note when the player is below the benchmark. Group medians, other counts and the limitations are not in the prompt; the limitations are shown under every summary.

`--input <csv>` reads one table instead of the dashboard's files; the table must hold the same columns.

Each report `{player_id}_{season}.json` records:
- the exact facts supplied and the prompt messages
- the model id and resolved revision, plus the generation settings and library versions
- the check results and a fingerprint

`manifest.json` records the run.

**Generation settings:**
- greedy decoding (`do_sample=False`)
- `max_new_tokens=350`
- `repetition_penalty=1.05`
- seed 0
- fp16 on CUDA, fp32 on CPU

The prompt is in `callup/player_summary.py` (`SYSTEM_PROMPT`, the `EXAMPLE_*` worked example, `PROMPT_VERSION`). The facts are written as plain sentences under labels that match the headings, and one worked example for an invented hitter comes first: the small model copies the layout it is shown, so a bulleted fact list produced bulleted answers. A test checks that the worked example itself passes the factual checks.

## Factual checks

A report is shown only when all of these hold:

- **Exact headings.** All three headings are present, in order.
- **Plain sentences.** No bullet points or lists.
- **Numbers beside their own statistic.** Each sentence is checked on its own. A number must be the value or percentile of a statistic named in that sentence (or the previous one, for "That ranks in the 95th percentile"), the plate appearances in a sentence about plate appearances, the season or outcome year, or the prediction or baseline in a sentence about the model. Rounding a supplied number to fewer decimals is allowed.
- **Directions match.** Words such as high, more, above, low, fewer and below next to a statistic must match whether the player is higher or lower than most study hitters. Words such as strong or poor must match whether the percentile is favorable.
- **Right section.** Strengths names only statistics listed as strengths, Concerns only those listed as concerns, and no section names a statistic that was not listed.
- **No unsupported topics.** No injuries or health, mechanics or swing, scouting, defense or speed, promotion reasons, certainty language, or statistics that were not supplied (doubles, RBI, OPS, slugging, launch angle and similar).
- **The outlook is accurate.** It states the saved prediction and describes it correctly relative to the training-average baseline.
- **Short sections.** Each section is 90 words or fewer.

When a player-season has no saved prediction (all 2023 rows and unlabeled 2024 rows), the model is not asked for an outlook. A fixed "No saved model prediction is available" sentence is shown instead.

The app rebuilds the facts from the current files and shows "Summary unavailable" in these cases:
- the report is missing
- any statistic, the prediction, the data or model version, the prompt or the language-model revision has changed (stale)
- the report failed the checks
- the file belongs to a different player-season

The fixed limitations box is shown under every summary.

## Preview and app

Use `python scripts/preview_report.py --player-id <id> --season <season>` to print the facts beside the report.

The app (`player_summary` in `app.py`) rebuilds the facts from the same files on every profile view and shows the saved report only when it is current. It reads:

| Setting | Default |
|---|---|
| `CALLUP_DATA_PATH`, `CALLUP_FEATURES_PATH` | the dashboard's data files |
| `CALLUP_PREDICTIONS_PATH` | `data/processed/predictions.csv` |
| `CALLUP_METRICS_PATH` | `data/processed/model_metrics.json` |
| `CALLUP_REPORTS_PATH` | `data/processed/player_reports` |

The summary always describes the saved run on disk, not a prediction file uploaded in the app.

Rebuilding `player_features.csv`, retraining, or changing the display settings or prompt (`PROMPT_VERSION`) changes the facts, so existing reports are marked stale until they are regenerated.

## Review checklist

Before the demo, review at least five players across both seasons, including ones with and without a prediction:

- Every number matches the facts table.
- Comparisons follow the stated percentile direction.
- There are no claims beyond the facts.
- The limitations are visible.
- Switching players never shows another player's report.

Do not commit real reports or model weights.
