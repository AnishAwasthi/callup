# Callup

Given a hitter's Triple-A season, how well can we predict their performance in MLB the following year?

Triple-A is the highest level of minor-league baseball. We are starting with 2023–2024 hitters who had at least 150 plate appearances (batting turns). Our target is next-season MLB **wOBA**, a batting statistic that weights different ways of reaching base, for players with at least 75 MLB plate appearances. These outcome values still need checking before we draw conclusions.

## Get started

Install Python 3.13, then run these commands in Terminal:

```bash
git clone https://github.com/AnishAwasthi/callup.git
cd callup
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python scripts/offline_example.py
```

On Windows, use `py -3.13 -m venv .venv` and `.venv\Scripts\Activate.ps1` instead of the two environment commands above.

The example uses **invented data** included in GitHub to check that your setup works. It is not for baseball analysis.

## Play the Dodgers–Padres simulator

```bash
python scripts/prepare_team_simulator.py
python scripts/build_team_simulator.py
python -m streamlit run app.py
```

The game is the main screen. Work through a real Dodgers lineup against Padres pitching with Take, Attack zone, and pitch-family approaches. Use the Pitch-by-pitch tab for manual play. In the separate Auto-sim tab, set each hitter’s probability thresholds, family target, first-pitch/waiting rules and two-strike protection, with optional count-specific overrides. Simulate 1, 3, or 9 offensive innings and compare with balanced defaults. The review shows pitches/PA, hits, walks, strikeouts, misses, runs and a 200-repeat expected-runs estimate. Fixed baserunner rules are disclosed; this is not a full opposing-team game. Each pitch is generated from earlier tendencies; hit/foul/miss chances use observed hitter and pitcher outcomes. [Rules, data, and prototype notes](docs/team-simulator.md) distinguish measured statistics from gameplay assumptions. Research pages and the earlier replay remain in the sidebar.

## Historical at-bat replay (research)

Prepare three real historical at-bats, then open the dashboard:

```bash
python scripts/build_pitch_replays.py --download
python -m streamlit run app.py
```

Select **Guess the Next Pitch**. You guess a pitch family, see the pitcher's earlier count-and-side mix, then reveal the pitch and its location. Downloads and generated replay data stay in ignored folders. [Setup, examples, and methodology](docs/guess-next-pitch.md) explain the demo.

## Get the real data

**The team data is included in the repository.** Already have a clone? From that project folder, run:

```bash
git pull --no-rebase origin main
```

That adds `data/shared/` automatically, including speed, spin, movement, and MLB comparison data. No re-clone, separate download, folder copying, Git LFS, or Parquet setup is needed. The initial data transfer is about **184 MB**. Your existing data folders and generated results are left alone.

Start with **`data/shared/processed/hitter_seasons.csv`**: 926 rows, one per player and Triple-A season. You can open it in Excel.

For pitch analysis, use `data/shared/pitches/aaa_2023.csv.gz` and `aaa_2024.csv.gz`. These are compressed CSVs; Python opens them directly:

```python
import pandas as pd
pitches = pd.read_csv("data/shared/pitches/aaa_2024.csv.gz")
```

The AAA files contain actual Triple-A games. Issues #1/#2 select `in_cohort=True`; park research uses all AAA rows and `data/shared/teams.csv`. MLB 2023–2025 comparison files are in the same pitch folder. Join hitter features using `batter = player_id` and matching `season`. Missing values stay missing.

The CSVs in `data/shared/local_sample/` are an optional five-player practice sample. [Data instructions](docs/data-access.md) describe the fields and checksums. Write generated features and model outputs under ignored `data/processed/`; treat `data/shared/` as read-only. The full original archive remains preserved separately.

## AAA vs. MLB pitch comparison

This analysis compares pitch speed, spin rate, and horizontal and vertical movement between Triple-A and MLB during the 2023 and 2024 seasons.

After completing the setup instructions above, run:

```bash
python scripts/pitch_comparison.py
```

The script reads the approved pitch datasets from `data/shared/pitches/` and generates three CSV files:

- `data/processed/pitch_summary_2023_2024.csv`
- `data/processed/aaa_mlb_pitch_comparison.csv`
- `data/processed/common_pitch_comparison.csv`

It also generates four graphs:

- `reports/pitch_speed_2023.png`
- `reports/pitch_speed_2024.png`
- `reports/pitch_spin_2023.png`
- `reports/pitch_spin_2024.png`

The CSVs include valid observation counts for each measurement. These counts may differ because some pitches have missing speed, spin, or movement values.

Generated CSVs belong in `data/processed/`, not `data/shared/`. The original shared datasets should remain unchanged.

## Team work

The initial five [GitHub issues](https://github.com/AnishAwasthi/callup/issues) cover basic hitting statistics, batted-ball statistics, ballpark research, a first prediction model, and summaries of who plays in MLB the following year.

Build features for **all players in the study**; manually check 3–5 players to verify your calculations. Work on a separate branch and open a pull request for Anish to review. Commit code and notes; keep generated data files and new source downloads out of Git. The approved frozen inputs in `data/shared/` are already tracked.

When you need them, [study notes](docs/methodology.md) explain the analysis choices and [column definitions](docs/data-contract.md) explain the prepared table.

## Player Profile Dashboard (Issue #7)

The Streamlit dashboard lets users select a player and season to view AAA hitting statistics, available MLB outcomes, and a placeholder for future model predictions.

### Run locally

1. Install dependencies:
   `python -m pip install -r requirements.txt`
2. Start the dashboard:
   `python -m streamlit run app.py`
3. Open the local URL displayed in the terminal.

The dashboard uses `data/shared/processed/hitter_seasons.csv`. Optional basic hitting statistics are loaded from `data/processed/features_basic.csv` when available.

The **Player summary** panel uses reports generated offline with a local Hugging Face model. See [player summaries](docs/player-summary.md) for setup and generation. The optional generation packages are listed in `requirements-llm.txt`.

### What Changed? (Issue #23)

From the repository root, run the following with Python 3.13.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m streamlit run app.py
```

Open the local URL printed by Streamlit and select **What Changed?** in the top navigation. The checkout provides the pitch records at `data/shared/pitches/mlb_2024.csv.gz` and the same-day game order at `validation/references/what_changed_judge_2024_game_order.csv`. The website’s Players page also uses `data/shared/processed/hitter_seasons.csv`. The demo requires no additional downloads, generated features, or teammate branches.

The demo opens on April 26, 2024 and compares Aaron Judge’s last 50 completed MLB plate appearances through that date with the preceding 50. Change **Compare through** to explore another stretch. July 31, 2024 demonstrates the “no clear explanation” outcome. Expand the example plate appearances to see their recorded pitch sequences.

In the default example, Judge’s batting average fell from .243 to .136 and his strikeout rate rose from 16% to 42%. Breaking balls made up 42.2% of pitches in the prior stretch and 38.8% in the recent stretch. His miss rate against them rose from 9 of 30 swings to 17 of 33.

The comparison uses the existing Pitch Intelligence reader, swing labels, and strike-zone geometry as the integration point for #19. It applies #17’s short-term trends framing to observed results. The example sequences use game ID and at-bat number, the Statcast keys available to #26’s historical replay.

The small game-order file records MLB’s official game numbers for the three dates when Judge appears in two games in this snapshot. The page orders by snapshot game date, official game number on those dates, then at-bat number. A replacement snapshot with additional same-day games would require matching schedule rows. The page reports missing order instead of guessing from game IDs. [2024 Yankees schedule](https://statsapi.mlb.com/api/v1/schedule?sportId=1&teamId=147&startDate=2024-03-20&endDate=2024-10-01)

The cutoff includes the entire selected game date. Each PA must have a continuous recorded sequence and one recognized completion on its final row. The page removes identical records, reports excluded PAs, and stops if missing identifiers, invalid dates, or missing same-day schedule order make the sequence indeterminate. The pitch snapshot cannot reveal PAs or games that are wholly absent, and it lacks the official scoring detail needed to reassign PAs after a mid-count batter substitution. The comparison is specific to the 2024 MLB snapshot, whose recorded dates for Judge run from March 28 to September 28.

Batting average uses hits per official AB and strikeout rate uses strikeouts per completed PA. Pitch share uses identifiable pitches, including the other/unclassified family. Automatic balls and strikes may complete a PA and are excluded from pitch counts. An unknown pitch result can contribute to pitch mix and location when a pitch type is present. It contributes to swing metrics only when the swing result is known. Foul tips are contact under the project’s swing taxonomy and can still produce a recorded strikeout.

Out-of-zone frequency uses the recorded front-of-plate pitch center, plate width, and the recorded vertical bounds for that pitch. Exact edges count as inside. Chase rate uses only located outside pitches with a known swing result. Miss rate also includes classified swings without location. The displayed cutoffs describe observed differences and do not estimate statistical significance. [Statcast CSV documentation](https://baseballsavant.mlb.com/csv-docs)

Run the feature checks with `.venv/bin/python -m pytest tests/test_what_changed.py tests/test_what_changed_audit.py`.
