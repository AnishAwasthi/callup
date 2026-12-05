# Guess the Next Pitch — issue #20

The main demo has evolved into a [generated Dodgers–Padres simulator](team-simulator.md). This page records the earlier historical replay, retained in the information sidebar.

The demo adds a **Guess the Next Pitch** destination to the existing Streamlit dashboard. A fan sees the pre-pitch count and earlier pitches, chooses fastball / breaking ball / offspeed, reads the pitcher's earlier count-and-side frequencies, then reveals the actual pitch, location and take/miss/contact result. They can continue through the at-bat, switch between three replays, or restart.

## Run it from a fresh checkout

Use Python 3.13 and the repository's locked dependencies:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python scripts/build_pitch_replays.py --download
python -m streamlit run app.py
```

Select **Guess the Next Pitch**. Preparation downloads eight small full Statcast CSV exports, about 2.2 MB compressed in the December 4, 2026 check. It caches downloads under `data/raw/pitch_replay/` and writes `data/processed/pitch-replays.json`. Those folders remain ignored; no new source or generated data is committed. A second run reuses validated downloads. The page gives the preparation command if the bundle is absent. `CALLUP_REPLAY_PATH` can point to another prepared bundle.

The shared frozen pitch CSVs lack `balls` and `strikes`; the demo deliberately requires full exports instead of inferring counts from an incomplete sequence.

Existing full exports work too:

```bash
python scripts/build_pitch_replays.py \
  --replays data/raw/pitch_replay/brewers_2026_09.csv.gz \
  --history data/raw/pitch_replay/pitchers_2026_*.csv.gz
```

## The three decisions

| At-bat | Pause | Earlier matching sample | Actual featured pitch | Lesson |
|---|---|---|---|---|
| Andrew Vaughn vs. David Peterson, September 2, 2026; game 824634, PA 38 | Pitch 3, 2–0 | 44 fastballs, 5 breaking balls, 2 offspeed; **51 pitches** | Curveball, taken for a ball | A strong fastball tendency still leaves another pitch possible. |
| Cooper Pratt vs. Andrew Painter, September 24, 2026; game 823411, PA 11 | Pitch 3, 0–2 | 10 fastballs, 36 breaking balls, 8 offspeed; **54 pitches** | Slider, fouled off | Sometimes the historical tendency matches. Contact can leave the at-bat going. |
| Garrett Mitchell vs. Kevin Gausman, September 3, 2026; game 824632, PA 31 | Pitch 6, 3–2 | 53 fastballs, 0 breaking balls, 34 offspeed; **87 pitches** | Splitter below the recorded zone, swung at and missed | A full count does not eliminate a substantial offspeed alternative. |

These are curated teaching cases, not a random sample or a forecast evaluation. The first selection pass chose only surprising pitches; the final set includes a tendency that holds. The interface describes the fan's choice and recorded event without scoring batting judgment or claiming to know the hitter's expectation.

All three sequences, pitch types and results were independently checked against MLB's [Vaughn game feed](https://statsapi.mlb.com/api/v1/game/824634/playByPlay), [Pratt game feed](https://statsapi.mlb.com/api/v1/game/823411/playByPlay) and [Mitchell game feed](https://statsapi.mlb.com/api/v1/game/824632/playByPlay). That feed's event counts are after the pitch; the replay's counts come from the full Statcast export and are before the pitch.

## Definitions and boundaries

- Frequencies match **pitcher + recorded pre-pitch balls/strikes + batting side** in the supplied regular-season history. The demo inputs cover the 2026 season. They do not match previous pitch, location, runners, or the individual hitter.
- Every displayed history uses game dates strictly before the featured game date. Same-day games, including earlier at-bats in the same game, are conservatively excluded. This avoids guessing the order of doubleheaders and freezes the evidence before the entire featured at-bat.
- Counts are unique `(game_pk, at_bat_number, pitch_number)` pitches. Identical overlapping exports count once; conflicting duplicates fail rather than silently choosing a version. Automatic count changes are excluded from the pitch-frequency denominator. Unknown families remain as **Other** and stay in the denominator.
- Fastball: FF/FA/SI/FC. Breaking ball: SL/ST/CU/KC/SV/CS. Offspeed: CH/FS/FO/SC. Curated replay sequences require supported families, a complete numbered sequence beginning at 0–0, a terminal event, legal count values, and finite locations and valid zone heights. Missing speeds are labeled unavailable.
- Below 20 earlier matching pitches the interface skips the mix, showing the sample size. The cutoff is a display rule, not a guarantee of statistical reliability. Samples below 50 get an extra small-sample note. Zero observed offspeed pitches does not mean offspeed is impossible.
- Fouls and foul tips are contact; swinging strikes and missed bunts are misses. Recorded calls and outcomes remain visible. The plotted box does not decide whether an umpire's call was correct.

The chart shares the existing pitch view's plate-width constant and catcher orientation. Its square plotting area uses equal spans in feet on both axes, preserving physical proportions instead of stretching the zone with the panel width. It draws actual measured locations, including pitches outside the zone, rather than inventing a flight path. For these 2026 games, the plate coordinates refer to the middle of the plate and zone heights use the ABS definition. Earlier seasons use a different reference. See [MLB's Statcast CSV definitions](https://baseballsavant.mlb.com/csv-docs).

## Verification and next step

Offline tests use explicitly invented fixtures. They exercise the guess → history → reveal sequence, continuing to completion, restart, independent attempts after switching replays, small-sample handling, duplicate rejection, and safe download-cache reuse. A separate optional test checks the prepared real bundle when present. Only already revealed pitch rows are sent to chart/table components.

Real-data preparation succeeded from the public endpoints and again from the cache. The featured sample sizes matched the earlier local exports exactly. All three charts were rendered separately for inspection. All three real replays were stepped through to completion using the actual dashboard route in Streamlit’s interaction harness. The full suite passed 213 tests with one skipped; the final focused replay checks passed 20 tests, and Ruff and the offline example passed. The computer/browser preview service failed, so a full browser and phone layout check remains for the next person opening the app. Automated checks cannot establish whether a fan enjoys or understands it.

For #19, the reusable boundary is the replay data contract: ordered full-export pitch records with recorded counts and a frozen earlier-history comparison. Its current shared CSV view cannot supply the missing counts. A future zone-click handoff should resolve the selected game/PA from full exports, then pass that complete replay to this renderer. Nightly refresh, arbitrary-at-bat browsing, video, and a sequence forecast remain outside this first demo.

Read [the five findings and exploratory comparison](pitch-replay-findings.md) for the product and analysis decisions.
