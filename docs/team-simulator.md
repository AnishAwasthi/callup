# Dodgers vs. Padres: generated at-bat prototype

## Current direction

The main screen is now a playable **Dodgers lineup against Padres pitching** simulator. It generates pitches and outcomes rather than replaying recorded at-bats. The earlier historical replay and research pages remain accessible from the sidebar.

The player starts at 0–0, chooses Take, Attack zone, Sit fastball, Sit offspeed, or Sit breaking, watches the pitch, and continues until a walk, strikeout, or ball in play ends the at-bat. Next hitter advances through the nine-player Dodgers lineup. The separate Auto-sim tab evaluates each hitter’s configured decision rules before each pitch, then plays 1, 3, or 9 offensive innings and opens a results review. Manual play has no managerial controls. Pitcher arsenal is on the left; the next-pitch forecast and an approach's estimated hit/foul/miss chances are on the right. Hovering or focusing a different approach previews its estimated chances before committing.

This is a memory-only prototype. Reloading resets the game. The field's flight animation is illustrative; the endpoints come from sampled historical plate locations. Generated results are not real game results.

## Real team context

The batting order is the Dodgers' [September 23, 2026 lineup](https://www.mlb.com/gameday/padres-vs-dodgers/2026/09/23/823894/final/box): Mookie Betts, Shohei Ohtani, Will Smith, Freddie Freeman, Teoscar Hernández, Kyle Tucker, Andy Pages, Miguel Rojas, and Tommy Edman. Pitchers are Michael King, Robbie Ray, and Nick Pivetta, sourced from the Padres' starters in that September series. Switch hitters' batting side adjusts to the selected pitcher's hand.

Training uses full Statcast exports of Dodgers batting and the three Padres pitchers, regular season only, with game dates strictly before September 1, 2026. The prepared focused dataset contains 25,568 unique pitches and 11,957 eligible located swings. Fresh Dodgers batting records are authoritative on overlap; the same pitch never counts twice. Downloads, source metadata, model artifacts and generated output stay in ignored data folders.

Even these rivals have sparse direct samples. Before the cutoff, King has 36 pitches against Ohtani and 43 against Freeman; some other pairings have none. The screen shows direct pitches and swings separately from the larger hitter and pitcher outcome samples. It does not pretend every matchup has enough head-to-head history.

## What is measured, estimated, and a game rule

**Pitch family:** the earlier count/side/previous-family model, with blending strengths 20/20/40, supplies a probability distribution. Families absent from that pitcher's observed arsenal against the batting side are excluded and probabilities renormalized. The first pitch has no previous-family effect. This is an experimental forecast, not a guarantee or an individually validated pitch-recognition model.

**Specific type forecast:** combine the sequence model’s family probabilities with the count/side-conditioned type shares in the location sampling pools. The headline therefore estimates a specific type, while the bars retain the three family probabilities. This compositional estimate has not been independently calibrated.

**Type, location and speed:** sample a real individual pitch template from the selected pitcher's arsenal. A count-specific sample gets weight `n / (n + 20)`; the rest comes from the broader same-family arsenal against that batting side. Templates are not played in recorded order. Vertical locations are normalized to each record's zone, then illustrated in a common zone. No completed real at-bat is used as the generated answer sequence.

**Swing outcomes:** classify eligible historical swings as miss, foul, caught foul tip, single, double, triple, home run, in-play out, or other non-hit ball in play. Group by actual pitch family and location (middle / edge / outside). The pitcher's outcomes against that batting side and the hitter's outcomes against that throwing hand each blend toward the broader family/location distribution with strength 30; average those two estimates. Missed-bunt and foul-bunt codes are excluded. Fair/in-play bunts cannot all be identified from these loaded columns and may remain in the hit-into-play outcomes; these are not bunts-free swing rates. Direct matchup counts are contextual and do not replace those broader estimates.

**Approach:** a disclosed gameplay rule, because Statcast does not record the pitch a batter expected. Attack zone swings at any generated strike. A family-focused approach swings at that family anywhere in the zone, and at other families only in the middle (inner two-thirds horizontally, middle 60% vertically). Take never swings. Thus a hitter sitting fastball can swing at a middle-zone slider but take an edge slider for a strike. The prototype currently uses idealized zone recognition and does not simulate deceptive early trajectory recognition.

**Calls:** a taken pitch is a strike if its center is inside the illustrated zone, otherwise a ball. This is a simplified game rule, not a prediction of a human umpire's call or a complete ABS implementation.

**Hit chance:** integrate the next-family probabilities, sampled location distribution, approach's swing rule and historical swing-outcome estimates. The displayed percentage is an estimated chance of a hit on the next generated pitch, including possible takes. A correct family guess does not receive an invented hit bonus; a wrong guess does not receive an invented timing penalty. Actual pitch families and locations can have different observed results. These are not measured causal effects of anticipation and are not calibrated probabilities for the user's personal batting ability.

Regular fouls cannot produce strike three. Caught foul tips can. Four balls walk; three strikes end the at-bat. The simplified innings rules below model scoring; fatigue, HBP, defensive alignments and a complete opposing-team game remain outside this prototype. Every non-hit ball in play is treated as one out, including rare other in-play events. This deliberately simplifies real errors and fielder’s choices.

## Reproduce and try

From the issue worktree, install the repository's locked dependencies, then:

```bash
python scripts/prepare_team_simulator.py
python scripts/build_team_simulator.py
python -m streamlit run app.py
```

Preparation downloads the official boxscore/handedness metadata and twelve small full CSV exports (about 6 MB compressed in the development check). It caches them under `data/raw/team_sim/`. The builder writes `data/processed/team-simulator.json`. Its source list records URLs, retrieval timestamps and decompressed CSV checksums. An optional `--include-broader-context` builder flag adds the separate broader pitch-context cache; the default demo is the reproducible, focused two-team dataset.

Main view: `http://127.0.0.1:8510`. Choose a pitcher, start an at-bat and compare approaches. The top-level research navigation has moved off the game canvas into the sidebar. A reusable historical replay remains there.

The two independent HTML screens are `pitch_game.html` and `auto_sim.html`, embedded by `team_game_prototype.py`. `?seed=42` makes the same settings and action sequence repeatable. Both tabs share frozen statistical data, but do not share mutable game state.

## Verification and next step

- The Python suite passed 219 tests with one skipped; six new checks cover the frozen training cutoff, lack of next-pitch label leakage, normalized outcome distributions, observed-arsenal constraints, and location regions.
- A JavaScript state probe played 675 generated at-bats across all three pitchers, all nine hitters and all five approaches. It also checked normal two-strike fouls, strike three, ball four, and middle-versus-edge behavior for a non-preferred family. This verifies mechanics, not statistical calibration or player enjoyment.
- Streamlit's harness loads the new main route and the retained historical replay without exceptions. JavaScript syntax and the SVG field render were checked. Browser automation remained unavailable, so full browser/mobile presentation and animation feel still need the user's play-through.

The next decision is whether the approach feels right: Attack zone versus sitting on a family should change which pitches the hitter offers at. If the intended mechanic instead needs pitch deception or a true late-recognition penalty, that requires an explicit simulation assumption or a separately validated model; the current data cannot identify what the batter expected.

## Submission review

The historical replay substantially covers issue #20; the generated team simulator is a separately disclosed extension approved during development. Submit as a draft for methodology/integration review, leaving #20 open until maintainers accept the scope and browser checks. Submission review corrected clean-output-directory creation, optional broader-source provenance, and the bunt exclusion wording. Outcome percentages remain heuristic estimates without independent calibration.

## Focused hitter tendencies and scoring

Each hitter has defaults and optional complete overrides for any balls/strikes count. Controls are minimum estimated strike probability, family target (including most likely family), minimum target-family probability and below-threshold fallback, take first pitch, minimum pitches to see, and two-strike protection. Count overrides remain independent after editing; clearing one restores inheritance.

Decision precedence: two-strike protection, forced waiting, strike threshold, family threshold/fallback. Protection swings at the full zone and overrides the other gates. A family focus protects the middle against other families, as in manual play. Protection does not guarantee fouls or better contact. Strike probability integrates the forecast family mix with count/side-conditioned historical locations before the next pitch is drawn. Thresholds are model probabilities, not calibrated perceptual confidence. Selected pitcher handedness and each hitter’s batting side condition the underlying samples; separate handedness strategy sheets are outside this version.

Choose 1, 3, or 9 **offensive innings**, against the same selected pitcher with no fatigue or bullpen changes. Batters cycle through the lineup until three outs per inning. A single advances every runner one base; a double two; a triple clears existing runners and puts the batter on third; a home run scores everybody. Walks advance only forced runners. Ordinary outs hold runners; the third out clears the bases. Every non-hit ball in play is one out. Steals, double plays, errors, sacrifices and opposing offense are omitted. This is not a full MLB game or a win-probability model.

The result review reports completed plate appearances (PA), pitches, pitches/PA including walks, runs scored, hits, walks, strikeouts, and swing-and-miss counts. In-zone whiffs use in-zone swings as their denominator. Target-family whiffs use only actual swings on a family selected with a family-focus action; they do not claim knowledge of a real hitter’s expectation. Generic Attack zone swings do not enter the target-family denominator. Foul tips are contact, not misses. Runs are credited to the runner who scores, not automatically to the current batter. Zero eligible swings display an unavailable rate, not a false zero-success rate. The displayed approach is taken from the actions actually used in the recorded PAs, including Mixed when appropriate.

After a simulation, 200 seeded repeats estimate expected runs for the configured plan. Another 200 runs use balanced defaults with the same seeds. The paired difference and its Monte Carlo interval show effects within this model. Divergent decisions can change subsequent counts and random consumption; paired seeds do not imply identical pitch sequences. These intervals do not cover model error or establish causal coaching effects. Editing settings marks displayed results as stale. Cancelling stops pending estimates; any completed single-game result remains explicitly separate.

Run `npm ci --ignore-scripts` then `npm test` for engine, scoring, review and actual-HTML DOM/event checks. These run in CI. The DOM checks use jsdom rather than fabricated missing elements, exercising Start, Take, Swing, Next hitter, per-count settings, full auto-sim, comparison and cancellation. They do not establish browser rendering or animation quality. Streamlit AppTest verifies both tabs. Full browser/mobile validation remains outstanding because browser automation was unavailable.

### Two-mode validation finding

A 25-seed, nine-offensive-inning check per pitcher compared balanced, first-pitch take, and a selective probability-gated plan. All 225 simulations completed. Balanced means ranged from 13.8 to 17.88 runs; the selective plan ranged from 53.08 to 66.92. These implausible levels expose ideal zone recognition and an uncalibrated outcome blend, rather than establishing a strong real strategy. The UI explicitly warns against treating the totals as MLB run expectancy. A realistic recognition/chase model and held-out game-level calibration are required before making performance claims; no arbitrary penalty was added merely to force plausible totals.
