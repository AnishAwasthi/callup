# Dodgers–Padres matchup lab

## Current interface

The main screen opens the pitch-by-pitch game. The bright **Manager Mode / Sim** button at the top right opens the offensive inning simulator; **Back to pitch-by-pitch** returns. No hidden tab navigation is required. Both views use an approximately 1100px content width, with controls that adapt to smaller screens. Secondary explanations and lineup tables are expandable. Browser visual validation remains separate from DOM checks.

Manual play is unchanged: Start, Take, Attack zone, or focus on a pitch family. Its recognition rules remain deliberately idealized. Manager mode now uses observed offers and chases rather than that manual recognition rule. Generated outcomes are not historical replays. The original issue #20 replay and research pages remain in the sidebar.

Manager mode's main interaction is: choose a hitter, choose a default approach, optionally override their 1st, 2nd, 3rd and 4th-or-later plate appearances, then simulate 1, 3 or 9 offensive innings. Walks consume a scheduled appearance. An unassigned trip inherits the current default. Every hitter counts their own appearances, independently of innings and the rest of the lineup. Copy schedule preserves individual statistical baselines. Reset only resets the selected hitter. Changes are memory-only and reset on reload/mode switch.

Eight shared presets are available: Normal approach, Attack early, Hunt first-pitch fastball, Hunt fastballs, Sit breaking ball, Work the count, Take first pitch, and Wait for your breaking ball. Plain-language cues explain each instruction. Advanced probability and count controls remain collapsed; enabling custom rules explicitly replaces the selected hitter's presets for every trip, and disabling them restores the schedule. Custom rules still use observed swing probabilities.

## Real team context

The batting order is the Dodgers' [September 23, 2026 lineup](https://www.mlb.com/gameday/padres-vs-dodgers/2026/09/23/823894/final/box): Mookie Betts, Shohei Ohtani, Will Smith, Freddie Freeman, Teoscar Hernández, Kyle Tucker, Andy Pages, Miguel Rojas, and Tommy Edman. Starting choices are Michael King, Robbie Ray and Nick Pivetta. Manager mode also includes seven relievers drawn from the official matchup roster; availability and bullpen policy are disclosed scenario assumptions. Switch hitters' batting side adjusts to the selected pitcher's hand.

Training uses full Statcast exports of Dodgers batting and the three starters and seven relievers, regular season only, with game dates strictly before September 1, 2026. The prepared focused dataset contains 31,081 unique pitches and 14,736 eligible located swings. Fresh Dodgers batting records are authoritative on overlap; the same pitch never counts twice. Downloads, source metadata, model artifacts and generated output stay in ignored data folders.

Even these rivals have sparse direct samples. Before the cutoff, King has 36 pitches against Ohtani and 43 against Freeman; some other pairings have none. The screen shows direct pitches and swings separately from the larger hitter and pitcher outcome samples. It does not pretend every matchup has enough head-to-head history.

## Statistical inputs

**Pitch family:** the earlier count/side/previous-family model, with blending strengths 20/20/40, supplies a probability distribution. Families absent from that pitcher's observed arsenal against the batting side are excluded and probabilities renormalized. The first pitch has no previous-family effect. This is an experimental forecast, not a guarantee or an individually validated pitch-recognition model.

**Specific type forecast:** combine the sequence model’s family probabilities with the count/side-conditioned type shares in the location sampling pools. The headline therefore estimates a specific type, while the bars retain the three family probabilities. This compositional estimate has not been independently calibrated.

**Type, location and speed:** sample a real individual pitch template from the selected pitcher's arsenal. A count-specific sample gets weight `n / (n + 20)`; the rest comes from the broader same-family arsenal against that batting side. Templates are not played in recorded order. Vertical locations are normalized to each record's zone, then illustrated in a common zone. No completed real at-bat is used as the generated answer sequence.

**Swing outcomes:** classify eligible historical swings as miss, foul, caught foul tip, single, double, triple, home run, in-play out, or other non-hit ball in play. Group by actual pitch family and location (middle / edge / outside). The pitcher's outcomes against that batting side and the hitter's outcomes against that throwing hand each blend toward the broader family/location distribution with strength 30; average those two estimates. Missed-bunt and foul-bunt codes are excluded. Fair/in-play bunts cannot all be identified from these loaded columns and may remain in the hit-into-play outcomes; these are not bunts-free swing rates. Direct matchup counts are contextual and do not replace those broader estimates.

**Manager swing behavior:** use eligible pitches with valid family/location before the frozen cutoff. Offers use the same eligible swing descriptions as outcome preparation; takes include ball, blocked ball and called strike. Intentional balls, pitchouts, coded bunts, HBP and automatic calls are excluded. Fair bunts cannot all be identified from the loaded columns and may remain among hit-into-play records. Summary rates show raw offers/eligible pitches for first pitch, in-zone and outside-zone situations by hitter and throwing hand. They are measurements, not claimed mental expectations.

The count/family/location swing model first blends each hitter's throwing-hand/family/location sample toward the available throwing-hand/family/location pool with strength 30. A count cell then blends toward that hitter estimate with strength 20. Each stored cell includes its observed numerator, denominator and broader sample. Empty cells use broader history rather than fabricated personal certainty. The available pool contains the focused Dodgers/Padres data, not a representative entire-league sample. First-pitch summaries mean a 0–0 count in this dataset.

**Preset effects:** the instruction is resolved before drawing each pitch. The sampled family/location then determines an offer probability conditional on that observation; swings remain stochastic. Normal preserves the measured probability. Other presets multiply its odds by declared factors (see [preset specification](hitter-presets.md)). These factors are simulation assumptions, not fitted coaching effects. They never multiply hit/contact probability. All ordinary presets return to the normal offer probabilities with two strikes; Take first pitch and first-pitch hunting only affect pitch one. No preset guarantees a foul, an in-zone swing, or an out-of-zone take.

**Manual recognition:** Attack zone swings at generated strikes; family focus swings on that family inside the zone and protects the middle against other families. Take never swings. Manual taken calls use the pitch center inside the illustrated zone. Manager taken calls now use observed pitcher/side/count/location-region probabilities with hierarchical smoothing. No umpire/deception model or personal timing skill is inferred. Caught foul tips may end an at-bat with strike three; ordinary two-strike fouls keep it alive.

## Offensive innings and review

The opposing-manager control defaults to a balanced bullpen policy; quick hook, longer leash and same-pitcher scenarios are available. Pitching changes use workload and runs-during-stint thresholds, preserve runners and enforce removal eligibility. See [the model audit](manager-mode-review.md) for exact policies, calibration checks and remaining limitations. Singles advance all runners one base, doubles two; triples clear existing runners and put the batter at third; home runs score everyone. Walks advance forced runners. Every other terminal result is one out. Outs hold runners; three outs clear bases. Learned fatigue, bullpen rest/health, HBP, errors, sacrifices, steals, double plays and opposing offense are omitted. This is not a full MLB game.

Results report completed PA, pitches/PA including walks, hits, walks, strikeouts, runs and whiffs by hitter. Runs belong to the runner who scores. In-zone whiffs use in-zone swings; target-family whiffs use actual offers at the family selected by the instruction. Fouls/foul tips are contact. No eligible swings means an unavailable rate. The approach summary adds chases/outside pitches and called strikes; an expandable ledger records the instruction, hitter trip, pitch count and result of every PA. Different hitters and situations can populate different approach groups, so this table is descriptive, not a causal ranking.

After the displayed run, 200 paired repeats compare the whole configured schedule against every hitter's Normal approach, using the same seed set. Report expected runs, the paired difference and aggregated behavioral rates (pitches/PA, walks/PA, hits/PA, chase rate). Ratios use pooled numerators/denominators. Divergent choices can change subsequent counts and pitch sequences. Intervals cover Monte Carlo noise only, not model error. Settings edits mark the last result as stale; cancellation leaves any completed single-run result but labels an unfinished estimate.

## Evidence and limits

Preset names describe your instruction, not a verified current philosophy of the named hitter. Historical manager/player examples and exact intervention factors are in [the preset specification](hitter-presets.md). No source provides the numerical strategy multipliers.

The earlier ideal-recognition manager model produced implausible scores. Observed offers addressed that assumption; the later chronological audit found that deterministic calls still inflated patient-policy gains. Manager calls now use observed call probabilities. A proposed count-conditioned contact layer did not improve the available temporal checks and stays off by default. Fixed scoring, unmeasured coaching effects, small samples and workload heuristics still prevent real MLB forecasting claims. [The complete audit and independent-seed strategy search](manager-mode-review.md) separates these issues and reports all candidate results.

The optional **Try the analyzed strategy** disclosure loads the frozen, independently evaluated candidate only when the prepared-data and engine hashes match its search run. It never replaces a user schedule automatically. The candidate was selected before final-test scores; it is not certified globally optimal or real baseball advice.

## Reproduce and validate

```bash
python -m pip install -r requirements-lock.txt
python scripts/prepare_team_simulator.py
python scripts/build_team_simulator.py
python -m streamlit run app.py --server.port 8510
npm ci --ignore-scripts
npm test
pytest
node scripts/evaluate_hitter_presets.mjs > data/processed/preset-evaluation.json
```

The first preparation downloads official lineup/handedness metadata and focused Statcast exports under ignored `data/raw/team_sim/`. The builder writes ignored `data/processed/team-simulator.json`, including source URLs, timestamps and decompressed checksums. Rerun the builder after updating to presets; older prepared models show a rebuild instruction in Manager mode. Optional `--include-broader-context` includes the separately cached context exports. `?seed=42` makes a fixed action/settings sequence reproducible.

Validation: Python tests cover cutoff isolation, observed-arsenal constraints, outcome normalization, swing denominators/smoothing and excluded decisions. Node tests cover offers/chases, preset fallbacks, schedule inheritance, walk counting, scoring conservation and review denominators. Actual HTML/event checks in jsdom exercise manual play, manager editing, per-PA assignments, copying/reset, simulation, comparison and cancellation. Streamlit AppTest clicks the visible Manager button and returns. The evaluation script checks all eight presets × three pitchers × 25 seeds (600 nine-inning simulations), including runner conservation and per-hitter appearance numbering. Full browser/mobile rendering and independent statistical calibration remain unverified.

## Submission scope

Draft PR #26 contains the original historical replay for #20 plus the user-approved generated simulator extension. Keep it draft and leave #20 open until maintainers accept scope/integration. Do not equate a working interaction demo with a validated baseball forecasting product.
