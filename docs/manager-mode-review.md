# Manager mode: model audit and strategy search

Reviewed 2026-12-06. This is an offensive strategy sandbox, not a validated MLB forecasting system. The audit found consequential flaws, improved some, and deliberately rejected one added complexity that did not earn its place in temporal evaluation.

## What the game actually models

A scheduled instruction resolves before each pitch. A frozen count/side/previous-family forecast samples a pitch family, followed by a historical pitcher location template. A hitter-specific observed offer probability determines swing/take; a preset applies assumed changes to those odds. An observed call model resolves takes, while pooled hitter/pitcher swing outcomes resolve offers. Counts, runners, outs, lineups and workload are updated. An opposing-manager heuristic may change pitchers between plate appearances.

| Measured or estimated from earlier pitches | Explicit assumptions |
|---|---|
| Pitch mix, location templates, swing/chase rates, taken-call probabilities, swing outcomes and sample sizes | Preset odds multipliers, recognition/discipline response to an instruction, manager thresholds, reliever priority and fixed runner advancement |

The current bundle contains 31,081 training pitches before 2026-09-01. It uses a selected Dodgers lineup and three starters plus seven relievers. The focused pool is not representative of every MLB team or season. Retrospective roster selection and small direct matchups limit generalization.

## Findings and implemented decisions

1. **High: the deterministic taken-strike rule favored patience artificially.** It missed many called strikes outside our center-based geometric zone. Replaced it in Manager mode with probabilities conditional on pitcher, batting side, count and heart/edge/fringe/waste region, with sample-size smoothing. The manual game retains its disclosed simplified rule.

2. **High: a starter pitching forever made workload strategy incomplete.** Added David Morgan, Yuki Matsui, Bradgley Rodriguez, Wandy Peralta, Jason Adam, Adrian Morejon and Mason Miller, with their own earlier arsenals/outcomes. Pitch-count, runs-during-stint and relief-outs limits now trigger changes. The roster comes from the [official matchup boxscore](https://statsapi.mlb.com/api/v1/game/823894/boxscore); this is a scenario pool, not a claim that all pitchers were healthy/available together.

3. **High: the instruction-to-behavior effect is not identified by Statcast.** Actual swing rates are observable; what would happen if a coach changed a hitter’s approach is not directly observed. Preset effects remain disclosed, uncalibrated interventions. An optimizer can discover advantages we programmed into the policies. No claim of a real causal coaching benefit is justified.

4. **Medium: outcomes ignore the count.** Built an experimental count-conditioned outcome layer, then tested it chronologically. It did not improve the broader pitcher-component holdouts; it remains **off by default**, accessible only in analysis sensitivity options. The simpler pooled contact model remains the production choice.

5. **Medium/high for run forecasting: scoring and opponent behavior are still incomplete.** Fixed advancement and one-out non-hits omit double plays, sacrifices, HBP, errors and speed-dependent advancement. The opponent has no full score/leverage context, multi-day bullpen rest, learned fatigue, catcher adaptation or strategic response to a known hitter plan. These gaps can change strategy rankings, not just the displayed score.

## Temporal component checks

Training excludes the evaluated month. July and August are separate chronological checks; neither establishes a causal effect of a preset. Brier score is mean squared probability error; lower is better.

| Evaluation | Swing sample | Swing Brier: count/family/location vs hitter/hand constant | Taken-call sample | Call Brier: empirical vs old geometry |
|---|---:|---:|---:|
| July | 2,554 | 0.2062 vs 0.2505 | 986 | 0.0406 vs 0.0771 |
| August | 2,869 | 0.2069 vs 0.2500 | 1,088 | 0.0472 vs 0.0882 |

Swing forecasts still underpredict the observed overall offer rate by about three percentage points in these cohorts. Lower Brier scores support a better component model; they do not validate complete game run distributions.

| Evaluation | Pitcher-only swing outcomes | Broad log loss | Count-conditioned log loss |
|---|---:|---:|---:|
| July | 931 | 1.4730 | 1.4796 |
| August | 1,028 | 1.4523 | 1.4560 |

The complete nine-hitter/selected-pitcher outcome overlap is only 91 swings in July and 0 in August. Broader component checks cannot stand in for a full matchup calibration. No held-out game-level run calibration has been completed.

## Opposing manager: rules and limitations

| Policy | Starter: pitches / runs during stint | Reliever: pitches / runs during stint / outs |
|---|---|---|
| Balanced | 90 / 4 | 25 / 2 / 6 |
| Quick hook | 75 / 3 | 20 / 2 / 3 |
| Longer leash | 105 / 5 | 30 / 3 / 6 |

The first met limit requests a replacement. [Three-batter/inning-end eligibility](https://www.mlb.com/glossary/rules/three-batter-minimum) is enforced. Removed pitchers cannot return, runners carry over, and workload uses actual simulated pitches. Two upcoming left-handed hitters can favor an eligible left-hander; Miller is reserved when possible until inning eight. Stint runs include inherited runners scoring and are not ERA attribution. If every reliever has been used, the last stays beyond the threshold and the run is flagged. All relievers are assumed initially available.

Thresholds and queue preferences are scenario assumptions, not a learned MLB manager. A preliminary five-reliever version exhausted its pool too often; adding Peralta and Adam reduced that artifact. Even seven relievers can be stretched under a quick hook, and the frequency is reported below. No artificial velocity/contact penalty was added to force an expected fatigue effect. [Brill, Deshpande and Wyner (2023)](https://ryansbrill.com/pdf/statistics_in_sports_papers/Brill_TTO_JQAS.pdf) distinguish gradual within-game change from an assumed sharp third-time-through cliff after accounting for confounders. That argues for fitting a workload model carefully rather than inventing a discontinuous penalty.

## Search design

Objective: maximize expected runs over nine offensive innings, averaged equally over King, Ray and Pivetta, each with the balanced bullpen policy. It is not a win-probability objective. Search screens eight uniform presets, coordinates nine hitter defaults, then makes up to two passes through 36 per-appearance slots. This is a finite local search, not a proof of a global optimum among all possible strategies.

- Search: seeds 1–96, 568 distinct candidate schedules.
- Candidate selection: seeds 10001–10192.
- Final reporting: seeds 20001–20512, 512 seed clusters × three starters = 1,536 games per candidate.
- Seed blocks do not overlap. The candidate was frozen before final-test results. Intervals cluster the three starter games sharing a seed. They quantify Monte Carlo noise, not model/data uncertainty. These seed holdouts are **not** new real MLB games.

Selection chose **Per-hitter candidate**. Final-test results for every frozen candidate are shown, without switching winners after looking at test scores.

| Candidate | Runs / nine offensive innings | Difference vs normal, 95% seed-cluster interval | Pitches/PA | Walks/PA | Bullpen over-limit runs |
|---|---:|---|---:|---:|---:|
| Normal approaches | 2.904 | +0.000 [+0.000, +0.000] | 3.77 | 11.4% | 0.2% |
| Shared: wait for breaking ball | 3.764 | +0.860 [+0.683, +1.037] | 4.26 | 20.6% | 2.2% |
| Per-hitter candidate | 3.655 | +0.751 [+0.559, +0.944] | 4.19 | 19.5% | 2.0% |
| Per-appearance candidate | 3.655 | +0.751 [+0.575, +0.928] | 4.18 | 19.1% | 1.6% |

## Individual hitter candidate

These are the selected model instructions, not claims about the hitter’s true philosophy. The marginal interval reverts only that hitter to Normal while keeping the rest of the schedule fixed; it includes lineup and bullpen interactions and does not sum additively across hitters.

| Hitter | Default | Trip overrides | Marginal runs vs reverting hitter to Normal, 95% interval |
|---|---|---|---|
| Mookie Betts | Sit breaking ball | None | +0.098 [-0.047, +0.242] |
| Shohei Ohtani | Work the count | None | +0.022 [-0.102, +0.146] |
| Will Smith | Wait for breaking ball | None | +0.079 [-0.084, +0.241] |
| Freddie Freeman | Wait for breaking ball | None | +0.044 [-0.112, +0.199] |
| Teoscar Hernández | Wait for breaking ball | None | +0.050 [-0.115, +0.215] |
| Kyle Tucker | Wait for breaking ball | None | -0.023 [-0.167, +0.121] |
| Andy Pages | Wait for breaking ball | None | +0.077 [-0.065, +0.220] |
| Miguel Rojas | Wait for breaking ball | None | +0.016 [-0.136, +0.168] |
| Tommy Edman | Sit breaking ball | None | +0.046 [-0.092, +0.183] |

Personalization is not proven superior. The per-hitter versus shared-preset difference in the final test is -0.109 runs; its interval includes zero. Many individual marginal intervals also include zero. Do not turn these noisy candidate choices into precise player-specific recommendations.

## Why the candidate works: sensitivity and ablation

Only the named modeling assumption changes; the frozen candidate is not reoptimized in each alternative world. Results are differences from the Normal baseline evaluated under that same alternative.

| Alternative | Candidate advantage, runs | 95% seed-cluster interval | Candidate bullpen over-limit rate |
|---|---:|---|---:|
| balanced | +0.751 | [+0.559, +0.944] | 2.0% |
| quick_hook | +0.800 | [+0.613, +0.987] | 25.1% |
| longer_leash | +0.843 | [+0.664, +1.023] | 0.0% |
| no_bullpen | +0.894 | [+0.706, +1.082] | 0.0% |
| half_preset_effect | +0.566 | [+0.390, +0.742] | 0.6% |
| stronger_preset_effect | +0.850 | [+0.656, +1.045] | 2.7% |
| geometric_calls | +2.648 | [+2.392, +2.904] | 15.5% |
| no_family_recognition | +0.877 | [+0.690, +1.064] | 1.4% |
| half_family_recognition | +0.846 | [+0.663, +1.028] | 1.2% |
| no_hunt_location_bonus | +0.275 | [+0.101, +0.450] | 0.7% |
| experimental_count_contact | +0.805 | [+0.615, +0.996] | 1.9% |

The geometric-call ablation inflates the candidate’s advantage: part of the original strategy gain was a strike-call artifact. Removing family recognition does not erase the gain, while removing the hunting preset’s location-selectivity adjustment reduces it substantially. That means the story is largely assumed selectivity/chase control and patience, rather than evidence that correctly anticipating breaking balls improves contact. This is a mechanism analysis of our simulator, not a real-baseball experiment. Differences between two sensitivity effects have not themselves been given a formal significance test.

## Recommendation

Keep the improved game as an explicitly experimental sandbox. Offer the frozen search candidate as an optional loadable schedule, not automatic “optimal baseball” advice. The direction “avoid poor swings and reach favorable counts” is baseball-consistent, but these experiments do not establish the size, feasibility or universal benefit of a coaching instruction.

Before making real strategy claims: (1) validate full-game BB/K/hit/run distributions across more seasons and teams; (2) model empirical baserunner advancement, double plays, HBP and non-hit reaches; (3) estimate recognition/selectivity tradeoffs and intervention uncertainty rather than granting free discipline; (4) fit workload/availability and score-aware pitcher decisions; (5) repeat policy search across model uncertainty and genuinely held-out baseball contexts. If rankings are unstable, display an uncertainty set instead of one best approach.

## Reproduce

```bash
python scripts/prepare_team_simulator.py
python scripts/build_team_simulator.py
python scripts/audit_manager_model.py
python scripts/audit_manager_model.py --train-cutoff 2026-07-01 --evaluation-end 2026-08-01 --output data/processed/manager-audit-july.json
node scripts/search_manager_strategies.mjs
python scripts/write_manager_review.py
```

Aggregates are regenerated under ignored data/processed/. Model and engine SHA-256 hashes gate the optional UI candidate so an old strategy is not silently loaded into changed model inputs. The search can be rescored without reoptimization using its explicit model/output arguments followed by --rescore. Raw downloads and individual pitch records are not added to Git. [Statcast field documentation](https://baseballsavant.mlb.com/csv-docs) defines the source columns; our eligibility, smoothing and interventions are implemented in the generating code.

Model SHA-256: `90d536308b21aff807524c7acf48b89a1fe9f4677302fdf2d7d500dabd7d208b`. Engine SHA-256: `102e6fa892000c6d916e71c3a68e5a0288183253b7bd34fd680cd34e263a00bc`.
