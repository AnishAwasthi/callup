# Five findings from the issue #20 exploration

December 4, 2026. These are product decisions and exploratory findings from building the first replay demo. The code and real-data checks support the behavior described below; fan comprehension and enjoyment still need observation with actual people.

## 1. Give the evidence its own moment between guess and reveal

The strongest flow is **choose → inspect earlier mix → reveal → continue**. Showing the mix before the initial choice would change the question into reading the largest percentage. Revealing the actual pitch at the same time as the mix would make it harder to consider the evidence without hindsight. These are design hypotheses; the issue's comment also explicitly asks for this ordering.

Implemented: three separate states, a visible step label, a remembered fan choice, and an explicit Reveal button. Neither the historical mix nor the actual pitch is shown before the choice. Chart and table data contain only pitches already revealed; hiding a future mark with CSS is insufficient. Tests exercise the transitions, completion, restart, switching attempts, and a small-sample case.

The current set contains nine featured-or-later pitches, requiring 27 guess/reveal/continue actions across all three replays, plus navigation. If fan testing finds the repeated choices tiring, an optional “play out the rest” control is a useful next branch; it should preserve the mandatory evidence step for the featured decision. This is a usability hypothesis, not a measured abandonment result.

Next useful test: give three fans the same replay and ask, before the reveal, what the percentages do and do not mean. Watch for treating historical shares as certainty.

## 2. Balance the examples so the game does not teach “the obvious answer is always wrong”

The first automatic selection found three at-bats from the same game. A second selection emphasized unexpected pitches, producing an entertaining but biased set of surprises. The final selection combines a strong tendency that misses, a tendency that holds, and a substantial alternative:

| Decision | What the earlier sample says | What happened |
|---|---|---|
| Vaughn–Peterson, 2–0 | Fastballs 44/51 = 86.3% | Curveball taken for a ball |
| Pratt–Painter, 0–2 | Breaking balls 36/54 = 66.7% | Slider fouled off |
| Mitchell–Gausman, 3–2 | Fastballs 53/87 = 60.9%; offspeed 34/87 = 39.1% | Splitter swung at and missed |

Implemented: these three different pitchers and games, with a plain-English takeaway for each. The middle replay also demonstrates that a two-strike foul does not advance the count or necessarily end the at-bat. All three were independently checked against MLB play-by-play.

The interface records “you chose…” and “the pitcher threw…”. It does not call a guess good or bad batting judgment. An unexpected outcome does not establish an irrational choice, and none of this establishes the hitter's expectation. These curated examples are excluded from the July/August forecast experiment below.

## 3. Treat the history window as part of the evidence

A denominator alone does not define a tendency. The window can change the leading family, even with all observations strictly before the replay.

For Gausman at 3–2 against left-handed hitters before September 3:

| Available earlier window | Pitches | Fastballs | Offspeed | Leading family |
|---|---:|---:|---:|---|
| 2026 season to date | 87 | 53 | 34 | Fastball, 60.9% |
| Previous 90 days | 46 | 21 | 25 | Offspeed, 54.3% |
| Previous 60 days | 28 | 15 | 13 | Fastball, 53.6% |
| Previous 30 days | 20 | 12 | 8 | Fastball, 60.0% |

This is a sensitivity check, not proof of a repertoire change. The short windows contain fewer observations, overlap one another, and are not independent confirmations. For example, an ordinary binomial Wilson interval for the season's 53/87 fastballs is roughly 50.4–70.5%; for the 90-day window's 25/46 offspeed it is 40.2–67.8%. Those intervals themselves ignore dependence and changing pitch choices, so they are not promises about a future pitch.

Implemented: the demo uses the season-to-date comparison consistently, showing the actual start/end dates, pitch counts and denominator. It does not select whichever window best explains the revealed pitch. It skips the mix below 20 matching pitches and calls out samples below 50. Neither cutoff is a statistical reliability guarantee.

An exploratory check on the same August holdout used training windows frozen before August 1 and held the count-model blending strength fixed. Log loss was 0.83798 with season-to-date training, 0.84018 with 90 days, 0.84397 with 60 days, and 0.85509 with 30 days; lower is better. The share of test pitches with at least 20 matching observations fell from 83.2% to 34.7% with the 30-day window. This is another view of the same holdout, not independent validation or proof of a universally best window. It illustrates why a more recent sample is not automatically more informative.

Next idea: a clearly labeled season/recent-history comparison could be useful after the first demo, provided every window is shown consistently and the display does not imply a validated change detector.

## 4. A shared replay contract is more useful than inventing missing counts or trajectories

The frozen shared MLB and AAA CSVs include pitch identities and locations but omit `balls` and `strikes`. Rebuilding a count from a filtered or truncated sequence could silently start the fan at the wrong count. MLB's live play-by-play is a separate trap: its event count is after the pitch. The issue specifically calls for the full Statcast export's pre-pitch count fields.

Implemented: one preparation command downloads the three pitchers' regular-season history plus the Brewers replay month, about 2.2 MB compressed in the real check. It builds an ignored 25 KB bundle with the complete ordered sequences, recorded counts, measured locations, frozen prior-date comparison, source URLs, retrieval timestamps and checksums. The second run reused validated cached downloads. Conflicting duplicate identities or incomplete/unsupported replay sequences are rejected. New downloaded and generated data stay out of Git.

The renderer reuses the existing pitch view's plate-width constant and catcher orientation. It can become a target for #19's zone-to-at-bat handoff once full records are available. For the 2026 demo, the UI labels the middle-of-plate / ABS measurement convention. It plots measured crossing locations, without inventing a flight-path animation or declaring a pitch a strike from the drawn rectangle. The recorded call remains visible.

Next idea: let a zone click resolve `(game_pk, at_bat_number)` to a full-export replay. Keep extraction and historical comparisons outside the UI so both the curated demo and a later browser can use the same definitions.

## 5. Previous-pitch family has a small measurable signal; it also makes the evidence much sparser

An exploratory comparison used the available 2026 regular-season opposing-pitcher exports. It used March–June training (243,851 supported-family pitches), July validation (69,802), then refit through July (313,653) and evaluated August (78,387 pitches, 417 games, 314 pitchers). September's teaching examples were outside both tuning and evaluation.

Each method estimates family frequencies. Sparse groups are blended toward a broader group: pitcher + side toward the global mix, count + side toward that pitcher's arsenal, then previous-family groups toward count + side. July selected a count blending strength of 20 and a previous-family strength of 40 from specified grids. No August result selected those strengths. The previous family is computed from the immediately preceding recorded pitch in the same plate appearance, with gaps labeled unknown. First pitches and cases with no known previous family use the count-and-side estimate unchanged; an extra smoothing step there would add no sequence information.

| August holdout measure | Pitcher + side arsenal | + Count | + Previous family |
|---|---:|---:|---:|
| Family accuracy | 57.19% | 58.54% | 58.64% |
| Log loss, lower is better | 0.86146 | 0.83798 | 0.83680 |
| Brier score, lower is better | 0.53211 | 0.51715 | 0.51581 |
| Median matching raw sample | — | 56 | 26 |
| Test pitches with at least 20 matching earlier observations | — | 83.21% | 60.48% |

Adding the previous family improved family accuracy by **0.103 percentage points** over count + side. Its average log-loss change was −0.001187. In 5,000 paired cluster bootstrap resamples, the 95% interval was about [−0.001786, −0.000611] by game and [−0.001891, −0.000464] by pitcher. This supports a small probability-quality signal in this particular holdout, with substantially reduced raw-sample coverage. It does not establish large practical benefit or generalization to other seasons, leagues, or pitchers. The cohort consists of the available Brewers-opponent exports, not an independently sampled league-wide population.

Decision: keep the first demo's transparent historical count/side frequencies. The sequence comparison is an experiment and does not change the displayed mix. A later sequence-aware feature should retain the broad comparison and its sample size instead of presenting a tiny subgroup as a precise forecast.

### Reproduce the exploration

The small demo download contains only the three featured pitchers. The broader comparison needs the separate 62-query research source manifest. To download those public exports (about 100 MB compressed), reproduce the comparison, and render a labeled comparison figure:

```bash
python scripts/build_pitch_replays.py --download
python scripts/evaluate_pitch_replay_context.py --download
python scripts/plot_pitch_replay_context.py
```

Or use existing full exports:

```bash
python scripts/evaluate_pitch_replay_context.py \
  --history data/raw/brewers_readiness/opposing_pitchers/*.csv.gz
```

The evaluation JSON, per-input decompressed CSV checksums, window-sensitivity results and chart go under ignored `data/processed/`. `docs/pitch-context-sources.json` records the original query URLs and checksums used for the reported findings. Compare the generated report's input checksums with that manifest when reproducing exact numbers: upstream CSVs can be revised. Offline tests do not rerun this empirical study or download from the network.

A second season remains the next independent validation. The August game and pitcher bootstrap checks describe uncertainty within this holdout; neither replaces that new-season test.
