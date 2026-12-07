# Hitter presets: instructions, evidence and behavior

The same instruction can produce different choices for two hitters because its starting point is each hitter's measured swing profile. No player receives an invented personal preset or anticipation bonus. Default is Normal approach for everyone; users schedule alternatives per plate appearance.

## Historical context, not numerical calibration

- [Betts: early-count aggression encouraged by his manager](https://www.mlb.com/news/mookie-betts-hits-grand-slam-against-yankees-c271595032).
- [Freeman: situational changes with runners aboard](https://www.mlb.com/news/freddie-freeman-extreme-splits-with-runners-on-base).
- [Ohtani: consistency of approach](https://www.mlb.com/video/shohei-ohtani-on-his-approach-at-the-plate).

These historical accounts motivate familiar instructions. They do not establish each hitter's current intent, identify pitch recognition, or measure a causal effect of using these presets. Current numerical baselines come only from the frozen eligible Statcast history; preset interventions below are explicit assumptions.

## Version 1 rule specification

For observed swing probability p and multiplier m, adjusted probability is `m*p / (1-p+m*p)`. Endpoints 0 and 1 remain endpoints. This changes willingness to offer, not contact outcomes. No effect is estimated for what a real hitter expected.

| Preset ID | Before two strikes | Fallback |
|---|---|---|
| normal | Unchanged observed offer probability | Unchanged |
| attack_early | First two pitches only: heart odds ×1.7, edge ×1.4, outside unchanged | Normal afterward |
| first_fastball | Pitch one only: fastball ×1.7, other families ×0.35; then location factor below | Normal afterward |
| fastballs | Fastball ×1.7, other families ×0.35; then location factor | Normal with two strikes |
| breaking | Breaking ball ×1.7, other families ×0.35; then location factor | Normal with two strikes |
| work_count | Zero strikes: heart ×0.85, edge ×0.55, outside ×0.6. One strike: heart unchanged, edge ×0.8, outside ×0.75 | Normal with two strikes |
| take_first | First pitch offer probability = 0 | Normal afterward |
| wait_breaking | Breaking ball ×1.7, other families ×0.2; then location factor, with edge ×0.7 | Normal with two strikes |

Hunting location factor: heart ×1.15, outside ×0.6, edge unchanged except Wait breaking's ×0.7. There is no extra hit reward for the preferred family. These factors intentionally make instructions behaviorally distinct but require validation before any real strategic recommendation. A batter can still chase, take a strike, miss a preferred pitch, or hit an unpreferred one.

Custom Advanced rules replace the preset's factors, preserving the stored schedule for later use. A forced take yields zero offer probability; normal fallback preserves observed offers. A custom family focus uses ×1.7 for that family and ×0.35 for other families. These rules, including two-strike behavior, are visible in the editor.

## Schedule and review

Each hitter's plan stores `defaultPreset`, `byPA` overrides for `1`, `2`, `3`, `4plus`, and optional custom rules. Missing overrides inherit the default. Plate appearances include walks; counts reset after every completed PA. An approach is locked for that PA, rather than reselecting it halfway through. The preset resolves before the next pitch is sampled; stochastic offers condition on the resulting pitch family/location.

The ledger records actual scheduled instruction, trip number and outcome. Approach groups report PA-weighted pitches/PA, hits, walks, strikeouts, chases/outside pitches, called strikes and whiffs/swings. They are descriptive because groups may contain different hitters/situations. Only whole-schedule repeated simulations are compared with the Normal baseline, and that comparison remains model-specific.

## Checks and interpretation

`node scripts/evaluate_hitter_presets.mjs` runs 600 simulations using the prepared model by default. The original pre-audit 25-seed check completed every inning and conserved runners/runs. Normal averaged 3.76–5.88 runs against the three selected pitchers; Work count generally increased pitches/PA, while Attack early reduced them against King and Ray. This is a behavior sanity check, not a held-out evaluation. Patient presets still produced elevated walk rates, so avoid claims of strategic optimality. No coefficients were tuned to force plausible scores.

The subsequent [manager-mode audit](manager-mode-review.md) supersedes those original score summaries: it adds observed taken calls, seven relievers, manager policies, chronological component checks and independent-seed candidate selection. Preset multipliers remain assumptions. The analyzed per-hitter candidate can be loaded explicitly when its model and engine hashes match.
