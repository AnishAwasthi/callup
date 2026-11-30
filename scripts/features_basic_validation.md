# Basic hitting statistics validation

Run `python scripts/features_basic.py` from the repository root to produce
`data/processed/features_basic.csv` from the shared 2023–2024 Triple-A pitch files
and hitter-season roster. The output has one row for each of the 926 roster keys
(`player_id, season`). The roster also supplies saved API Triple-A PA for the
coverage diagnostic `pa_gap = pa - aaa_pa`.

## Counting rules

- Count one completed batting turn per season, game and at-bat number using the
  last terminal event. Exclude `truncated_pa`. Strikeouts include
  `strikeout_double_play`. Walks include `intent_walk`. Divide both by completed PA.
- Eligible pitches are cohort rows with a description, excluding
  `automatic_ball` and `automatic_strike`. Those automatic events can still end
  a PA. Eligible pitches in truncated batting turns still count toward pitch rates.
- Contact includes `hit_into_play`, `foul`, `foul_tip`, `foul_bunt`,
  `bunt_foul_tip` and `foul_pitchout`. Swings include those six outcomes plus
  `swinging_strike`, `swinging_strike_blocked`, `missed_bunt` and
  `swinging_pitchout`. A plain `pitchout` counts as a pitch. Swing rate divides
  swings by eligible pitches. Contact rate divides contacts by swings.
- Zero denominators give blank rates. Roster rows without observed pitches
  retain blank counts and rates.

## Full-snapshot checks

All 926 keys are unique and match the roster. All rates are present and between
0 and 1, with contacts at most swings and swings at most eligible pitches.
The eligible-pitch total excludes 2,910 automatic balls and 441 automatic strikes.
Walk counts agree with the saved API for all rows.

| 2023 hitter | K% inputs | BB% inputs | Swing rate inputs | Contact rate inputs |
| --- | --- | --- | --- | --- |
| Abraham Almonte | 41 / 159 | 24 / 159 | 297 / 710 | 225 / 297 |
| Daniel Murphy | 18 / 169 | 20 / 169 | 288 / 627 | 251 / 288 |
| Matt Adams | 113 / 401 | 26 / 401 | 847 / 1,531 | 590 / 847 |
| Bo Naylor (Columbus) | 52 / 270 | 49 / 270 | 459 / 1,148 | 357 / 459 |

The archive has 303,944 completed PA after excluding 683 truncated events from
the roster's 304,627 observed terminal events. Completed PA and strikeouts differ
from saved API totals for the same 12 player-seasons, by the same signed amount
in both categories. Matt Adams, Tyler Naquin, Yonathan Daza, Richie Martin Jr.,
Andrew Velazquez and Sal Frelick in 2023, and Sam Huff in 2024, each have one
fewer PA and strikeout. Travis Blankenhorn, Jared Oliva, Cam Devanney and Tyler
Soderstrom in 2023, and Matt Whatley in 2024, each have one more. The net gap is
−2 in both categories. The source of the strikeout discrepancies remains
unresolved. The output retains the archive counts and records each PA gap.
