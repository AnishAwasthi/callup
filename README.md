# CallUp

CallUp is an interactive baseball dashboard for exploring how hitters perform in Triple-A and MLB.

## What you can explore

- **What Changed?** Investigate a hitter’s slump or hot streak by comparing two back-to-back stretches of 50 plate appearances. See whether pitchers changed what they threw, whether the hitter chased or missed more often, and review example at-bats. Start with Aaron Judge’s April 2024 slump or choose another hitter from the 2023–2025 MLB data.
- **Player profiles and strike-zone maps.** Pick a hitter and a Triple-A season to see batting stats and compare where pitchers threw to that hitter in Triple-A and MLB. Filter by pitch type or handedness, then click a zone to inspect the pitches and outcomes there.
- **Hugging Face player summaries.** A model running locally writes a short report on a hitter’s strengths and concerns. CallUp checks the text against the supplied facts and displays saved reports on player profiles. [Generate player summaries](docs/player-summary.md)
- **Play.** Guess the next pitch in a [historical at-bat](docs/guess-next-pitch.md), or try the [Dodgers–Padres simulator](docs/team-simulator.md).

## Run locally

Install Python 3.13, then clone the repo and start the dashboard.

```bash
git clone https://github.com/AnishAwasthi/callup.git
cd callup
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m streamlit run app.py
```

On Windows, use `py -3.13 -m venv .venv` and `.venv\Scripts\Activate.ps1` for the first two commands.

Open the URL printed in the terminal. The repository includes the shared data for **Players**, the strike-zone maps, and **What Changed?**. To fill in advanced hitting stats, run `python scripts/combine_features.py --rebuild` once. The linked guides cover the optional summary and game setup.

[Data guide](docs/data-access.md) · [Study methods](docs/methodology.md)
