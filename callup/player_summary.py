"""Readable player summaries: fact sheets, prompts, factual checks and report lookup.

The language model only *describes* supplied facts. The statistical prediction comes from
#4's saved run; nothing here creates or changes a prediction. This module has no ML
dependencies so CI can test it; the Hugging Face backend lives in ``callup.hf_generator``.
Facts reuse the dashboard's columns, labels and formatting from ``dashboard_analytics``.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from dashboard_analytics import SETTINGS, fmt, percentiles, qualified

PROMPT_VERSION = "v4"  # v4: prose facts labelled with the headings, plus one worked example
OUTLOOK = "MLB outlook"
HEADINGS_WITH_PREDICTION = ("Strengths", "Concerns", OUTLOOK)
HEADINGS_WITHOUT_PREDICTION = ("Strengths", "Concerns")
NO_PREDICTION_OUTLOOK = (
    "No saved model prediction is available for this player-season, so no MLB outlook is given."
)
MAX_SECTION_WORDS = 90

# The facts use the dashboard's own values, formatting and percentiles (dashboard_analytics),
# so every number in a summary is one the profile page shows beside it. The direction of each
# statistic is worked out here, not by the language model.
COMPARISON_MIN_PA = 100  # the profile's default benchmark ("Benchmark minimum AAA PA")
STRENGTH_PERCENTILE = 60  # favorable percentile at or above this: listed as a strength
CONCERN_PERCENTILE = 40  # at or below this: listed as a concern; in between: not listed
SLIGHT_WOBA_GAP = 0.005  # prediction within this of the baseline: "slightly above/below"

# key -> name, raw-higher phrase, raw-lower phrase, aliases used to find it in text, note.
# Swing rate is left out: "swing" is a banned topic in the checks.
STATS = {
    "batting_avg": ("Batting average", "a higher batting average than most study hitters",
                    "a lower batting average than most study hitters", ["batting average"], ""),
    "aaa_hr": ("Home runs", "more home runs than most study hitters",
               "fewer home runs than most study hitters",
               ["home runs", "home run", "homers", "homer"],
               "a season total that also reflects playing time"),
    "k_pct": ("Strikeout rate", "strikes out more often than most study hitters",
              "strikes out less often than most study hitters",
              ["strikeout rate", "strikeouts", "strikeout", "strikes out", "struck out",
               "striking out", "strike out"], ""),
    "bb_pct": ("Walk rate", "walks more often than most study hitters",
               "walks less often than most study hitters",
               ["walk rate", "walks", "walked", "walk"], ""),
    "contact_rate": ("Contact rate", "makes contact more often than most study hitters",
                     "makes contact less often than most study hitters", ["contact"], ""),
    "hard_hit_rate": ("Hard-hit rate", "hits the ball hard more often than most study hitters",
                      "hits the ball hard less often than most study hitters",
                      ["hard-hit", "hard hit", "hits the ball hard", "hit the ball hard"], ""),
    "ev_mean": ("Average exit velocity", "a higher average exit velocity than most study hitters",
                "a lower average exit velocity than most study hitters",
                ["average exit velocity", "exit velocity"], ""),
    "ev_p90": ("90th-percentile exit velocity",
               "a higher 90th-percentile exit velocity than most study hitters",
               "a lower 90th-percentile exit velocity than most study hitters",
               ["90th-percentile exit velocity", "90th percentile exit velocity"], ""),
}
LOWER_IS_BETTER = {"k_pct"}  # matches the profile chart's flipped strikeout percentile

LIMITATIONS = [
    "MLB wOBA outcomes are provisional and independent validation is still pending, so model "
    "results are preliminary.",
    "The model was evaluated only on players with at least 75 MLB plate appearances in the "
    "following season.",
    "The prediction is next-season MLB wOBA, not a probability of being called up and not a "
    "projected batting line.",
]

SYSTEM_PROMPT = """You write short, factual summaries of a baseball hitter's Triple-A season.
Follow every rule:
1. Write exactly these headings, each on its own line: {headings}. Under each heading write one or two plain sentences. Do not use bullet points, lists or any other heading.
2. Under Strengths, write only about the statistics listed under Strengths. Under Concerns, write only about the statistics listed under Concerns. If a list says none, say that no statistic stands out.
3. Write each number exactly as given, in the same sentence as the name of its statistic. Do not calculate new numbers. Do not mention any statistic that is not listed.
4. Keep the direction words exactly as given, such as "more often" or "fewer". Never reverse them.
5. Do not mention injuries, health, swing or mechanics, scouting opinions, defense, speed, attitude, coaching, or reasons for a promotion or demotion.
6. {outlook_rule}"""

OUTLOOK_RULE = (
    "Under MLB outlook, write one or two sentences that state the model's predicted wOBA and its "
    "comparison with the baseline exactly as given, and say the prediction is preliminary."
)
NO_OUTLOOK_RULE = "There is no model prediction; do not write an MLB outlook or forecast."

# One worked example (an invented hitter) shown before the real facts: a 1.5B model copies the
# layout of what it sees, so it sees plain sentences under the exact headings.
EXAMPLE_FACTS = (
    "Player: Sample Hitter. Triple-A season 2024, 410 plate appearances.\n"
    "Strengths: Walk rate 12.4%, walks more often than most study hitters (81st percentile). "
    "Contact rate 80.2%, makes contact more often than most study hitters (77th percentile).\n"
    "Concerns: Home runs 4, fewer home runs than most study hitters (18th percentile; a season "
    "total that also reflects playing time)."
)
EXAMPLE_OUTLOOK_FACTS = (
    "MLB outlook: the statistical model predicts a 2025 MLB wOBA of .301, below the "
    "training-average baseline of .310. This prediction is preliminary."
)
EXAMPLE_ANSWER = (
    "Strengths\nSample Hitter walks more often than most study hitters, with a walk rate of "
    "12.4% (81st percentile). His contact rate of 80.2% is also higher than most study hitters "
    "(77th percentile).\n\nConcerns\nHe hit 4 home runs, fewer than most study hitters "
    "(18th percentile)."
)
EXAMPLE_OUTLOOK_ANSWER = (
    "\n\nMLB outlook\nThe statistical model predicts a 2025 MLB wOBA of .301, below the "
    "training-average baseline of .310. This prediction is preliminary."
)

BANNED_PATTERNS = {
    "injury or health": r"\binjur|\bhealth|\bhurt\b|\binjured\b|\brehab",
    "mechanics or swing": r"\bmechanic|\bswing|\bstance\b|\bbat speed|\bbat path",
    "scouting opinion": r"\bscout|\btools?\b|\bmakeup\b|\bwork ethic|\battitude|\bcoach",
    "defense or speed": r"\bdefen[cs]|\bglove|\barm strength|\bspeed\b|\bstolen bases?\b|\bsprint",
    "promotion reason": r"\bpromot|\bdemot|\bcalled up because|\bsent down",
    "certainty": r"\bguarantee|\bdefinitely\b|\bcertain to\b|\bwill surely",
    "a statistic that was not supplied": (
        r"\bdoubles?\b|\btriples?\b(?!-A)|\bRBIs?\b|\bruns batted|\bOPS\b|\bOBP\b|\bon-base"
        r"|\bslugging|\bSLG\b|\bBABIP\b|\bISO\b|\bWAR\b|\bbarrels?\b|\blaunch angle"),
}
PEER_COMPARISON = re.compile(
    r"\b(above|below)[- ](average|the league|league|his peers|most|other)|\bleague[- ]average"
    r"|\bpercentile|\bpeers\b|\bbetter than\b|\bworse than\b|\bamong the (best|worst|top)"
    r"|\belite\b|\b(top|bottom) \d", re.IGNORECASE,
)
NUMBER = re.compile(r"(?<![\w.])(?:\d+(?:\.\d+)?|\.\d+)")
BULLET = re.compile(r"(?:^|\s)[-•*]\s")
PLAYING_TIME = re.compile(r"\bplaying time\b|\bopportunit", re.IGNORECASE)
SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
_ALIASES = sorted(((alias, key) for key, spec in STATS.items() for alias in spec[3]),
                  key=lambda pair: -len(pair[0]))
ALIAS_KEY = {alias: key for alias, key in _ALIASES}
MENTION = re.compile(r"\b(" + "|".join(re.escape(a) for a, _ in _ALIASES) + r")\b", re.IGNORECASE)
CLAUSE_BREAK = re.compile(r"[,;:]|\b(?:and|but|while|although|whereas)\b", re.IGNORECASE)
HIGH_WORDS = re.compile(r"\b(high|higher|highest|above|more|many|greater)\b", re.IGNORECASE)
LOW_WORDS = re.compile(r"\b(low|lower|lowest|below|fewer|fewest|less|few)\b", re.IGNORECASE)
GOOD_WORDS = re.compile(r"\b(strong|good|solid|excellent|impressive|elite|great|best|standout)\b",
                        re.IGNORECASE)
BAD_WORDS = re.compile(r"\b(poor|weak\w*|struggl\w*|worst|lacking)\b", re.IGNORECASE)
PREDICTION_CONTEXT = re.compile(r"woba|baseline|predict|model|forecast", re.IGNORECASE)

# --------------------------------------------------------------------------- formatting

def format_woba(value: float) -> str:
    return f"{value:.3f}".removeprefix("0")


def ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def file_version(path) -> str:
    """Same identifier pattern as scripts/train_models.py."""
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------- facts

def input_data_version(paths) -> str:
    """One identifier for every input file the app read (missing files are skipped)."""
    files = sorted({Path(p).resolve() for p in paths if Path(p).is_file()})
    if len(files) == 1:
        return file_version(files[0])
    digest = hashlib.sha256()
    for path in files:
        digest.update(file_version(path).encode())
    return "sha256:" + digest.hexdigest()


def _value(row, key: str) -> str:
    value = fmt(row, key) if key in SETTINGS else "—"
    return "unavailable" if value == "—" else value


def profile_statistics(frame: pd.DataFrame, row) -> list[dict]:
    """The profile chart's percentiles at its default benchmark, sorted into strengths and
    concerns in code (deterministic, no LLM).

    Uses dashboard_analytics.percentiles, so the midrank and the strikeout-rate direction
    (higher percentile = fewer strikeouts) match the "Relative performance" chart.
    """
    peers = qualified(frame, int(row["season"]), COMPARISON_MIN_PA)
    stats = []
    for item in percentiles(row, peers).itertuples(index=False):
        if item.key not in STATS:
            continue
        name, higher, lower, _, note = STATS[item.key]
        percentile = min(max(round(item.percentile), 1), 99)  # favorable direction
        raw_higher = (percentile < 50) if item.key in LOWER_IS_BETTER else (percentile >= 50)
        group = ("strength" if percentile >= STRENGTH_PERCENTILE else
                 "concern" if percentile <= CONCERN_PERCENTILE else "neutral")
        stats.append({
            "key": item.key, "name": name, "value": item.value, "percentile": percentile,
            "group": group, "raw_side": "higher" if raw_higher else "lower",
            "phrase": higher if raw_higher else lower, "note": note,
        })
    return stats


@dataclass(frozen=True)
class SavedPrediction:
    model: str
    split: str
    outcome_year: int
    y_pred: float
    baseline: float | None
    y_true: float | None
    data_version: str
    code_version: str
    code_dirty: bool


def load_prediction_tables(predictions_path, metrics_path):
    """Load #4's saved run (scripts/train_models.py), or (None, None) if it is missing."""
    predictions_path, metrics_path = Path(predictions_path), Path(metrics_path)
    if not predictions_path.exists() or not metrics_path.exists():
        return None, None
    predictions = pd.read_csv(predictions_path)
    required = {
        "player_id", "season", "model", "split", "outcome_year", "y_pred", "y_true",
        "data_version", "code_version", "code_dirty",
    }
    if not required.issubset(predictions.columns):
        raise ValueError("The saved prediction export is missing fields required for summaries")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    models = metrics.get("models") if isinstance(metrics, dict) else None
    if not isinstance(models, dict) or any(not isinstance(run, dict) for run in models.values()):
        raise ValueError("The saved model metrics must contain a mapping of model runs")
    return predictions, metrics


def find_prediction(predictions, metrics, player_id, season, model="ridge"):
    """Return the saved prediction for one player-season, or None when unavailable.

    Raises when the files disagree (duplicate rows, or metrics from a different run), so a
    report is never built from mixed model runs.
    """
    if predictions is None or metrics is None:
        return None
    key = predictions.player_id.eq(player_id) & predictions.season.eq(season)
    rows = predictions.loc[key & predictions.model.eq(model)]
    if rows.empty:
        return None
    if len(rows) > 1:
        raise ValueError(f"Multiple {model} predictions for player {player_id}, season {season}")
    row = rows.iloc[0]
    run = metrics.get("models", {}).get(model)
    if run is None or (run.get("data_version"), run.get("code_version")) != (
            row.data_version, row.code_version):
        raise ValueError("predictions.csv and model_metrics.json come from different runs")
    baseline_rows = predictions.loc[key & predictions.model.eq("training_average")]
    baseline = float(baseline_rows.y_pred.iloc[0]) if len(baseline_rows) == 1 else None
    return SavedPrediction(
        model=model, split=str(row.split), outcome_year=int(row.outcome_year),
        y_pred=float(row.y_pred), baseline=baseline,
        y_true=None if pd.isna(row.y_true) else float(row.y_true),
        data_version=str(row.data_version), code_version=str(row.code_version),
        code_dirty=bool(row.code_dirty),
    )


def baseline_comparison(predicted: str, baseline: str) -> str:
    """How the formatted prediction compares with the formatted baseline, in words."""
    gap = float(predicted) - float(baseline)
    if predicted == baseline:
        return "equal to"
    side = "above" if gap > 0 else "below"
    return f"slightly {side}" if abs(gap) < SLIGHT_WOBA_GAP else side


def build_facts(row, *, prediction: SavedPrediction | None, stats: list[dict],
                data_version: str) -> dict:
    """Canonical fact sheet. Values are formatted as the profile page formats them."""
    pa = row.get("aaa_pa")
    facts = {
        "player": {"player_id": int(row["player_id"]), "name": str(row["name"]),
                   "season": int(row["season"]), "outcome_year": int(row["outcome_year"])},
        "plate_appearances": _value(row, "aaa_pa"),
        "stats": stats,
        "below_benchmark": bool(stats) and bool(pd.notna(pa) and pa < COMPARISON_MIN_PA),
        "prediction": None,
        "limitations": list(LIMITATIONS),
        "versions": {"input_data_version": data_version},
    }
    if prediction is not None:
        predicted = format_woba(prediction.y_pred)
        baseline = None if prediction.baseline is None else format_woba(prediction.baseline)
        facts["prediction"] = {
            "model": prediction.model,
            "predicted_next_season_mlb_woba": predicted,
            "training_average_baseline_woba": baseline,
            "baseline_comparison": None if baseline is None else baseline_comparison(
                predicted, baseline),
            "outcome_year": prediction.outcome_year,
            "split": prediction.split,
        }
        facts["versions"].update({
            "model": prediction.model,
            "prediction_data_version": prediction.data_version,
            "prediction_code_version": prediction.code_version,
            "prediction_code_dirty": prediction.code_dirty,
        })
    return facts


def facts_for_player(frame, player_id, season, *, predictions, metrics, data_version,
                     model="ridge") -> dict:
    """Build facts by player ID and season (never by name). Shared by the script and the app.

    ``frame`` is the dashboard's table from ``dashboard_analytics.load_data()``.
    """
    rows = frame.loc[frame.player_id.eq(player_id) & frame.season.eq(season)]
    if len(rows) != 1:
        raise KeyError(f"Expected one row for player {player_id}, season {season}; got {len(rows)}")
    row = rows.iloc[0]
    return build_facts(
        row, prediction=find_prediction(predictions, metrics, player_id, season, model),
        stats=profile_statistics(frame, row), data_version=data_version,
    )


# --------------------------------------------------------------------------- prompt

def headings_for(facts) -> tuple[str, ...]:
    return HEADINGS_WITH_PREDICTION if facts["prediction"] else HEADINGS_WITHOUT_PREDICTION


def _stat_sentence(stat) -> str:
    detail = f"{ordinal(stat['percentile'])} percentile" + (
        f"; {stat['note']}" if stat["note"] else "")
    return f"{stat['name']} {stat['value']}, {stat['phrase']} ({detail})."


def _fact_lines(facts) -> list[str]:
    """Plain sentences, one line per heading, labelled exactly as the answer's headings."""
    player = facts["player"]
    pa = facts["plate_appearances"]
    lines = [f"Player: {player['name']}. Triple-A season {player['season']}"
             + ("." if pa == "unavailable" else f", {pa} plate appearances.")]
    if not facts["stats"]:
        lines.append("No comparisons with other hitters are supplied.")
    for group, title, none in [
            ("strength", "Strengths", "None of the statistics is clearly better than most"),
            ("concern", "Concerns", "None of the statistics is clearly worse than most")]:
        listed = [_stat_sentence(s) for s in facts["stats"] if s["group"] == group]
        lines.append(f"{title}: " + (" ".join(listed) if listed else f"{none} study hitters."))
    if facts.get("below_benchmark"):
        lines.append(f"Note: this player had fewer than {COMPARISON_MIN_PA} Triple-A plate "
                     "appearances, so the comparisons use a group the player is not part of.")
    prediction = facts["prediction"]
    if prediction:
        text = (f"MLB outlook: the statistical model predicts a {prediction['outcome_year']} "
                f"MLB wOBA of {prediction['predicted_next_season_mlb_woba']}")
        if prediction["training_average_baseline_woba"]:
            text += (f", {prediction['baseline_comparison']} the training-average baseline of "
                     f"{prediction['training_average_baseline_woba']}")
        lines.append(text + ". This prediction is preliminary.")
    else:
        lines.append("No saved model prediction is available.")
    return lines


def build_messages(facts) -> list[dict]:
    with_outlook = facts["prediction"] is not None
    rule = OUTLOOK_RULE if with_outlook else NO_OUTLOOK_RULE
    system = SYSTEM_PROMPT.format(headings=", ".join(headings_for(facts)), outlook_rule=rule)
    example_facts = EXAMPLE_FACTS + ("\n" + EXAMPLE_OUTLOOK_FACTS if with_outlook else
                                     "\nNo saved model prediction is available.")
    example_answer = EXAMPLE_ANSWER + (EXAMPLE_OUTLOOK_ANSWER if with_outlook else "")
    return [{"role": "system", "content": system},
            {"role": "user", "content": example_facts},
            {"role": "assistant", "content": example_answer},
            {"role": "user", "content": "\n".join(_fact_lines(facts))}]


def prompt_sha() -> str:
    template = json.dumps([SYSTEM_PROMPT, OUTLOOK_RULE, NO_OUTLOOK_RULE, EXAMPLE_FACTS,
                           EXAMPLE_OUTLOOK_FACTS, EXAMPLE_ANSWER, EXAMPLE_OUTLOOK_ANSWER,
                           PROMPT_VERSION])
    return "sha256:" + hashlib.sha256(template.encode()).hexdigest()


def fingerprint(facts: dict, llm_config: dict) -> str:
    """Changes when any fact, version, prompt or generation setting changes."""
    payload = {"facts": facts, "llm": llm_config, "prompt_version": PROMPT_VERSION,
               "prompt_sha": prompt_sha()}
    return "sha256:" + hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# --------------------------------------------------------------------------- checking

def parse_sections(text: str, headings) -> dict[str, str]:
    """Split model output on the exact headings; raise ValueError if the shape is wrong."""
    names = "|".join(map(re.escape, HEADINGS_WITH_PREDICTION))
    # "Strengths", "## Strengths", "**Strengths:**" or "Strengths: text on the same line".
    pattern = re.compile(
        r"^[ \t]*(?:#+[ \t]*)?(?:\*\*)?[ \t]*(" + names + r")[ \t]*"
        r"(?:\*\*[ \t]*:?|:(?:[ \t]*\*\*)?|(?=\n|\Z))", re.IGNORECASE | re.MULTILINE)
    matches = list(pattern.finditer(text))
    found = [m.group(1).lower() for m in matches]
    if found != [h.lower() for h in headings]:
        raise ValueError(f"Expected headings {list(headings)}, found {found}")
    sections = {}
    for match, nxt, heading in zip(matches, [*matches[1:], None], headings, strict=True):
        body = text[match.end(): nxt.start() if nxt else len(text)].strip()
        if not body:
            raise ValueError(f"Empty section: {heading}")
        sections[heading] = " ".join(body.split())
    return sections


def _matches_fact(number: str, allowed: list[str]) -> bool:
    value = float(number)
    decimals = len(number.split(".")[1]) if "." in number else 0
    for fact in allowed:
        fact_value = float(fact)
        if math.isclose(value, fact_value) or math.isclose(value, round(fact_value, decimals)):
            return True  # exact, or the same fact written with fewer decimals
    return False


def _mentions(sentence: str) -> list[tuple[str, int, int]]:
    """Statistics named in a sentence, as (key, start, end), longest alias first."""
    return [(ALIAS_KEY[m.group(1).lower()], m.start(), m.end()) for m in MENTION.finditer(sentence)]


def _sentence_numbers(sentence: str, keys, facts) -> list[str]:
    """Numbers a sentence may use: those of the statistics it names, plus context."""
    player = facts["player"]
    allowed = [str(player["season"]), str(player["outcome_year"]), "1", "2", "3"]
    stats = {s["key"]: s for s in facts["stats"]}
    for key in keys:
        if key in stats:
            allowed += NUMBER.findall(stats[key]["value"]) + [str(stats[key]["percentile"])]
        allowed += NUMBER.findall(STATS[key][0])  # the 90 in "90th-percentile exit velocity"
    if "plate appearance" in sentence.lower():
        allowed += NUMBER.findall(facts["plate_appearances"]) + [str(COMPARISON_MIN_PA)]
    prediction = facts["prediction"]
    if prediction and PREDICTION_CONTEXT.search(sentence):
        allowed += [v for v in (prediction["predicted_next_season_mlb_woba"],
                                prediction["training_average_baseline_woba"]) if v]
    return allowed


def _direction_windows(sentence: str, mentions):
    """For each mention: up to 3 words before it and the text after it, both within its clause."""
    for i, (key, start, end) in enumerate(mentions):
        before = sentence[mentions[i - 1][2] if i else 0:start]
        before = " ".join(CLAUSE_BREAK.split(before)[-1].split()[-3:])
        after = sentence[end:mentions[i + 1][1] if i + 1 < len(mentions) else len(sentence)]
        yield key, before + " " + CLAUSE_BREAK.split(after)[0]


def _statistic_checks(heading: str, body: str, facts: dict) -> list[str]:
    """Numbers sit beside their own statistic; directions and sections match the facts."""
    failures = []
    stats = {s["key"]: s for s in facts["stats"]}
    previous: list[str] = []
    for sentence in SENTENCE.split(body):
        mentions = _mentions(sentence)
        keys = [key for key, _, _ in mentions] or previous  # "This ranks..." refers back
        allowed = _sentence_numbers(sentence, keys, facts)
        for number in NUMBER.findall(sentence):
            if not _matches_fact(number, allowed):
                failures.append(f"{heading}: number {number} is not a supplied value of the "
                                "statistic it describes")
        for key, window in _direction_windows(sentence, mentions):
            stat, name = stats.get(key), STATS[key][0]
            if stat is None or stat["group"] == "neutral":
                failures.append(f"{heading}: mentions {name.lower()}, which was not listed")
                continue
            if heading == "Strengths" and stat["group"] == "concern":
                failures.append(f"Strengths: {name.lower()} was listed as a concern")
            if heading == "Concerns" and stat["group"] == "strength":
                failures.append(f"Concerns: {name.lower()} was listed as a strength")
            wrong = []
            if stat["raw_side"] == "lower":
                wrong += HIGH_WORDS.findall(window)
            else:
                wrong += LOW_WORDS.findall(window)
            wrong += (BAD_WORDS if stat["percentile"] >= 50 else GOOD_WORDS).findall(window)
            if wrong:
                failures.append(
                    f"{heading}: calls {name.lower()} '{wrong[0].lower()}', but it is "
                    f"{stat['raw_side']} than most study hitters "
                    f"({ordinal(stat['percentile'])} percentile)")
        if mentions:
            previous = [key for key, _, _ in mentions]
    return failures


def check_report(sections: dict[str, str], facts: dict) -> list[str]:
    """Return reasons to reject the report; an empty list means it passed."""
    failures = []
    for heading, body in sections.items():
        words = len(body.split())
        if words > MAX_SECTION_WORDS:
            failures.append(f"{heading}: {words} words exceeds {MAX_SECTION_WORDS}")
        if BULLET.search(body):
            failures.append(f"{heading}: uses bullet points or a list")
        for topic, pattern in BANNED_PATTERNS.items():
            if re.search(pattern, body, re.IGNORECASE):
                failures.append(f"{heading}: unsupported claim about {topic}")
        # The home-run note is a general caveat. Copied word for word it is fine; turned into a
        # reason ("only 2 home runs, reflecting his playing time") it is a claim the facts lack.
        if PLAYING_TIME.search(body.replace(STATS["aaa_hr"][4], "")):
            failures.append(f"{heading}: unsupported claim about playing time")
        if not facts["stats"] and PEER_COMPARISON.search(body):
            failures.append(f"{heading}: comparison with other hitters, but none was supplied")
        failures += _statistic_checks(heading, body, facts)
    prediction = facts["prediction"]
    if prediction and OUTLOOK in sections:
        outlook = sections[OUTLOOK]
        if prediction["predicted_next_season_mlb_woba"] not in re.sub(r"\b0\.(?=\d)", ".", outlook):
            failures.append("MLB outlook: does not state the saved prediction")
        failures += _baseline_direction(outlook, prediction)
    return list(dict.fromkeys(failures))  # each reason once, in order


def _baseline_direction(outlook: str, prediction: dict) -> list[str]:
    baseline = prediction["training_average_baseline_woba"]
    if baseline is None:
        return []
    above = float(prediction["predicted_next_season_mlb_woba"]) > float(baseline)
    for sentence in re.split(r"(?<=[.!?])\s+", outlook):
        if "baseline" not in sentence.lower():
            continue
        says_above = re.search(r"\b(above|higher|exceeds|better)\b", sentence, re.IGNORECASE)
        says_below = re.search(r"\b(below|lower|under|worse)\b", sentence, re.IGNORECASE)
        if (says_above and not says_below and not above) or (says_below and not says_above
                                                             and above):
            return ["MLB outlook: states the wrong direction versus the baseline"]
    return []


def finalize_sections(sections: dict[str, str], facts: dict) -> dict[str, str]:
    """Add the fixed outlook text when no prediction exists (the LLM never writes one)."""
    if facts["prediction"] is None:
        return {**sections, OUTLOOK: NO_PREDICTION_OUTLOOK}
    return sections


# --------------------------------------------------------------------------- reports

def report_path(report_dir, player_id, season) -> Path:
    return Path(report_dir) / f"{int(player_id)}_{int(season)}.json"


def make_report(facts, raw_text, llm_config, generated_at, runtime=None) -> dict:
    """``llm_config`` decides staleness; ``runtime`` (device, library versions) is recorded."""
    headings = headings_for(facts)
    try:
        sections = parse_sections(raw_text, headings)
        failures = check_report(sections, facts)
    except ValueError as error:
        sections, failures = {}, [str(error)]
    return {
        "player_id": facts["player"]["player_id"],
        "season": facts["player"]["season"],
        "name": facts["player"]["name"],
        "status": "rejected" if failures else "ok",
        "check_failures": failures,
        "sections": finalize_sections(sections, facts) if not failures else sections,
        "raw_output": raw_text,
        "facts": facts,
        "fingerprint": fingerprint(facts, llm_config),
        "llm": llm_config,
        "llm_runtime": runtime or {},
        "prompt_version": PROMPT_VERSION,
        "prompt_sha": prompt_sha(),
        "messages": build_messages(facts),
        "generated_at": generated_at,
    }


@dataclass(frozen=True)
class ReportLookup:
    status: str  # ok | missing | stale | rejected | invalid
    report: dict | None = None
    reason: str = ""

    @property
    def available(self) -> bool:
        return self.status == "ok"


def load_report(report_dir, player_id, season, current_facts: dict) -> ReportLookup:
    """Load the report for exactly this player-season and check it is current and passed."""
    path = report_path(report_dir, player_id, season)
    if not path.exists():
        return ReportLookup("missing", reason="No report has been generated for this player-season.")
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        identity = (int(report["player_id"]), int(report["season"]))
        sections = report["sections"]
        if (
            not isinstance(report["llm"], dict)
            or not isinstance(sections, dict)
            or not all(isinstance(body, str) for body in sections.values())
        ):
            raise ValueError("The saved report has invalid sections or model metadata.")
    except (OSError, ValueError, KeyError, TypeError) as error:
        return ReportLookup("invalid", reason=f"Report file could not be read: {error}")
    if identity != (int(player_id), int(season)):
        return ReportLookup("invalid", reason="Report belongs to a different player-season.")
    if report.get("fingerprint") != fingerprint(current_facts, report.get("llm", {})):
        return ReportLookup("stale", report,
                            "Statistics, prediction, model or prompt changed since generation.")
    if report.get("status") != "ok" or check_report(
            {k: v for k, v in sections.items()
             if not (k == OUTLOOK and current_facts["prediction"] is None)}, current_facts):
        return ReportLookup("rejected", report, "The report failed the factual checks.")
    return ReportLookup("ok", report)
