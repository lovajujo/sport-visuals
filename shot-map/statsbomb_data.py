"""Data layer for the StatsBomb shot map (no Streamlit dependency, so it is testable).

Reads StatsBomb open data either from a local clone of
https://github.com/statsbomb/open-data (set STATSBOMB_LOCAL=/path/to/open-data/data)
or straight from GitHub raw URLs.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

RAW_BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"

# StatsBomb shot outcomes -> the three classes used in the original notebook.
# "on target" = saved (incl. saved to post). Blocked / off / wayward / post = "off target".
OUTCOME_TO_RESULT = {
    "Goal": "goal",
    "Saved": "on target",
    "Saved to Post": "on target",
    "Post": "off target",
    "Off T": "off target",
    "Wayward": "off target",
    "Blocked": "off target",
    "Saved Off Target": "off target",
}

SHOT_COLUMNS = [
    "match_id", "match_date", "match_week", "home_team", "away_team", "team",
    "player", "minute", "period", "half", "x", "y", "xg", "outcome",
    "shot_result", "body_part", "shot_type", "play_pattern",
]

# StatsBomb play_pattern values, as used in the event data.
PLAY_PATTERNS = [
    "Regular Play", "From Corner", "From Free Kick", "From Throw In",
    "From Kick Off", "From Goal Kick", "From Counter", "From Keeper", "Other",
]

_session = requests.Session()


def _read_json(rel_path: str):
    local = os.environ.get("STATSBOMB_LOCAL")
    if local:
        with open(os.path.join(local, rel_path), encoding="utf-8") as f:
            return json.load(f)
    r = _session.get(f"{RAW_BASE}/{rel_path}", timeout=60)
    r.raise_for_status()
    return r.json()


def load_competitions() -> pd.DataFrame:
    comps = pd.DataFrame(_read_json("competitions.json"))
    return comps.sort_values(["competition_name", "season_name"], ascending=[True, False])


def load_matches(competition_id: int, season_id: int) -> pd.DataFrame:
    rows = []
    for m in _read_json(f"matches/{competition_id}/{season_id}.json"):
        rows.append({
            "match_id": m["match_id"],
            "match_date": m["match_date"],
            "match_week": m.get("match_week"),
            "home_team": m["home_team"]["home_team_name"],
            "away_team": m["away_team"]["away_team_name"],
            "home_score": m.get("home_score"),
            "away_score": m.get("away_score"),
        })
    return pd.DataFrame(rows)


def extract_shots(events: list[dict], match_row: dict) -> list[dict]:
    """Pull shot events out of one match's event list."""
    out = []
    for e in events:
        if e.get("type", {}).get("name") != "Shot":
            continue
        period = e.get("period")
        if period == 5:  # penalty shoot-out is not open-play data
            continue
        loc = e.get("location")
        if not loc:
            continue
        shot = e.get("shot", {})
        outcome = shot.get("outcome", {}).get("name")
        out.append({
            "match_id": match_row["match_id"],
            "match_date": match_row["match_date"],
            "match_week": match_row["match_week"],
            "home_team": match_row["home_team"],
            "away_team": match_row["away_team"],
            "team": e["team"]["name"],
            "player": e.get("player", {}).get("name"),
            "minute": e.get("minute"),
            "period": period,
            "half": {1: "first", 2: "second"}.get(period, "extra time"),
            "x": loc[0],
            "y": loc[1],
            "xg": shot.get("statsbomb_xg"),
            "outcome": outcome,
            "shot_result": OUTCOME_TO_RESULT.get(outcome, "off target"),
            "body_part": shot.get("body_part", {}).get("name"),
            "shot_type": shot.get("type", {}).get("name"),
            "play_pattern": e.get("play_pattern", {}).get("name"),
        })
    return out


def _match_shots(match_row: dict) -> list[dict]:
    return extract_shots(_read_json(f"events/{match_row['match_id']}.json"), match_row)


def load_team_shots(competition_id: int, season_id: int, team: str, workers: int = 8) -> pd.DataFrame:
    """All shots (for and against) in every match the team played that season."""
    matches = load_matches(competition_id, season_id)
    matches = matches[(matches["home_team"] == team) | (matches["away_team"] == team)]
    rows = matches.to_dict("records")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_match_shots, rows))
    shots = pd.DataFrame([s for r in results for s in r], columns=SHOT_COLUMNS)
    shots["xg"] = pd.to_numeric(shots["xg"]).fillna(0.0)
    return shots


def filter_shots(shots: pd.DataFrame, team: str, home_away: str = "All",
                 scored_conceded: str = "Scored", shot_type: str = "All shots",
                 half: str = "Full time", play_pattern: str = "All") -> pd.DataFrame:
    """Same filter logic as the original notebook's plot_shots()."""
    f = shots[(shots["home_team"] == team) | (shots["away_team"] == team)]

    if home_away == "Home":
        f = f[f["home_team"] == team]
    elif home_away == "Away":
        f = f[f["away_team"] == team]

    if scored_conceded == "Scored":
        f = f[f["team"] == team]
    elif scored_conceded == "Conceded":
        f = f[f["team"] != team]

    if shot_type in ("On target", "Off target", "Goal"):
        f = f[f["shot_result"] == shot_type.lower()]

    if half == "1st half":
        f = f[f["period"] == 1]
    elif half == "2nd half":
        f = f[f["period"] == 2]

    if play_pattern != "All":
        f = f[f["play_pattern"] == play_pattern]

    return f
