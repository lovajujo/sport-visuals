"""Streamlit shot map built on StatsBomb open data.

Run:  streamlit run shotmap_app.py
Optional: STATSBOMB_LOCAL=/path/to/open-data/data for fast offline use.
"""
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from mplsoccer import VerticalPitch

import statsbomb_data as sb

st.set_page_config(page_title="StatsBomb Shot Map", page_icon="⚽", layout="wide")

COLORS = {"goal": "red", "on target": "blue", "off target": "black"}
XG_SCALE = 1000  # marker area = xG * XG_SCALE, as in the original notebook


@st.cache_data(show_spinner=False)
def get_competitions() -> pd.DataFrame:
    comps = sb.load_competitions()
    return comps[comps["competition_gender"] == "male"].reset_index(drop=True)


@st.cache_data(show_spinner=False)
def get_teams(competition_id: int, season_id: int) -> list[str]:
    m = sb.load_matches(competition_id, season_id)
    return sorted(set(m["home_team"]) | set(m["away_team"]))


@st.cache_data(show_spinner=False)
def get_team_shots(competition_id: int, season_id: int, team: str) -> pd.DataFrame:
    return sb.load_team_shots(competition_id, season_id, team)


def draw_shotmap(filtered: pd.DataFrame, team: str, title: str, filters: list[str]):
    pitch = VerticalPitch(pitch_type="statsbomb", half=True, line_color="black")
    fig, ax = pitch.draw(figsize=(7, 8))

    x_avg, y_avg, xg_avg = filtered["x"].mean(), filtered["y"].mean(), filtered["xg"].mean()

    for outcome, color in COLORS.items():
        sub = filtered[filtered["shot_result"] == outcome]
        if sub.empty:
            continue
        sizes = sub["xg"].clip(lower=0.01) * XG_SCALE
        if outcome == "off target":
            pitch.scatter(sub["x"], sub["y"], s=sizes, facecolors="none",
                          edgecolors=color, linewidth=2, ax=ax)
        else:
            pitch.scatter(sub["x"], sub["y"], s=sizes, color=color,
                          edgecolor="grey", ax=ax)
    pitch.scatter(x_avg, y_avg, edgecolor="green", color="#49F527", s=100, ax=ax)

    ax.set_title(f"SHOTMAP\n{title} - {team}", fontsize=14)
    ax.text(0, 1.10,
            f"Filtered shots: {len(filtered)}\nFilters: {', '.join(filters)}\n"
            f"Avg. xG: {xg_avg:.3f}",
            ha="left", va="bottom", fontsize=10, transform=ax.transAxes)
    ax.text(0, 1.065, f"Avg. position: x: {x_avg:.1f}, y: {y_avg:.1f}",
            ha="left", va="bottom", fontsize=10, color="#2fb516", transform=ax.transAxes)
    return fig


# ---------------------------------------------------------------- sidebar
st.sidebar.header("Filters")
comps = get_competitions()
comps["label"] = comps["competition_name"] + " " + comps["season_name"]

default_idx = 0
for pref in ("La Liga 2015/2016", "Premier League 2015/2016"):
    hit = comps.index[comps["label"] == pref]
    if len(hit):
        default_idx = int(hit[0])
        break

label = st.sidebar.selectbox("Competition / season", comps["label"], index=default_idx)
row = comps[comps["label"] == label].iloc[0]
comp_id, season_id = int(row["competition_id"]), int(row["season_id"])

team = st.sidebar.selectbox("Team", get_teams(comp_id, season_id))
scored_conceded = st.sidebar.selectbox("Scored / Conceded", ["Scored", "Conceded"])
home_away = st.sidebar.selectbox("Home / Away", ["All", "Home", "Away"])
shot_type = st.sidebar.selectbox("Shot type", ["All shots", "On target", "Off target", "Goal"])
half = st.sidebar.selectbox("Half", ["Full time", "1st half", "2nd half"])
situation = st.sidebar.selectbox("Situation", ["All", "Open play", "Set piece", "Penalty"])

# ---------------------------------------------------------------- main
st.title("⚽ Shot map – StatsBomb open data")
st.caption("Marker size = StatsBomb xG. Red = goal, blue = on target, hollow = off target "
           "(incl. blocked). Green dot = average shot position.")

with st.spinner(f"Loading {team} matches (first load can take a minute)…"):
    shots = get_team_shots(comp_id, season_id, team)

filtered = sb.filter_shots(shots, team, home_away, scored_conceded, shot_type, half, situation)

if filtered.empty:
    st.warning("No shots match these filters.")
    st.stop()

filters = [team, home_away, scored_conceded, shot_type, half, situation]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Shots", len(filtered))
c2.metric("Goals", int((filtered["shot_result"] == "goal").sum()))
c3.metric("Total xG", f"{filtered['xg'].sum():.1f}")
c4.metric("xG / shot", f"{filtered['xg'].mean():.3f}")

left, _ = st.columns([2, 1])
with left:
    fig = draw_shotmap(filtered, team, label, filters)
    st.pyplot(fig)
    plt.close(fig)

with st.expander("Shot data"):
    st.dataframe(
        filtered[["match_date", "home_team", "away_team", "team", "player", "minute",
                  "outcome", "xg", "shot_type", "body_part", "x", "y"]]
        .sort_values(["match_date", "minute"]).reset_index(drop=True),
        use_container_width=True,
    )

st.caption("Data: StatsBomb open data (https://github.com/statsbomb/open-data). "
           "Please credit StatsBomb when publishing.")
