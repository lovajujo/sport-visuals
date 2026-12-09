"""Streamlit shot map built on StatsBomb open data.

Run:  streamlit run shotmap_app.py
Optional: STATSBOMB_LOCAL=/path/to/open-data/data for fast offline use.
"""
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from mplsoccer import VerticalPitch

import statsbomb_data as sb

st.set_page_config(page_title="Shot map", layout="centered")

COLORS = {"goal": "red", "on target": "blue", "off target": "black"}
XG_SCALE = 1000  # marker area = xG * XG_SCALE, as in the original notebook

# Stat cards wrap onto as many rows as the available width needs, so they stay
# fully visible on phones and when the sidebar is open.
CARD_CSS = """
<style>
.stat-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(105px, 1fr));
    gap: 8px;
    margin: 0 0 12px 0;
}
.stat-card {
    background: rgba(128, 128, 128, 0.15);
    color: inherit;
    border-radius: 8px;
    padding: 8px 10px;
    min-width: 0;
}
.stat-label {
    font-size: 0.72rem;
    opacity: 0.7;
    line-height: 1.2;
}
.stat-value {
    font-size: 1.25rem;
    font-weight: 600;
    line-height: 1.3;
    overflow-wrap: anywhere;
}
</style>
"""


@st.cache_data(show_spinner=False)
def get_competitions() -> pd.DataFrame:
    comps = sb.load_competitions()
    return comps[comps["competition_gender"] == "male"].reset_index(drop=True)


@st.cache_data(show_spinner=False)
def get_matches(competition_id: int, season_id: int) -> pd.DataFrame:
    return sb.load_matches(competition_id, season_id)


def get_teams(competition_id: int, season_id: int) -> list[str]:
    m = get_matches(competition_id, season_id)
    return sorted(set(m["home_team"]) | set(m["away_team"]))


def count_games(competition_id: int, season_id: int, team: str, home_away: str) -> int:
    """Games the team played, respecting only the Home / Away filter."""
    m = get_matches(competition_id, season_id)
    home, away = (m["home_team"] == team), (m["away_team"] == team)
    if home_away == "Home":
        return int(home.sum())
    if home_away == "Away":
        return int(away.sum())
    return int((home | away).sum())


@st.cache_data(show_spinner=False)
def get_team_shots(competition_id: int, season_id: int, team: str) -> pd.DataFrame:
    return sb.load_team_shots(competition_id, season_id, team)


def stat_cards(items: list[tuple[str, str]]) -> str:
    cards = "".join(
        f'<div class="stat-card"><div class="stat-label">{label}</div>'
        f'<div class="stat-value">{value}</div></div>'
        for label, value in items
    )
    return f'<div class="stat-grid">{cards}</div>'


def draw_shotmap(filtered: pd.DataFrame, team: str, competition: str, season: str):
    pitch = VerticalPitch(pitch_type="statsbomb", half=True, line_color="black")
    fig, ax = pitch.draw(figsize=(7, 7))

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
    pitch.scatter(filtered["x"].mean(), filtered["y"].mean(),
                  edgecolor="green", color="#49F527", s=100, ax=ax)

    ax.set_title(f"{team}\n{competition} {season}", fontsize=14)
    return fig


# ---------------------------------------------------------------- sidebar
st.sidebar.header("Filters")
comps = get_competitions()

seasons = sorted(comps["season_name"].unique(), reverse=True)
season = st.sidebar.selectbox(
    "Season", seasons,
    index=seasons.index("2015/2016") if "2015/2016" in seasons else 0,
)

season_comps = comps[comps["season_name"] == season].sort_values("competition_name")
comp_names = season_comps["competition_name"].tolist()
competition = st.sidebar.selectbox(
    "Competition", comp_names,
    index=comp_names.index("La Liga") if "La Liga" in comp_names else 0,
)
row = season_comps[season_comps["competition_name"] == competition].iloc[0]
comp_id, season_id = int(row["competition_id"]), int(row["season_id"])

team = st.sidebar.selectbox("Team", get_teams(comp_id, season_id))
scored_conceded = st.sidebar.selectbox("Scored / Conceded", ["Scored", "Conceded"])
home_away = st.sidebar.selectbox("Home / Away", ["All", "Home", "Away"])
shot_type = st.sidebar.selectbox("Shot type", ["All shots", "On target", "Off target", "Goal"])
half = st.sidebar.selectbox("Half", ["Full time", "1st half", "2nd half"])
play_pattern = st.sidebar.selectbox("Play pattern", ["All"] + sb.PLAY_PATTERNS)

# ---------------------------------------------------------------- main
st.markdown(CARD_CSS, unsafe_allow_html=True)
st.title("Shot map", anchor=False)
st.caption("Marker size = StatsBomb xG. Red = goal, blue = on target, hollow = off target "
           "(incl. blocked). Green dot = average shot position.")

with st.spinner(f"Loading {team} matches (first load can take a minute)…"):
    shots = get_team_shots(comp_id, season_id, team)

filtered = sb.filter_shots(shots, team, home_away, scored_conceded, shot_type, half, play_pattern)

if filtered.empty:
    st.warning("No shots match these filters.")
    st.stop()

st.markdown(
    stat_cards([
        ("Games", f"{count_games(comp_id, season_id, team, home_away)}"),
        ("Attempts", f"{len(filtered)}"),
        ("Goals", f"{int((filtered['shot_result'] == 'goal').sum())}"),
        ("Total xG", f"{filtered['xg'].sum():.2f}"),
        ("Avg. xG", f"{filtered['xg'].mean():.3f}"),
    ]),
    unsafe_allow_html=True,
)
fig = draw_shotmap(filtered, team, competition, season)
st.pyplot(fig)
plt.close(fig)

st.caption("Data: StatsBomb open data (https://github.com/statsbomb/open-data). "
           "Please credit StatsBomb when publishing.")
