"""Pass map and pass network on StatsBomb open data. One file, run with:  streamlit run pass_map.py

How the file is organised (top to bottom):
  1. Settings and small helpers
  2. Loading data from StatsBomb (cached, so each download happens only once)
  3. Pass map: preparing passes and carries, filters, numbers
  4. Pass network: positions or players, edges, numbers
  5. Drawing the two charts
  6. The page itself (sidebar, filters, tabs)
Streamlit runs this whole file from top to bottom every time you click something.
"""
import html
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from mplsoccer import Pitch
from statsbombpy import sb

warnings.filterwarnings("ignore")

# ============================================================================
# 1. SETTINGS AND SMALL HELPERS
# ============================================================================
YARD_TO_M = 0.9144                 # StatsBomb coordinates are in yards (pitch 120 x 80)
GOAL_X, GOAL_Y = 120, 40           # centre of the goal the team attacks
# Arial (or its look-alike Liberation Sans); DejaVu Sans is the safe fallback
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"]

RED_CARDS = ("Red Card", "Second Yellow")

BG, LINE, TEXT = "white", "black", "black"     # white pitch, black lines, black text
BLUE, ORANGE = "#1c7ed6", "#f76707"            # complete / incomplete passes (colour-blind safe)
CARRY = BLUE                                   # carries use the pass colour; the dashed line tells them apart
NODE_COLOR, SUB_COLOR = "#0b3d91", "#8ecdf5"          # network circles: deep blue = starting player, light blue = substitute
NODE_EDGE, ARROW_COLOR = "#1b2a30", "#d9480f"          # circle outline, arrows

# Short codes for the network circles in the Positions view. StatsBomb position name -> code.
POSITION_CODES = {
    "Goalkeeper": "GK",
    "Right Back": "RB", "Left Back": "LB",
    "Right Center Back": "RCB", "Center Back": "CB", "Left Center Back": "LCB",
    "Right Wing Back": "RWB", "Left Wing Back": "LWB",
    "Right Defensive Midfield": "RDM", "Center Defensive Midfield": "CDM",
    "Left Defensive Midfield": "LDM",
    "Right Midfield": "RM", "Right Center Midfield": "RCM", "Center Midfield": "CM",
    "Left Center Midfield": "LCM", "Left Midfield": "LM",
    "Right Attacking Midfield": "RAM", "Center Attacking Midfield": "CAM",
    "Left Attacking Midfield": "LAM",
    "Right Wing": "RW", "Left Wing": "LW",
    "Right Center Forward": "RCF", "Center Forward": "CF", "Left Center Forward": "LCF",
    "Secondary Striker": "SS", "Striker": "ST",
}


def code_of(position_name):
    """'Right Center Back' -> 'RCB'. Unknown names fall back to their initials."""
    return POSITION_CODES.get(position_name, "".join(w[0] for w in position_name.split()))


def col(df, name, default=np.nan):
    """A column if it exists. StatsBomb leaves out columns that are empty for a match."""
    return df[name] if name in df.columns else pd.Series(default, index=df.index)


def show(value, unit="", signed=False):
    """A number as text for the page, or a dash when there is nothing to show."""
    return "–" if pd.isna(value) else f"{value:{'+' if signed else ''}.1f}{unit}"


def split_xy(series):
    """A column of [x, y] pairs -> two arrays (x values, y values)."""
    arr = np.array([[v[0], v[1]] for v in series], dtype=float).reshape(-1, 2)
    return arr[:, 0], arr[:, 1]


# ============================================================================
# 2. LOADING DATA (cached: the second request for the same thing is instant)
# ============================================================================
@st.cache_data(show_spinner="Loading competitions...", ttl=24 * 3600)
def load_competitions():
    return sb.competitions()


@st.cache_data(show_spinner="Loading matches...")
def load_matches(competition_id, season_id):
    return sb.matches(competition_id=competition_id, season_id=season_id)


@st.cache_data(show_spinner=False)
def load_match_actions(match_id):
    """Passes and carries of a match (both teams) as two small tables. Used by the pass map."""
    events = sb.events(match_id=match_id)
    return prepare_passes(events, match_id), prepare_carries(events, match_id)


@st.cache_data(show_spinner="Loading match events...", max_entries=6)
def load_events(match_id):
    """All events of one match. Used by the pass network."""
    return sb.events(match_id=match_id)


@st.cache_data(show_spinner=False)
def load_lineup_info(match_id):
    """player name -> (kit number, nickname or name), for starters and substitutes."""
    info = {}
    try:
        for lineup in sb.lineups(match_id=match_id).values():
            for _, r in lineup.iterrows():
                nick = r.get("player_nickname")
                info[r["player_name"]] = (r.get("jersey_number"),
                                          nick if pd.notna(nick) else r["player_name"])
    except Exception:
        pass
    return info


# ============================================================================
# 3. PASS MAP: PREPARING PASSES AND CARRIES, FILTERS, NUMBERS
# ============================================================================
def box_flags(sx, sy, ex, ey):
    """Does the action start / end inside the opponent's penalty area?"""
    return ((sx >= 102) & (sy >= 18) & (sy <= 62)), ((ex >= 102) & (ey >= 18) & (ey <= 62))


def prepare_passes(events, match_id):
    """Keep passes only, and add coordinates, lengths and the yes/no columns used by the metrics."""
    p = events[events["type"] == "Pass"]
    p = p.dropna(subset=["location", "pass_end_location"])
    if p.empty:
        return pd.DataFrame()

    sx, sy = split_xy(p["location"])               # where the pass started
    ex, ey = split_xy(p["pass_end_location"])      # where it ended
    successful = col(p, "pass_outcome").isna().to_numpy()   # no outcome = complete pass

    dist_start = np.hypot(GOAL_X - sx, GOAL_Y - sy)  # distance to the opponent's goal
    dist_end = np.hypot(GOAL_X - ex, GOAL_Y - ey)
    start_in_box, end_in_box = box_flags(sx, sy, ex, ey)

    return pd.DataFrame({
        "match_id": match_id,
        "team": p["team"].to_numpy(),
        "player": col(p, "player").to_numpy(),
        "minute": col(p, "minute", 0).to_numpy(),
        "start_x": sx, "start_y": sy, "end_x": ex, "end_y": ey,
        "length_m": np.hypot(ex - sx, ey - sy) * YARD_TO_M,
        "progression_m": (ex - sx) * YARD_TO_M,
        "successful": successful,
        "pass_type": col(p, "pass_type").fillna("Regular play").to_numpy(),
        "pass_height": col(p, "pass_height").fillna("Unknown").to_numpy(),
        "under_pressure": col(p, "under_pressure", False).eq(True).to_numpy(),
        # The three kinds below count every attempt, complete or not. For an incomplete
        # pass the end point is where the ball actually ended up.
        # progressive = ends at least 25% closer to the opponent's goal
        "progressive": dist_end <= 0.75 * dist_start,
        # final-third entry = starts before x=80 and ends at x=80 or more
        "final_third_entry": (sx < 80) & (ex >= 80),
        # box entry = starts outside the penalty area and ends inside it
        "box_entry": ~start_in_box & end_in_box,
    })


def prepare_carries(events, match_id):
    """Same idea for carries (the ball moving with a player). A carry has no outcome."""
    c = events[events["type"] == "Carry"]
    c = c.dropna(subset=["location", "carry_end_location"])
    if c.empty:
        return pd.DataFrame()

    sx, sy = split_xy(c["location"])
    ex, ey = split_xy(c["carry_end_location"])
    dist_start = np.hypot(GOAL_X - sx, GOAL_Y - sy)
    dist_end = np.hypot(GOAL_X - ex, GOAL_Y - ey)
    start_in_box, end_in_box = box_flags(sx, sy, ex, ey)
    length_yd = np.hypot(ex - sx, ey - sy)

    return pd.DataFrame({
        "match_id": match_id,
        "team": c["team"].to_numpy(),
        "player": col(c, "player").to_numpy(),
        "minute": col(c, "minute", 0).to_numpy(),
        "start_x": sx, "start_y": sy, "end_x": ex, "end_y": ey,
        "length_yd": length_yd,
        "length_m": length_yd * YARD_TO_M,
        "under_pressure": col(c, "under_pressure", False).eq(True).to_numpy(),
        "progressive": dist_end <= 0.75 * dist_start,       # same 25% rule as passes
        "final_third_entry": (sx < 80) & (ex >= 80),
        "box_entry": ~start_in_box & end_in_box,
    })


def zone_filter(df, zone):
    """Pitch thirds by where the action starts (same rule as your notebook)."""
    if zone == "Defensive third":
        return df[df["start_x"] <= 40]
    if zone == "Middle third":
        return df[(df["start_x"] > 40) & (df["start_x"] <= 80)]
    if zone == "Attacking third":
        return df[df["start_x"] > 80]
    return df


def common_filters(df, player, zone, pressure):
    """The filters that work for both passes and carries."""
    if player != "All players":
        df = df[df["player"] == player]
    df = zone_filter(df, zone)
    if pressure == "Yes":
        df = df[df["under_pressure"]]
    elif pressure == "No":
        df = df[~df["under_pressure"]]
    return df


def filter_passes(df, player, zone, pressure, pass_type, height):
    """Apply the filters from the page. Outcome is applied separately (see the page code)."""
    df = common_filters(df, player, zone, pressure)
    if pass_type != "All":
        df = df[df["pass_type"] == pass_type]
    if height != "All":
        df = df[df["pass_height"] == height]
    return df


MIN_CARRY_YD = 5   # carries shorter than this (yards) are never shown: tiny carries are noise


def filter_carries(df, player, zone, pressure):
    """Carries: the common filters plus the fixed minimum length."""
    df = common_filters(df, player, zone, pressure)
    return df[df["length_yd"] >= MIN_CARRY_YD]


def action_filter(df, progressive, final_third, box):
    """Keep what is any of the ticked kinds (progressive / final-third entry / box entry).
    Nothing ticked = keep everything."""
    if not (progressive or final_third or box):
        return df
    keep = pd.Series(False, index=df.index)
    if progressive:
        keep |= df["progressive"]
    if final_third:
        keep |= df["final_third_entry"]
    if box:
        keep |= df["box_entry"]
    return df[keep]


def attempts_text(df, kind=None):
    """'120 (71%)' = 120 attempts, 71% of them complete. With `kind`, only attempts of that kind."""
    flag = df[kind] if kind else pd.Series(True, index=df.index)
    n = int(flag.sum())
    if n == 0:
        return "0"
    complete = int((flag & df["successful"]).sum())
    return f"{n} ({100 * complete / n:.0f}%)"


def pass_map_numbers(drawn):
    """Numbers shown above the map, for exactly the passes that are drawn."""
    done = drawn[drawn["successful"]]
    return {
        "passes": attempts_text(drawn),
        "median_length": drawn["length_m"].median() if len(drawn) else np.nan,
        "verticality": done["progression_m"].mean() if len(done) else np.nan,
        "progressive": attempts_text(drawn, "progressive"),
        "final_third": attempts_text(drawn, "final_third_entry"),
        "box": attempts_text(drawn, "box_entry"),
    }


def carry_numbers(carries):
    return {
        "median_length": carries["length_m"].median() if len(carries) else np.nan,
        "progressive": int(carries["progressive"].sum()),
        "final_third": int(carries["final_third_entry"].sum()),
        "box": int(carries["box_entry"].sum()),
    }


# ----- picking a match: "Round of 16 · Spain 2-1 Italy (H) · 2025-07-10" -----
def round_name(row):
    stage = row.get("competition_stage")
    if isinstance(stage, dict):
        stage = stage.get("name")
    stage = "" if pd.isna(stage) else str(stage)
    if stage in ("", "Regular Season"):
        week = row.get("match_week")
        return f"MW {int(week)}" if pd.notna(week) else ""
    return stage


def score_text(value):
    return "?" if pd.isna(value) else str(int(value))


def team_matches(matches, team):
    """The team's matches, oldest first, with a readable label for the picker:
    'Spain 2–1 Italy · Round of 16 · 2025-07-10' (home team first, home score first)."""
    m = matches[(matches["home_team"] == team) | (matches["away_team"] == team)].copy()
    m = m.sort_values("match_date").reset_index(drop=True)
    labels = []
    for _, r in m.iterrows():
        rnd = round_name(r)                                   # .get below: no crash if a score column is missing
        labels.append(f"{r['home_team']} {score_text(r.get('home_score'))}–{score_text(r.get('away_score'))} "
                      f"{r['away_team']}{' · ' + rnd if rnd else ''} · {r['match_date']}")
    m["label"] = labels
    return m


# ============================================================================
# 4. PASS NETWORK: POSITIONS OR PLAYERS, EDGES, NUMBERS
# ============================================================================
def position_of_each_player(events, team):
    """Which starting-lineup position does every player count for? (Positions view)

    Starters count for the position they started in. A substitute counts for the position
    of the player he replaced (and so on, if that substitute is later replaced himself).
    This keeps exactly the 11 starting-lineup positions, even if the team changes formation.
    """
    start = events[(events["type"] == "Starting XI") & (events["team"] == team)]
    if start.empty:
        return None
    lineup = start.iloc[0]["tactics"]["lineup"]
    slot_of = {entry["player"]["name"]: entry["position"]["name"] for entry in lineup}

    subs = events[(events["type"] == "Substitution") & (events["team"] == team)]
    if "index" in subs.columns:
        subs = subs.sort_values("index")
    for _, s in subs.iterrows():
        leaving, arriving = s["player"], s.get("substitution_replacement")
        if leaving in slot_of and pd.notna(arriving):
            slot_of[arriving] = slot_of[leaving]
    return slot_of


def stats_panel(sections):
    """The numbers next to the pitch: for each section a small heading, then rows with the label on the
    left and the number on the right. `sections` = [(heading, [(label, value, hover text), ...]), ...].
    The sections are spread over the full height: the first starts at the top, the last ends at the bottom."""
    line = "rgba(128,128,128,0.25)"
    out = ['<div style="flex:1;display:flex;flex-direction:column;justify-content:space-between;font-size:0.9rem;">']
    for heading, rows in sections:
        out.append(f'<div><div style="font-weight:600;font-size:1.05rem;margin:0 0 0.2rem;">{html.escape(heading)}</div>')
        for label, value, hover in rows:
            out.append(f'<div title="{html.escape(hover)}" style="display:flex;justify-content:space-between;'
                       f'gap:0.8rem;padding:0.3rem 0;border-bottom:1px solid {line};">'
                       f'<span style="opacity:0.65;">{html.escape(label)}</span>'
                       f'<span style="font-weight:600;white-space:nowrap;">{html.escape(str(value))}</span></div>')
        out.append("</div>")
    out.append("</div>")
    return "".join(out)


def team_changes(events, team, info):
    """Substitutions and red cards (also second yellows) of the team, as (minute, kind, short text, hover text).
    `info` is load_lineup_info(match): player name -> (kit number, nickname)."""
    def kit(name):
        number = info.get(name, (None,))[0]
        try:
            return str(int(number))
        except (TypeError, ValueError):                  # no kit number known
            return "?"

    ev = events[events["team"] == team]
    out = []
    for _, e in ev[ev["type"] == "Substitution"].iterrows():
        minute, off, on = int(e["minute"]), e["player"], e.get("substitution_replacement")
        if pd.isna(on):
            out.append((minute, "sub", f"{kit(off)} off", f"{minute}' substitution: #{kit(off)} {off} off"))
        else:
            out.append((minute, "sub", f"{kit(off)}→{kit(on)}",
                        f"{minute}' substitution: #{kit(off)} {off} → #{kit(on)} {on}"))
    red = (col(ev, "foul_committed_card").isin(RED_CARDS) | col(ev, "bad_behaviour_card").isin(RED_CARDS))
    for _, e in ev[red].iterrows():
        minute = int(e["minute"])
        out.append((minute, "red", kit(e["player"]), f"{minute}' red card: #{kit(e['player'])} {e['player']}"))
    return sorted(set(out), key=lambda c: c[:3])        # set(): the same change listed twice is drawn once


def changes_strip(changes, last_minute):
    """A thin strip right under the minute slider: one sign per substitution / red card at its minute
    (🔄 kit number off → kit number on, 🟥 kit number). Several in the same minute are stacked downwards.
    Hover over a sign to see the names."""
    signs = {"sub": "🔄", "red": "🟥"}
    row_height = 1.15                                           # rem
    stacked, marks = {}, []
    for minute, kind, short, hover in changes:
        level = stacked.get(minute, 0)
        stacked[minute] = level + 1
        position = min(max(minute / max(last_minute, 1), 0), 1)
        marks.append(f'<span title="{html.escape(hover)}" style="position:absolute;top:{level * row_height}rem;'
                     f'left:calc(0.5rem + (100% - 1rem) * {position:.4f});transform:translateX(-50%);'
                     f'white-space:nowrap;font-size:0.8rem;cursor:default;">{signs[kind]}</span>')
    height = max(stacked.values()) * row_height
    return (f'<div style="position:relative;height:{height}rem;margin-top:-1.7rem;margin-bottom:1.2rem;">'
            f'{"".join(marks)}</div>')


def players_on_pitch(events, team, until_minute):
    """Names of the team's players on the pitch at the end of minute `until_minute` (Players view).

    Start from the starting 11, then apply every substitution and red card (also a second
    yellow) that happened up to the last event of that minute.
    """
    ev = events.sort_values("index") if "index" in events.columns else events
    ev = ev.reset_index(drop=True)
    start = ev[(ev["type"] == "Starting XI") & (ev["team"] == team)]
    if start.empty:
        return None
    on = {entry["player"]["name"] for entry in start.iloc[0]["tactics"]["lineup"]}

    in_time = ev["minute"] <= until_minute
    if not in_time.any():
        return on
    upto = ev.loc[: ev.index[in_time].max()]            # events are in match order
    upto = upto[upto["team"] == team]
    sent_off = (col(upto, "foul_committed_card").isin(RED_CARDS)
                | col(upto, "bad_behaviour_card").isin(RED_CARDS))
    for _, e in upto[(upto["type"] == "Substitution") | sent_off].iterrows():
        on.discard(e["player"])
        if e["type"] == "Substitution" and pd.notna(e.get("substitution_replacement")):
            on.add(e["substitution_replacement"])
    return on


def build_network(events, team, start_minute, end_minute, view, slot_of, on_pitch=None):
    """Completed passes for start_minute <= minute <= end_minute.

    view "Positions": circles are the starting-lineup positions (11).
    view "Players":   circles are the players in `on_pitch`; passes to or from anyone else are left out.
    """
    ev = events[events["team"] == team]
    p = ev[
        (ev["type"] == "Pass")
        & col(ev, "pass_outcome").isna()
        & col(ev, "pass_recipient").notna()
        & ev["location"].notna()
        & ev["pass_end_location"].notna()
        & (ev["minute"] >= start_minute)
        & (ev["minute"] <= end_minute)
    ]
    if p.empty:
        return None
    sx, sy = split_xy(p["location"])
    ex, ey = split_xy(p["pass_end_location"])

    if view == "Positions":
        passer = p["player"].map(slot_of).to_numpy()
        receiver = p["pass_recipient"].map(slot_of).to_numpy()
    else:
        passer = p["player"].where(p["player"].isin(on_pitch)).to_numpy()
        receiver = p["pass_recipient"].where(p["pass_recipient"].isin(on_pitch)).to_numpy()
    known = pd.notna(passer) & pd.notna(receiver)
    if not known.any():
        return None

    # Where each circle sits: average of where it made and received passes.
    made = pd.DataFrame({"key": passer[known], "x": sx[known], "y": sy[known]})
    received = pd.DataFrame({"key": receiver[known], "x": ex[known], "y": ey[known]})
    nodes = pd.concat([made, received]).groupby("key")[["x", "y"]].mean()
    nodes["passes_made"] = made.groupby("key").size()
    nodes["passes_made"] = nodes["passes_made"].fillna(0).astype(int)

    # How many passes went from one circle to another (one direction at a time).
    edges = (pd.DataFrame({"source": passer[known], "target": receiver[known]})
             .groupby(["source", "target"]).size().reset_index(name="count"))
    edges = edges[edges["source"] != edges["target"]]

    def is_goalkeeper(key):
        return key == "Goalkeeper" if view == "Positions" else slot_of.get(key) == "Goalkeeper"

    outfield = nodes[[not is_goalkeeper(k) for k in nodes.index]]   # depth and width without the goalkeeper
    return {
        "nodes": nodes,
        "edges": edges,
        "n_passes": int(edges["count"].sum()),
        "depth_m": (outfield["x"].max() - outfield["x"].min()) * YARD_TO_M if len(outfield) > 1 else np.nan,
        "width_m": (outfield["y"].max() - outfield["y"].min()) * YARD_TO_M if len(outfield) > 1 else np.nan,
        "left_out": int((~known).sum()),
    }


# ============================================================================
# 5. DRAWING
# ============================================================================
def draw_map(passes, carries, title):
    pitch = Pitch(pitch_type="statsbomb", pitch_color=BG, line_color=LINE)
    fig, ax = pitch.draw(figsize=(12, 8))
    fig.patch.set_facecolor(BG)
    legend = []

    if len(passes):
        for is_complete, color, alpha in ((True, BLUE, 0.6), (False, ORANGE, 0.8)):
            part = passes[passes["successful"] == is_complete]
            if not part.empty:
                pitch.arrows(part["start_x"], part["start_y"], part["end_x"], part["end_y"],
                             width=1.5, headwidth=6, headlength=6, color=color, alpha=alpha, ax=ax)
                legend.append(Line2D([0], [0], color=color, lw=3,
                                     label="Complete pass" if is_complete else "Incomplete pass"))

    if len(carries):
        # a carry is a dashed line with an arrowhead at its end
        starts = carries[["start_x", "start_y"]].to_numpy()
        ends = carries[["end_x", "end_y"]].to_numpy()
        ax.add_collection(LineCollection(np.stack([starts, ends], axis=1), colors=CARRY,
                                         linewidths=1.5, linestyles="dashed", alpha=0.8, zorder=3))
        length = np.hypot(*(ends - starts).T)
        moving = length > 0
        stub = np.minimum(length[moving], 2.5)             # the arrowhead is drawn on the last 2.5 yards
        direction = (ends[moving] - starts[moving]) / length[moving][:, None]
        head_from = ends[moving] - direction * stub[:, None]
        pitch.arrows(head_from[:, 0], head_from[:, 1], ends[moving][:, 0], ends[moving][:, 1],
                     width=1.5, headwidth=6, headlength=6, color=CARRY, alpha=0.9, ax=ax, zorder=4)
        legend.append(Line2D([0], [0], color=CARRY, lw=2, linestyle="--", label="Carry"))

    ax.set_title(title, color=TEXT, fontsize=16)
    ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(legend),
              frameon=False, labelcolor=TEXT)      # legend sits below the pitch, away from the title
    return fig


def draw_network(net, labels, title, min_passes, substitutes=()):
    """`substitutes`: circles (player names) drawn light blue; all others are deep blue."""
    pitch = Pitch(pitch_type="statsbomb", pitch_color=BG, line_color=LINE)
    fig, ax = pitch.draw(figsize=(12, 8))
    fig.patch.set_facecolor(BG)

    nodes = net["nodes"]
    size = (nodes["passes_made"] * 20).clip(lower=150)     # circle size as in your notebook (never invisible)
    radius = np.sqrt(size) / 2                             # circle radius in points

    for r in net["edges"].itertuples(index=False):
        if r.count < min_passes:
            continue
        width = max(1.5, r.count / 3)                      # line width and see-through-ness,
        alpha = min(0.8, r.count / 20 + 0.2)               # same formulas as your notebook
        a, b = nodes.loc[r.source], nodes.loc[r.target]
        ax.annotate("", xy=(b["x"], b["y"]), xytext=(a["x"], a["y"]), zorder=1,
                    arrowprops=dict(arrowstyle="-|>", color=ARROW_COLOR, alpha=alpha, lw=width,
                                    shrinkA=radius[r.source] + 2, shrinkB=radius[r.target] + 2,
                                    connectionstyle="arc3,rad=0.15",   # the two directions curve apart
                                    mutation_scale=8 + width * 1.8))

    colors = [SUB_COLOR if k in substitutes else NODE_COLOR for k in nodes.index]
    ax.scatter(nodes["x"], nodes["y"], s=size, color=colors, edgecolors=NODE_EDGE,
               linewidth=2, alpha=0.95, zorder=2)
    for key, row in nodes.iterrows():
        ax.annotate(labels[key], (row["x"], row["y"]), xytext=(0, -(radius[key] + 9)),
                    textcoords="offset points", ha="center", va="center",
                    color=TEXT, fontsize=11, fontweight="bold", zorder=3)

    ax.set_title(title, color=TEXT, fontsize=16)
    if len(substitutes):                                   # legend only when substitute circles are drawn
        ax.legend(handles=[
            Line2D([0], [0], marker="o", color="none", markerfacecolor=NODE_COLOR, markeredgecolor=NODE_EDGE,
                   markersize=11, label="Starting player"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor=SUB_COLOR, markeredgecolor=NODE_EDGE,
                   markersize=11, label="Substitute")],
            loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, labelcolor=TEXT)
    return fig


# ============================================================================
# 6. THE PAGE
# ============================================================================
st.set_page_config(page_title="Pass map & pass network", page_icon="⚽", layout="wide")


def choose(label, options, default=None):
    """A dropdown in the sidebar. Returns what the visitor picked."""
    index = options.index(default) if default in options else 0
    return st.sidebar.selectbox(label, options, index=index)


# ---------- sidebar: competition -> season -> team -> match ----------
st.sidebar.header("Select data")
competitions = load_competitions()
competition = choose("Competition", sorted(competitions["competition_name"].unique()),
                     "UEFA Women's Euro")
seasons = (competitions[competitions["competition_name"] == competition]
           .sort_values("season_name", ascending=False))
season_name = choose("Season", seasons["season_name"].tolist())
season = seasons[seasons["season_name"] == season_name].iloc[0]

matches = load_matches(int(season["competition_id"]), int(season["season_id"]))
team = choose("Team", sorted(set(matches["home_team"]) | set(matches["away_team"])))
fixtures = team_matches(matches, team)

picked = st.sidebar.multiselect("Matches", fixtures["label"].tolist(), placeholder="All matches")
chosen = fixtures[fixtures["label"].isin(picked)] if picked else fixtures      # nothing picked = all matches
match_ids = chosen["match_id"].astype(int).tolist()
single_match = len(match_ids) == 1
if single_match:
    scope_text = chosen.iloc[0]["label"]
else:
    scope_text = f"{len(match_ids)} matches · {competition} {season_name}"

filter_slot = st.sidebar.container()      # the pass map filters are drawn here (see the Pass map tab)
st.sidebar.divider()
st.sidebar.caption("Data: StatsBomb open data (github.com/statsbomb/open-data). "
                   "Please follow StatsBomb's rules for crediting them.")

def metric(column, *args, **kwargs):
    """A stat box with a thin border around it."""
    return column.metric(*args, border=True, **kwargs)


# Smaller numbers in the stat boxes, and long labels wrap onto a second line instead of ending in "..."
st.markdown("""<style>
.stApp, .stApp :is(h1, h2, h3, h4, p, label, li, a, button, input, textarea, th, td,
                   [data-testid="stMarkdownContainer"] *, [data-testid="stCaptionContainer"] *,
                   [data-baseweb="select"] *, [data-baseweb="tab"] *) { font-family: Arial, Helvetica, sans-serif; }
[data-testid="stMetricValue"] { font-size: 1.3rem; }
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {
    white-space: normal !important; overflow: visible !important; text-overflow: clip !important; }
</style>""", unsafe_allow_html=True)

st.title("Pass map & pass network")
st.caption(f"{team} · {competition} {season_name}")
tab_map, tab_network = st.tabs(["Pass map", "Pass network"])

# ---------- tab 1: pass map ----------
with tab_map:
    pass_frames, carry_frames = [], []
    progress = st.progress(0.0, text="Loading matches...") if len(match_ids) > 1 else None
    for i, mid in enumerate(match_ids, start=1):
        p_table, c_table = load_match_actions(mid)
        pass_frames.append(p_table)
        carry_frames.append(c_table)
        if progress:
            progress.progress(i / len(match_ids), text=f"Loading matches... {i}/{len(match_ids)}")
    if progress:
        progress.empty()
    all_passes = pd.concat(pass_frames, ignore_index=True)
    all_carries = pd.concat(carry_frames, ignore_index=True)
    team_passes = all_passes[all_passes["team"] == team] if not all_passes.empty else all_passes
    team_carries = all_carries[all_carries["team"] == team] if not all_carries.empty else all_carries

    if team_passes.empty:
        st.warning("No pass data for this selection.")
    else:
        # ----- filters: a collapsible panel in the sidebar; multi-choice ones are toggle buttons -----
        names = set(team_passes["player"].dropna()) | set(team_carries.get("player", pd.Series(dtype=object)).dropna())
        with filter_slot, st.expander("Pass map filters", expanded=True):
            player = st.selectbox("Player", ["All players"] + sorted(names))
            zone = st.selectbox("Zone (where it starts)",
                                ["Whole pitch", "Defensive third", "Middle third", "Attacking third"])
            pressure = st.selectbox("Under pressure", ["All", "Yes", "No"])
            actions = st.pills("Action", ["Passes", "Carries"], selection_mode="multi", default=["Passes"])
            progression = st.pills("Progression", ["Progressive", "Final third", "Box entries"],
                                   selection_mode="multi", default=[])
            with_passes = "Passes" in actions
            outcome = st.pills("Pass outcome", ["Complete", "Incomplete"], selection_mode="multi",
                               default=["Complete", "Incomplete"], disabled=not with_passes)
            pass_type = st.selectbox("Pass type", ["All"] + sorted(team_passes["pass_type"].unique()),
                                     disabled=not with_passes)
            height = st.selectbox("Pass height", ["All"] + sorted(team_passes["pass_height"].unique()),
                                  disabled=not with_passes)
        with_carries = "Carries" in actions
        if with_carries and team_carries.empty:
            st.warning("This selection has no carry data.")
            with_carries = False
        progressive, final_third, box = (k in progression for k in ("Progressive", "Final third", "Box entries"))
        show_complete, show_incomplete = "Complete" in outcome, "Incomplete" in outcome

        # ----- apply the filters -----
        drawn_passes = team_passes.iloc[0:0]
        drawn_carries = team_carries.iloc[0:0] if len(team_carries) else team_carries
        sections = []
        if with_passes:
            kept = action_filter(
                filter_passes(team_passes, player, zone, pressure, pass_type, height),
                progressive, final_third, box)
            drawn_passes = kept[(kept["successful"] & show_complete) | (~kept["successful"] & show_incomplete)]
            n = pass_map_numbers(drawn_passes)
            sections.append(("Passes", [
                ("Attempts", n["passes"], "Passes attempted, with the success rate in brackets."),
                ("Median length", show(n["median_length"], " m"), "Median length of the passes shown."),
                ("Verticality", show(n["verticality"], " m", signed=True),
                 "Average forward distance of complete passes."),
                ("Progressive", n["progressive"],
                 "Attempts that ended at least 25% closer to the opponent's goal (success rate)."),
                ("Final-third entries", n["final_third"],
                 "Attempts that started before the attacking third and ended in it (success rate)."),
                ("Box entries", n["box"],
                 "Attempts that started outside the penalty area and ended inside it (success rate)."),
            ]))
        if with_carries:
            drawn_carries = action_filter(
                filter_carries(team_carries, player, zone, pressure),
                progressive, final_third, box)
            cn = carry_numbers(drawn_carries)
            sections.append(("Carries", [
                ("Attempts", len(drawn_carries), f"Carries of at least {MIN_CARRY_YD} yards."),
                ("Median length", show(cn["median_length"], " m"), "Median length of the carries shown."),
                ("Progressive", cn["progressive"], "Carries that ended at least 25% closer to the opponent's goal."),
                ("Final-third entries", cn["final_third"],
                 "Carries that started before the attacking third and ended in it."),
                ("Box entries", cn["box"], "Carries that started outside the penalty area and ended inside it."),
            ]))

        if not (with_passes or with_carries):
            st.info("Select Passes or Carries under Action.")
        elif len(drawn_passes) == 0 and len(drawn_carries) == 0:
            st.info("Nothing matches these filters.")
        else:
            fig = draw_map(drawn_passes, drawn_carries, f"{team}\n{scope_text}")
            st.pyplot(fig)
            plt.close(fig)
            with st.expander("Stats", expanded=True):           # collapsible, under the pitch
                for column, section in zip(st.columns(len(sections)), sections):
                    column.markdown(stats_panel([section]), unsafe_allow_html=True)

# ---------- tab 2: pass network ----------
with tab_network:
    if not single_match:
        st.info("Select exactly one match in the sidebar (Matches) to see its pass network.")
    else:
        match_id = match_ids[0]
        events = load_events(match_id)
        slot_of = position_of_each_player(events, team)
        if slot_of is None:
            st.warning("This match has no starting-lineup information for the team.")
        else:
            view = st.radio("Circles", ["Positions", "Players"], horizontal=True)
            last_minute = int(events["minute"].max())
            c1, c2 = st.columns(2)
            start_minute, end_minute = c1.slider(
                "Minutes: from and until (both included)", 0, last_minute, (0, last_minute))
            changes = team_changes(events, team, load_lineup_info(match_id))
            if changes:                                # 🔄 substitution, 🟥 red card, shown under the slider
                c1.markdown(changes_strip(changes, last_minute), unsafe_allow_html=True)
            min_passes = c2.slider("Minimum passes per arrow", 1, 15, 3)

            on_pitch = players_on_pitch(events, team, end_minute) if view == "Players" else None
            net = build_network(events, team, start_minute, end_minute, view, slot_of, on_pitch)
            if net is None:
                st.info("No completed passes between these circles in this period.")
            else:
                cols = st.columns(3)
                metric(cols[0], "Completed passes drawn", net["n_passes"])
                metric(cols[1], "Depth", show(net["depth_m"], " m"),
                               help="Distance between the deepest and the highest circle on average, goalkeeper excluded.")
                metric(cols[2], "Width", show(net["width_m"], " m"),
                               help="Distance between the widest circles on average, goalkeeper excluded.")

                if view == "Positions":
                    labels = {k: code_of(k) for k in net["nodes"].index}
                    legend_text = "  ·  ".join(f"{code_of(k)} = {k}" for k in net["nodes"].sort_values("x").index)
                else:
                    info = load_lineup_info(match_id)
                    labels = {k: str(info.get(k, ("?", k))[0]) for k in net["nodes"].index}
                    ordered = sorted(net["nodes"].index, key=lambda k: (str(info.get(k, ("?",))[0]).zfill(3), k))
                    legend_text = "  ·  ".join(f"{labels[k]} {info.get(k, ('?', k))[1]}" for k in ordered)

                subs_drawn = set()
                if view == "Players":                  # light blue = anyone who did not start the match
                    starters = {e["player"]["name"] for e in
                                events[(events["type"] == "Starting XI") & (events["team"] == team)].iloc[0]["tactics"]["lineup"]}
                    subs_drawn = {k for k in net["nodes"].index if k not in starters}
                fig = draw_network(
                    net, labels,
                    f"Pass network, {view.lower()} (minutes {start_minute}–{end_minute})\n{team} · {scope_text}",
                    min_passes, subs_drawn)
                st.pyplot(fig)
                plt.close(fig)

                st.caption(legend_text)
                st.caption("Circle size = passes made · circle position = average place of passes made and received · "
                           f"arrows = completed passes, {min_passes}+ in that direction.")
                if view == "Positions" and net["left_out"]:
                    st.caption(f"{net['left_out']} passes could not be linked to a lineup position and are left out.")
