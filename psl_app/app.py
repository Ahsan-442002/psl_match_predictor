"""PSL ball-by-ball predictor: Streamlit web app.

Run:  streamlit run psl_app/app.py   (from the project folder, in the python_ml environment)
"""
from html import escape

import pandas as pd
import streamlit as st

from player_names import full_name
from psl_core import OUTCOME_LABELS, PSLEngine, max_spell_balls, run_range, wicket_chances

st.set_page_config(page_title="PSL Matchup Predictor", page_icon="🏏", layout="wide")

OUTCOME_ORDER = ["0", "1", "2", "4", "6", "W"]
BLUES = [(204, 227, 253), (132, 185, 243), (51, 140, 237), (27, 100, 190), (14, 61, 126)]     # heatmap, low to high

st.html("""<style>
:root{--card:#13211b;--line:#24382f;--ink:#f2f7f4;--dim:#a3b8ae;--go:#3ddc84;--out:#ff7a6b}
[data-testid="stMainBlockContainer"]{max-width:1120px;padding-top:3.5rem}
/* player pickers: show every chosen name instead of one scrolling line */
[role=group]:has(>[data-testid="stMultiSelectTagsContainer"]){height:auto;max-height:none}
[data-testid="stMultiSelectTagsContainer"]{flex-wrap:wrap;height:auto;overflow:visible;mask-image:none;padding-block:5px}
[data-testid="stMultiSelectTagsContainer"] [data-tag]{background:#2c4a3d;color:var(--ink)}
.psl{color:var(--ink);line-height:1.5}.psl .dim{color:var(--dim)}
.psl h1,.psl h2,.psl .big{font-family:"Barlow Condensed","Arial Narrow",sans-serif;padding:0;letter-spacing:0}
.psl h1{font-size:32px;line-height:1.1;margin:0;font-weight:700}.psl h2{font-size:28px;line-height:1.15;margin:10px 0 4px;font-weight:600}
.psl h3{font-size:16px;font-weight:600;margin:6px 0;padding:0}.psl p{margin:0}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:14px 0 8px}
.card{background:var(--card);border-radius:10px;padding:14px 18px}
.big{font-size:46px;line-height:1.05;font-weight:700;display:block}.card:first-child .big{color:var(--go)}
.cols{display:flex;gap:14px;height:230px;margin:10px 0 4px}
.cols div{flex:1;display:flex;flex-direction:column;justify-content:flex-end;text-align:center;font-size:15px}
.cols i{background:var(--go);border-radius:4px 4px 0 0;display:block;margin:4px auto;width:62%;min-height:2px}.cols .w i{background:var(--out)}
.rec{display:grid;grid-template-columns:repeat(3,1fr);gap:20px}.rec b{display:block}
.row{display:grid;grid-template-columns:180px 1fr 80px 90px;gap:14px;align-items:center;padding:9px 0;border-bottom:1px solid var(--line)}
.row.wk{grid-template-columns:180px 1fr 110px}.row b{font-weight:500}.head{font-size:14px;color:var(--dim)}
.scale{display:flex;justify-content:space-between}.r{text-align:right;font-variant-numeric:tabular-nums}
.track{position:relative;height:22px}.track s{position:absolute;top:8px;height:6px;border-radius:3px;background:#2f6b4b}
.track u{position:absolute;top:4px;width:14px;height:14px;margin-left:-7px;border-radius:50%;background:var(--go);box-shadow:0 0 0 2px #0b1511}
.stack{display:flex;gap:2px;height:28px;font-size:14px;font-weight:600;text-align:center;line-height:28px}.stack span{border-radius:3px;overflow:hidden}
.s0{background:#2c4a3d;color:#fff}.s1{background:#46a673;color:#06120d}.s2{background:#a5f3c4;color:#06120d}
.key{display:flex;gap:18px;font-size:14px;margin:8px 0;flex-wrap:wrap}.key i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}
.scroll{overflow-x:auto}.hm{border-collapse:separate;border-spacing:3px;min-width:680px;width:100%;table-layout:fixed}
.hm th{font-weight:500;font-size:14px;color:var(--dim);padding:4px;line-height:1.2}.hm tr>th:first-child{width:140px;text-align:right;padding-right:10px}
.hm td{height:42px;text-align:center;border-radius:4px;font-weight:500}.hm td:hover{outline:2px solid var(--ink)}
@media(max-width:640px){.cards{grid-template-columns:1fr;gap:8px}.card{padding:10px 14px}.big{font-size:36px}.rec{grid-template-columns:1fr;gap:10px}
.row{grid-template-columns:1fr 60px 80px;gap:4px 10px}.row.wk{grid-template-columns:1fr 110px}.row .mid{grid-column:1/-1;grid-row:2}
.cols{gap:6px}.cols i{width:80%}.cols div{font-size:13px}
.hm tr>th:first-child{width:104px;position:sticky;left:0;background:#0b1511}}
</style>""")


@st.cache_resource(show_spinner="Loading match data and models (about 15 seconds, first time only)...")
def get_engine():
    engine = PSLEngine()
    return engine, engine.batting_records(), engine.bowling_records(), engine.squads()


E, BAT_REC, BOWL_REC, SQUADS = get_engine()


# ---------------------------------------------------------------- helpers
def html(body):
    st.html(f'<div class="psl">{body}</div>')


def heading(title, note):
    html(f'<h2>{escape(title)}</h2><p class="dim">{escape(note)}</p>')


def cards(*items):
    html('<div class="cards">' + "".join(f'<div class="card"><span class="big">{escape(big)}</span><span class="dim">{escape(text)}</span></div>'
                                         for big, text in items) + "</div>")


def pct(p):
    return f"{p:.0%}" if p == 0 or p >= 0.01 else "under 1%"


def count(n, word):
    return f"{n:,.0f} {word}" + ("" if n == 1 else "s")


def pick(label, options, preferred, key):
    idx = options.index(preferred) if preferred in options else 0
    return st.selectbox(label, options, index=idx, key=key, format_func=full_name)


def bounded(widget, label, lo, hi, start, key, **kw):
    """A slider or number box whose limits can move: the chosen value moves with them instead of failing."""
    st.session_state[key] = min(max(st.session_state.get(key, start), lo), hi)
    return widget(label, lo, hi, key=key, **kw)


def over_input(key, start):
    return st.slider("Over", 1, 20, start, key=key, help="1 to 6 is the powerplay, 7 to 15 the middle, 16 to 20 the death overs") - 1


def innings_input(key, bowling=False, start=1):
    first, second = ("Bowling first", "Bowling second") if bowling else ("Batting first", "Second (chasing)")
    return st.radio("Innings", [1, 2], index=start - 1, horizontal=True, key=key, format_func=lambda i: first if i == 1 else second)


def spell_input(key, over):
    return bounded(st.slider, "If he faces this many balls from this bowler", 1, max_spell_balls(over), 6, key,
                   help="A bowler gets 6 balls an over and can't bowl two overs in a row, so the limit drops near the end of the innings")


def setting_text(innings, bowling=False):
    return ("bowling" if bowling else "batting") + (" first" if innings == 1 else " second")


def players_input(label, team, default, key):
    squad = sorted(set(SQUADS[team]) | set(default), key=full_name)
    others = [] if active_only else sorted(set(E.all_players()) - set(squad), key=full_name)
    return st.multiselect(label, squad + others, default=default, key=key, format_func=full_name)


def new_players_note(*groups):
    new = sorted({full_name(p) for g in groups for p in g if p not in BAT_REC.index and p not in BOWL_REC.index})
    if new:
        st.caption(f"No PSL record yet, so treated as an average player: {', '.join(new)}.")


def sides_ok(chosen, opposition, what, opp_team=None):
    """Stops impossible line-ups. With opp_team, the opposition is a full XI and is also checked for size."""
    if not chosen:
        st.warning(f"Pick at least one {what}.")
        return False
    if not opposition:
        st.warning(f"Pick the {opp_team} players: the prediction needs to know who the opposition is." if opp_team else "Pick at least one bowler.")
        return False
    both = sorted(full_name(p) for p in set(chosen) & set(opposition))
    if both:
        st.warning(f"{', '.join(both)} can't play for both sides. Remove them from one list.")
        return False
    if opp_team and len(opposition) != 11:
        st.info(f"{opp_team} have {count(len(opposition), 'player')} selected, not 11. The prediction uses the ones you picked.")
    return True


def table(df, formats):
    with st.expander("Full table"):
        st.dataframe(df, hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format=f) for c, f in formats.items()})


def explain(text):
    with st.expander("What does this mean?"):
        st.markdown(text)


def heatmap(M, value, fmt):
    grid = M.pivot(index="batter", columns="bowler", values=value).loc[M["batter"].unique(), M["bowler"].unique()]
    lo, hi = M[value].min(), M[value].max()
    tips = {(r.batter, r.bowler): f"{r.batter} vs {r.bowler}: strike rate {r.exp_sr:.0f}, {r.p_out:.0%} chance of getting out" for r in M.itertuples()}

    def cell(batter, bowler, v):
        t = (v - lo) / ((hi - lo) or 1)
        i = min(int(t * 4), 3)
        rgb = ",".join(str(round(a + (b - a) * (t * 4 - i))) for a, b in zip(BLUES[i], BLUES[i + 1]))
        ink = "#fff" if t > 0.62 else "#0b1511"
        return f'<td style="background:rgb({rgb});color:{ink}" title="{escape(tips[batter, bowler])}">{v:{fmt}}</td>'

    head = "".join(f'<th scope="col">{escape(b)}</th>' for b in grid.columns)
    body = "".join(f'<tr><th scope="row">{escape(b)}</th>{"".join(cell(b, w, v) for w, v in row.items())}</tr>' for b, row in grid.iterrows())
    html(f'<div class="scroll"><table class="hm"><tr><th></th>{head}</tr>{body}</table></div>')


# ---------------------------------------------------------------- header
seasons = E.matches["season"]
left, right = st.columns([3, 1.2], vertical_alignment="center")
with left:
    html(f'<h1>PSL Matchup Predictor</h1><p class="dim">{len(E.matches)} matches, {seasons.min()} to {seasons.max()}</p>')
with right:
    active_only = st.toggle("Only active players", value=True, key="active",
                            help=f"Team lists show that team's {E.LATEST} squad, and the Matchup tab shows players from the last two seasons. "
                                 "Turn off to choose anyone in the data.")

since = E.LATEST - 1 if active_only else None
BATTERS = sorted(E.batters(min_balls=30, since=since), key=full_name)
BOWLERS = sorted(E.bowlers(min_balls=30, since=since), key=full_name)
TEAMS = E.teams()
VENUES = E.venues()


# Each tab is a fragment: a change inside it re-runs only that tab.
# ---------------------------------------------------------------- 1. batter vs bowler
@st.fragment
def matchup_tab():
    c1, c2, c3 = st.columns(3)
    with c1:
        batter = pick("Batter", BATTERS, "Babar Azam", "m_bat")
    with c2:
        bowler = pick("Bowler", [b for b in BOWLERS if b != batter], "Shaheen Shah Afridi", "m_bowl")
    with c3:
        venue = pick("Venue", VENUES, "National Stadium, Karachi", "m_ven")
    c1, c2, c3 = st.columns(3)
    with c1:
        over = over_input("m_over", 4)
    with c2:
        faced = bounded(st.slider, "Balls the batter has already faced", 0, min(60, over * 6 + 5), 10, "m_bb",
                        help="How settled the batter is. The limit follows the over.")
    with c3:
        balls_n = spell_input("m_n", over)
    c1, c2, _ = st.columns(3)
    with c1:
        innings = innings_input("m_inn")
    target = None
    if innings == 2:
        score = int(E.TYPICAL.loc[(2, over), "team_runs_before"])
        with c2:
            target = bounded(st.number_input, "Target", max(80, score + 1), 300, E.FIRST_INNINGS_MEDIAN + 1, "m_tgt",
                             help=f"Assumes the usual score at this point, {score}, so the target must be higher than that")

    r = E.predict_matchup(batter, bowler, venue, over=over, innings=innings, batter_balls=faced, balls_n=balls_n, target=target)
    p = r["probs"]
    bat_name, bowl_name = full_name(batter), full_name(bowler)
    chase = f", chasing {target}" if target else ""
    heading(f"{bat_name} vs {bowl_name}", f"Over {over + 1}, {setting_text(innings)}{chase}, at {venue}")
    cards((f"{r['exp_sr']:.0f}", "expected strike rate"),
          (pct(r["p_out"]), f"chance {bowl_name} gets him out in {count(balls_n, 'ball')}"),
          (pct(p["4"] + p["6"]), "chance of a boundary next ball"))

    tallest = max(p.values())
    html('<h3>What could happen on the next ball</h3><div class="cols">' + "".join(
        f'<div class="{"w" if k == "W" else ""}"><span>{pct(p[k])}</span><i style="height:{p[k] / tallest * 165:.0f}px"></i>'
        f'<span class="dim">{OUTCOME_LABELS[k].replace(" runs", "")}</span></div>' for k in OUTCOME_ORDER) + "</div>")

    h, b, w = r["h2h"], BAT_REC.loc[batter], BOWL_REC.loc[bowler]
    met = f"{count(h['runs'], 'run')} from {count(h['balls'], 'ball')}, out {count(h['outs'], 'time')}" if h else "They have never met in the PSL"
    html(f"""<h2>Their real records</h2><div class="rec">
<div><b>Against each other</b><span class="dim">{met}</span></div>
<div><b>{escape(bat_name)} in the PSL</b><span class="dim">{count(b.runs, 'run')} in {b.inns:.0f} innings, strike rate {b.sr:.0f}</span></div>
<div><b>{escape(bowl_name)} in the PSL</b><span class="dim">{count(w.wkts, 'wicket')} in {w.matches:.0f} matches, economy {w.econ:.2f}</span></div></div>""")
    explain("Strike rate is runs per 100 balls. The chance of getting out covers wickets credited to the bowler, not run-outs, and assumes "
            "the same risk on every ball. The score and wickets down are the usual ones for that over.")


# ---------------------------------------------------------------- 2. team heatmap
@st.fragment
def matrix_tab():
    c1, c2, c3 = st.columns(3)
    with c1:
        bat_team = pick("Batting team", TEAMS, "Peshawar Zalmi", "x_bt")
    with c2:
        bowl_team = pick("Bowling team", [t for t in TEAMS if t != bat_team], "Lahore Qalandars", "x_wt")
    with c3:
        venue = pick("Venue", VENUES, "Gaddafi Stadium, Lahore", "x_ven")
    c1, c2, c3 = st.columns(3)
    with c1:
        over = over_input("x_over", 11)
    with c2:
        balls_n = spell_input("x_n", over)
    with c3:
        innings = innings_input("x_inn")
    d_bat, d_bowl = E.default_matrix_players(bat_team, bowl_team)
    with st.expander("Choose the players", expanded=True):
        c1, c2 = st.columns(2)
        with c1:
            batters = players_input(f"{bat_team} batters", bat_team, d_bat, f"x_bats_{bat_team}")
        with c2:
            bowlers = players_input(f"{bowl_team} bowlers", bowl_team, d_bowl, f"x_bowls_{bowl_team}")
        st.caption("Starts with 8 batters from the last XI and everyone who bowled in the last match.")
    if not sides_ok(batters, bowlers, "batter"):
        return
    new_players_note(batters, bowlers)

    faced = min(10, over * 6)
    M = E.matchup_matrix(batters, bowlers, venue, over=over, innings=innings, balls_n=balls_n, batter_balls=faced)
    M[["batter", "bowler"]] = M[["batter", "bowler"]].map(full_name)
    usual = E.TYPICAL.loc[(innings, over)]
    state = "the innings is just starting" if over == 0 else f"{bat_team} are {usual.team_runs_before:.0f} for {usual.wkts_before:.0f} after {count(over, 'over')}"
    chase = f", chasing {E.FIRST_INNINGS_MEDIAN + 1}" if innings == 2 else ""
    heading(f"{bat_team} batters vs {bowl_team} bowlers", f"Assumes {state}{chase}, and each batter has faced {count(faced, 'ball')}.")
    show = st.radio("Show", ["Strike rate", "Chance of getting out"], horizontal=True, key="x_show")
    if show == "Strike rate":
        st.caption("Darker means faster scoring, which is good for the batter.")
        heatmap(M, "exp_sr", ".0f")
    else:
        st.caption(f"Darker means more likely to get out in {count(balls_n, 'ball')}, which is good for the bowler.")
        heatmap(M, "p_out", ".0%")
    table(M.drop(columns="p_wicket_ball").rename(columns={"batter": "Batter", "bowler": "Bowler", "exp_sr": "Expected strike rate",
                                                         "p_out": "Chance of getting out"}),
          {"Expected strike rate": "%.0f", "Chance of getting out": "percent"})
    explain("Each square is one batter against one bowler. Ignore small gaps: a strike rate of 146 against 147 means nothing. "
            "The chance of getting out doesn't include run-outs.")


# ---------------------------------------------------------------- 3. batter innings
@st.fragment
def batter_tab():
    c1, c2, c3 = st.columns(3)
    with c1:
        team = pick("Batting team", TEAMS, "Lahore Qalandars", "b_team")
    with c2:
        opp = pick("Opposition", [t for t in TEAMS if t != team], "Karachi Kings", "b_opp")
    with c3:
        venue = pick("Venue", VENUES, "Gaddafi Stadium, Lahore", "b_ven")
    innings = innings_input("b_inn")
    with st.expander("Choose the players", expanded=True):
        c1, c2 = st.columns(2)
        with c1:
            batters = players_input(f"{team} batters to predict", team, E.latest_xi(team), f"b_bats_{team}")
        with c2:
            xi = players_input(f"{opp} XI", opp, E.latest_xi(opp), f"b_xi_{opp}")
        st.caption("Starts with each team's most recent XI.")
    if not sides_ok(batters, xi, "batter", opp):
        return
    new_players_note(batters, xi)

    P = E.predict_batters(batters, xi, venue, innings)[["Batter", "Predicted runs"]].sort_values("Predicted runs", ascending=False)
    P[["low", "high", "p30"]] = [run_range(v) for v in P["Predicted runs"]]
    # for tail-enders the average can fall outside the usual range, so only the range is shown
    P["runs"] = P["Predicted runs"].round().where(P["Predicted runs"] >= 10)
    P = P.join(BAT_REC, on="Batter", rsuffix="_real")
    P["Batter"] = P["Batter"].map(full_name)
    top = P.iloc[0]
    heading(f"{top.Batter} is expected to score the most" if len(P) > 1 else top.Batter, f"{team} {setting_text(innings)} against {opp} at {venue}")
    cards(("Under 10" if pd.isna(top.runs) else f"About {top.runs:.0f}", "runs on average"),
          (f"{top.low:.0f} to {top.high:.0f}", "runs is the usual range"), (pct(top.p30), "chance of scoring 30 or more"))

    def row(r):
        dot = "" if pd.isna(r.runs) else f'<u style="left:{r.runs * 2:.0f}%"></u>'
        runs = "–" if pd.isna(r.runs) else f"{r.runs:.0f}"
        return (f'<div class="row"><b>{escape(r.Batter)}</b><div class="track mid" title="Usually {r.low:.0f} to {r.high:.0f} runs">'
                f'<s style="left:{r.low * 2}%;width:{(r.high - r.low) * 2}%"></s>{dot}</div>'
                f'<span class="r">{runs}</span><span class="r dim">{pct(r.p30)}</span></div>')
    html('<div class="key"><span><i style="background:var(--go);border-radius:50%"></i>Average expected</span>'
         '<span><i style="background:#2f6b4b;height:6px;width:22px;vertical-align:2px"></i>Usual range (half of all scores land here)</span></div>'
         '<div class="row head"><span>Batter</span><span class="mid scale"><span>0</span><span>25</span><span>50 runs</span></span>'
         '<span class="r">Runs</span><span class="r">30 or more</span></div>' + "".join(row(r) for r in P.itertuples()))
    table(pd.DataFrame({"Batter": P["Batter"], "Runs expected": P["runs"], "Usual range": [f"{a:.0f} to {b:.0f}" for a, b in zip(P["low"], P["high"])],
                        "Chance of 30+": P["p30"], "Real runs per innings": P["per_inns"], "Real strike rate": P["sr"], "PSL innings": P["inns"]}),
          {"Runs expected": "%.0f", "Chance of 30+": "percent", "Real runs per innings": "%.1f", "Real strike rate": "%.0f", "PSL innings": "%.0f"})
    explain("The usual range and the chance of 30 come from how batters with a similar prediction really scored in 2025 and 2026. "
            "Tail-enders show only the range. Blank career numbers mean the player has no PSL record in the data.")


# ---------------------------------------------------------------- 4. bowler match
@st.fragment
def bowler_tab():
    c1, c2, c3 = st.columns(3)
    with c1:
        team = pick("Bowling team", TEAMS, "Lahore Qalandars", "w_team")
    with c2:
        opp = pick("Opposition", [t for t in TEAMS if t != team], "Peshawar Zalmi", "w_opp")
    with c3:
        venue = pick("Venue", VENUES, "Gaddafi Stadium, Lahore", "w_ven")
    innings = innings_input("w_inn", bowling=True, start=2)
    with st.expander("Choose the players", expanded=True):
        c1, c2 = st.columns(2)
        with c1:
            bowlers = players_input(f"{team} bowlers to predict", team, E.latest_xi(team), f"w_bowls_{team}")
        with c2:
            xi = players_input(f"{opp} XI", opp, E.latest_xi(opp), f"w_xi_{opp}")
        regular = st.checkbox("Only regular bowlers (bowled in 3 or more PSL matches)", value=True, key="w_reg")
    if not sides_ok(bowlers, xi, "bowler", opp):
        return
    new_players_note(bowlers, xi)

    W = E.predict_bowlers(bowlers, xi, venue, innings)[["Bowler", "Predicted wickets", "Predicted economy"]].join(BOWL_REC, on="Bowler")
    W["Bowler"] = W["Bowler"].map(full_name)
    if regular:
        W = W[W["matches"] >= 3]
    if W.empty:
        st.info("None of the chosen players has bowled in 3 or more matches. Untick the box to see them.")
        return
    W = W.sort_values("Predicted wickets", ascending=False)
    W[["none", "one", "two"]] = [wicket_chances(v) for v in W["Predicted wickets"]]
    top = W.iloc[0]
    heading(f"{top.Bowler} is the likeliest wicket-taker" if len(W) > 1 else top.Bowler,
            f"{team} {setting_text(innings, bowling=True)} against {opp} at {venue}")
    cards((pct(1 - top.none), "chance of at least 1 wicket"), (pct(top.two), "chance of 2 or more"),
          (f"{top['Predicted economy']:.1f}", "runs per over expected"))

    def row(name, economy, chances):
        words = ("no wicket", "1 wicket", "2 or more")
        bars = "".join(f'<span class="s{i}" style="width:{c * 100:.1f}%">{pct(c) if c >= 0.08 else ""}</span>' for i, c in enumerate(chances))
        tip = ", ".join(f"{pct(c)} {word}" for c, word in zip(chances, words))
        return (f'<div class="row wk"><b>{escape(name)}</b><div class="stack mid" title="{tip}">{bars}</div>'
                f'<span class="r">{economy:.1f}</span></div>')
    html('<div class="key"><span><i class="s0"></i>No wicket</span><span><i class="s1"></i>1 wicket</span><span><i class="s2"></i>2 or more</span></div>'
         '<div class="row wk head"><span>Bowler</span><span class="mid">Chance of each result</span><span class="r">Runs per over</span></div>'
         + "".join(row(n, e, c) for n, e, *c in W[["Bowler", "Predicted economy", "none", "one", "two"]].itertuples(index=False)))
    table(W[["Bowler", "none", "one", "two", "Predicted economy", "wkts", "matches", "econ"]].rename(columns={
              "none": "No wicket", "one": "1 wicket", "two": "2 or more", "Predicted economy": "Runs per over expected",
              "wkts": "Real wickets", "matches": "Real matches bowled", "econ": "Real economy"}),
          {"No wicket": "percent", "1 wicket": "percent", "2 or more": "percent", "Runs per over expected": "%.1f",
           "Real wickets": "%.0f", "Real matches bowled": "%.0f", "Real economy": "%.2f"})
    explain("Wicket chances come from the bowler's own record, and barely change with the venue. They don't change with the opposition or the innings. "
            "These are rough estimates: on past matches the wicket model did no better than guessing the average.")


for tab, content in zip(st.tabs(["Matchup", "Heatmap", "Batter runs", "Bowlers"]), [matchup_tab, matrix_tab, batter_tab, bowler_tab]):
    with tab:
        content()

with st.expander("About the models"):
    scores = "\n".join(f"- **{name}:** {b['model_name']}. Error {b['test']['model']:.2f}, against {b['test']['baseline']:.2f} for always guessing the average"
                       for name, b in zip(["Next ball", "Batter runs", "Bowler wickets", "Runs per over"], E.bundles.values()))
    st.markdown(f"""{scores}

Lower is better. The closer the two errors, the less the model adds. Measured on seasons the models had not seen:
log loss for the next ball, average miss for the others.

The models use career, recent form, venue and head-to-head records. Players with little history are pulled toward the
league average. The real records shown in the app are not adjusted.""")
st.caption("Predictions are estimates from past matches, not certainties. Match data from [Cricsheet](https://cricsheet.org).")
