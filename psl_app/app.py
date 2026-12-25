"""PSL ball-by-ball predictor: Streamlit web app.

Run:  streamlit run psl_app/app.py   (from the project folder, in the python_ml environment)
"""
import altair as alt
import pandas as pd
import streamlit as st

from psl_core import OUTCOME_LABELS, PSLEngine

st.set_page_config(page_title="PSL Matchup Predictor", page_icon="🏏", layout="wide")

BLUE = "#257de0"
SEQ_BLUES = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
OUTCOME_ORDER = ["0", "1", "2", "4", "6", "W"]


@st.cache_resource(show_spinner="Loading match data and models (about 15 seconds, first time only)...")
def get_engine():
    return PSLEngine()


E = get_engine()


# ---------------------------------------------------------------- helpers
def pick(label, options, preferred, key, **kw):
    idx = options.index(preferred) if preferred in options else 0
    return st.selectbox(label, options, index=idx, key=key, **kw)


def over_input(key, default=11):
    return st.slider("Over", 1, 20, default, key=key, help="The over being bowled (1-6 powerplay, 7-15 middle, 16-20 death)") - 1


def bar_chart(df, x, y, x_title, fmt, tooltip, height=None, label_fmt=None, sort="-x"):
    base = alt.Chart(df).encode(
        y=alt.Y(f"{y}:N", sort=sort, title=None, axis=alt.Axis(labelLimit=220)),
        x=alt.X(f"{x}:Q", title=x_title, axis=alt.Axis(format=fmt, grid=True, tickCount=5),
                scale=alt.Scale(domain=[0, df[x].max() * 1.12])),      # room for the label after the longest bar
        tooltip=tooltip)
    bars = base.mark_bar(color=BLUE, cornerRadiusEnd=4, height={"band": 0.7})
    text = base.mark_text(align="left", dx=4, fontSize=12).encode(text=alt.Text(f"{x}:Q", format=label_fmt or fmt))
    return (bars + text).properties(height=height or max(140, 34 * len(df)))


def heatmap(df, value, title, fmt, legend_fmt):
    lo, hi = df[value].min(), df[value].max()
    cut = lo + 0.4 * (hi - lo)       # white text from the mid-blue steps up
    base = alt.Chart(df).encode(
        x=alt.X("bowler:N", title=None, sort=None,
                axis=alt.Axis(labelAngle=-30, labelLimit=160, labelOverlap=False, orient="top", labelFontSize=12)),
        y=alt.Y("batter:N", title=None, sort=None, axis=alt.Axis(labelLimit=180, labelOverlap=False, labelFontSize=12)))
    cells = base.mark_rect(stroke="white", strokeWidth=2, cornerRadius=3).encode(
        color=alt.Color(f"{value}:Q", title=title, scale=alt.Scale(range=SEQ_BLUES),
                        legend=alt.Legend(format=legend_fmt, orient="right", gradientLength=180)),
        tooltip=[alt.Tooltip("batter:N", title="Batter"), alt.Tooltip("bowler:N", title="Bowler"),
                 alt.Tooltip("exp_sr:Q", title="Expected strike rate", format=".0f"),
                 alt.Tooltip("p_out:Q", title="Out to this bowler", format=".1%"),
                 alt.Tooltip("p_wicket_ball:Q", title="Wicket chance per ball", format=".2%")])
    text = base.mark_text(fontSize=12).encode(
        text=alt.Text(f"{value}:Q", format=fmt),
        color=alt.condition(f"datum.{value} > {cut}", alt.value("white"), alt.value("#191919")))
    return (cells + text).properties(height=alt.Step(36), width=alt.Step(100))


# ---------------------------------------------------------------- header & sidebar
seasons = E.matches["season"]
st.title("PSL Matchup Predictor")
st.caption(f"Machine-learning predictions from {len(E.matches)} PSL matches ({seasons.min()}–{seasons.max()}), "
           f"{len(E.D):,} deliveries. Pick players, teams and a venue: each prediction updates as you change them.")

with st.sidebar:
    st.header("Settings")
    active_only = st.toggle(f"Only players active since {E.LATEST - 1}", value=True,
                            help="Hides retired players from the lists. Turn off to choose any player in the data.")
    since = E.LATEST - 1 if active_only else None
    st.divider()
    with st.expander("About the models"):
        scores = "\n".join(f"- **{name}:** {b['model_name']}. Error {b['test']['model']:.2f}, against {b['test']['baseline']:.2f} for always guessing the average"
                           for name, b in zip(["Ball outcome", "Batter runs", "Bowler wickets", "Bowler economy"], E.bundles.values()))
        st.markdown(
            f"""
{scores}

Lower is better. The closer the two errors, the less the model adds. Measured on seasons the models had not seen:
log loss for ball outcomes, average miss for the others.

Trained in `ML_BallByBall_Prediction.ipynb`. Each prediction uses every
match in the data: career, recent form, phase, venue and head-to-head records. Small samples are shrunk
toward league averages, so a player with little history gets a prediction close to average.

The match situation for a matchup (score, wickets) uses the typical value at that over.
""")
    st.caption("Predictions are estimates from past data, not certainties.")

BATTERS = E.batters(min_balls=30, since=since)
BOWLERS = E.bowlers(min_balls=30, since=since)
TEAMS = E.teams()
VENUES = E.venues()
ALL_PLAYERS = E.all_players()

tab1, tab2, tab3, tab4 = st.tabs(["Batter vs bowler", "Team matchup matrix", "Batter innings runs", "Bowler wickets & economy"])

# Each tab is a fragment: a change inside it re-runs only that tab.
# ---------------------------------------------------------------- 1. batter vs bowler
@st.fragment
def matchup_tab():
    st.subheader("Next-ball prediction: batter vs bowler")
    c1, c2, c3 = st.columns(3)
    with c1:
        batter = pick("Batter", BATTERS, "Babar Azam", "m_bat")
    with c2:
        bowler = pick("Bowler", BOWLERS, "Shaheen Shah Afridi", "m_bowl")
    with c3:
        venue = pick("Venue", VENUES, "National Stadium, Karachi", "m_ven")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        innings = st.radio("Innings", [1, 2], horizontal=True, key="m_inn", format_func=lambda i: "1st (setting)" if i == 1 else "2nd (chasing)")
    with c2:
        over = over_input("m_over", 4)
    with c3:
        bb = st.slider("Balls the batter has faced", 0, 60, 10, key="m_bb", help="How set the batter is")
    with c4:
        balls_n = st.slider("Balls bowled to the batter", 6, 30, 12, key="m_n")
    target = None
    if innings == 2:
        target = st.number_input("Target", 80, 300, E.FIRST_INNINGS_MEDIAN + 1, key="m_tgt")

    r = E.predict_matchup(batter, bowler, venue, over=over, innings=innings, batter_balls=bb, balls_n=balls_n, target=target)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Expected strike rate", f"{r['exp_sr']:.0f}", help="Expected runs per 100 balls in this matchup")
    m2.metric(f"Out to this bowler in {balls_n} balls", f"{r['p_out']:.1%}", help="Run-outs are not counted")
    m3.metric("Wicket chance next ball", f"{r['probs']['W']:.1%}")
    m4.metric("Boundary chance next ball", f"{r['probs']['4'] + r['probs']['6']:.1%}")

    left, right = st.columns([3, 2], gap="large")
    with left:
        pdf = pd.DataFrame({"Outcome": [OUTCOME_LABELS[c] for c in OUTCOME_ORDER],
                            "Probability": [r["probs"][c] for c in OUTCOME_ORDER]})
        st.markdown("**Next-ball outcome probabilities**")
        ch = alt.Chart(pdf).encode(
            x=alt.X("Outcome:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Probability:Q", title=None, axis=alt.Axis(format=".0%", tickCount=5)),
            tooltip=["Outcome", alt.Tooltip("Probability:Q", format=".1%")])
        st.altair_chart((ch.mark_bar(color=BLUE, cornerRadiusEnd=4, width={"band": 0.6})
                         + ch.mark_text(dy=-8, fontSize=12).encode(text=alt.Text("Probability:Q", format=".1%")))
                        .properties(height=300), width="stretch")
    with right:
        st.markdown("**Actual head-to-head record**")
        h = r["h2h"]
        if h:
            st.markdown(f"{h['balls']} balls · {h['runs']} runs · **{h['outs']} dismissals** · strike rate {h['sr']:.0f}  \n"
                        f"{h['dots']} dots · {h['boundaries']} boundaries")
        else:
            st.info("These players have never met in the data. The prediction uses each player's overall record.")
        st.markdown("**Career context** (shrunk toward league average)")
        bc, wc = r["batter_career"], r["bowler_career"]
        st.markdown(f"- {batter}: {bc['balls']:,} balls faced, strike rate {bc['sr']:.0f}, out {bc['out_pct']:.1f}% of balls\n"
                    f"- {bowler}: {wc['balls']:,} balls bowled, economy {wc['econ']:.2f}, wicket {wc['wkt_pct']:.1f}% of balls")

# ---------------------------------------------------------------- 2. team matrix
@st.fragment
def matrix_tab():
    st.subheader("Team matchup matrix: every batter vs every bowler")
    c1, c2, c3 = st.columns(3)
    with c1:
        bat_team = pick("Batting team", TEAMS, "Peshawar Zalmi", "x_bt")
    with c2:
        bowl_team = pick("Bowling team", [t for t in TEAMS if t != bat_team], "Lahore Qalandars", "x_wt")
    with c3:
        venue_x = pick("Venue", VENUES, "Gaddafi Stadium, Lahore", "x_ven")
    c1, c2, c3 = st.columns(3)
    with c1:
        innings_x = st.radio("Innings", [1, 2], horizontal=True, key="x_inn", format_func=lambda i: "1st" if i == 1 else "2nd")
    with c2:
        over_x = over_input("x_over", 11)
    with c3:
        balls_x = st.slider("Balls bowled to the batter", 6, 30, 12, key="x_n")

    d_bat, d_bowl = E.default_matrix_players(bat_team, bowl_team)
    with st.expander("Choose the players (defaults: each team's most recent XI)"):
        sel_bat = st.multiselect("Batters", ALL_PLAYERS, default=d_bat, key=f"x_bats_{bat_team}")
        sel_bowl = st.multiselect("Bowlers", ALL_PLAYERS, default=d_bowl, key=f"x_bowls_{bowl_team}")
    if not sel_bat or not sel_bowl:
        st.warning("Pick at least one batter and one bowler.")
    else:
        M = E.matchup_matrix(sel_bat, sel_bowl, venue_x, over=over_x, innings=innings_x, balls_n=balls_x)
        st.markdown(f"**Expected strike rate**: {bat_team} batters vs {bowl_team} bowlers, over {over_x + 1}")
        st.altair_chart(heatmap(M, "exp_sr", "Strike rate", ".0f", ".0f"), width="content")
        st.markdown(f"**Chance of getting out to the bowler within {balls_x} balls** (run-outs not counted)")
        st.altair_chart(heatmap(M, "p_out", "Out to bowler", ".0%", ".0%"), width="content")
        with st.expander("Table view"):
            st.dataframe(M.rename(columns={"batter": "Batter", "bowler": "Bowler", "exp_sr": "Expected SR",
                                           "p_out": f"Out to bowler ({balls_x} balls)", "p_wicket_ball": "Wicket chance per ball"}),
                         hide_index=True, width="stretch",
                         column_config={"Expected SR": st.column_config.NumberColumn(format="%.0f"),
                                        f"Out to bowler ({balls_x} balls)": st.column_config.NumberColumn(format="percent"),
                                        "Wicket chance per ball": st.column_config.NumberColumn(format="percent")})

# ---------------------------------------------------------------- 3. batter innings
@st.fragment
def batter_tab():
    st.subheader("Predicted innings runs vs the opposition bowling XI")
    c1, c2, c3, c4 = st.columns([1, 1, 1, 0.7])
    with c1:
        team_b = pick("Batting team", TEAMS, "Lahore Qalandars", "b_team")
    with c2:
        opp_b = pick("Opposition", [t for t in TEAMS if t != team_b], "Karachi Kings", "b_opp")
    with c3:
        venue_b = pick("Venue", VENUES, "Gaddafi Stadium, Lahore", "b_ven")
    with c4:
        innings_b = st.radio("Innings", [1, 2], horizontal=True, key="b_inn", format_func=lambda i: "1st" if i == 1 else "2nd")
    with st.expander("Choose the players (defaults: each team's most recent XI)"):
        sel_b = st.multiselect("Batters to predict", ALL_PLAYERS, default=E.latest_xi(team_b), key=f"b_bats_{team_b}")
        xi_b = st.multiselect(f"{opp_b} bowling XI", ALL_PLAYERS, default=E.latest_xi(opp_b), key=f"b_xi_{opp_b}")
    if not sel_b:
        st.warning("Pick at least one batter.")
    else:
        P = E.predict_batters(sel_b, xi_b, venue_b, innings_b).sort_values("Predicted runs", ascending=False)
        st.markdown(f"**Predicted runs**: {team_b} batters vs {opp_b} at {venue_b}")
        st.altair_chart(bar_chart(P, "Predicted runs", "Batter", "Predicted runs", ".0f",
                                  [alt.Tooltip("Batter:N"), alt.Tooltip("Predicted runs:Q", format=".1f"),
                                   alt.Tooltip("Career runs/inns:Q", format=".1f"), alt.Tooltip("Last-10 runs/inns:Q", format=".1f"),
                                   alt.Tooltip("Balls vs this XI:Q"), alt.Tooltip("Outs vs this XI:Q")], label_fmt=".1f"),
                        width="stretch")
        st.dataframe(P, hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.1f") for c in
                                    ["Predicted runs", "Career runs/inns", "Last-10 runs/inns", "Career SR", "SR vs this XI", "Attack economy"]})

# ---------------------------------------------------------------- 4. bowler match
@st.fragment
def bowler_tab():
    st.subheader("Predicted wickets and economy vs the opposition batting XI")
    c1, c2, c3, c4 = st.columns([1, 1, 1, 0.7])
    with c1:
        team_w = pick("Bowling team", TEAMS, "Lahore Qalandars", "w_team")
    with c2:
        opp_w = pick("Opposition", [t for t in TEAMS if t != team_w], "Peshawar Zalmi", "w_opp")
    with c3:
        venue_w = pick("Venue", VENUES, "Gaddafi Stadium, Lahore", "w_ven")
    with c4:
        innings_w = st.radio("Innings", [1, 2], index=1, horizontal=True, key="w_inn", format_func=lambda i: "1st" if i == 1 else "2nd")
    with st.expander("Choose the players (defaults: each team's most recent XI)"):
        sel_w = st.multiselect("Bowlers to predict", ALL_PLAYERS, default=E.latest_xi(team_w), key=f"w_bowls_{team_w}")
        xi_w = st.multiselect(f"{opp_w} batting XI", ALL_PLAYERS, default=E.latest_xi(opp_w), key=f"w_xi_{opp_w}")
        regular = st.checkbox("Only regular bowlers (3+ PSL matches bowled)", value=True, key="w_reg")
    if not sel_w:
        st.warning("Pick at least one bowler.")
    else:
        W = E.predict_bowlers(sel_w, xi_w, venue_w, innings_w)
        if regular:
            W = W[W["Matches"] >= 3]
        if W.empty:
            st.info("None of the chosen players has bowled in 3+ matches. Untick the checkbox to see them.")
        else:
            W = W.sort_values("Predicted wickets", ascending=False)
            st.markdown(f"**{team_w} bowlers vs {opp_w} at {venue_w}**")
            wt, et = E.bundles["wkt"]["test"], E.bundles["eco"]["test"]
            st.caption(f"Rough estimates. Average miss on past matches: {wt['model']:.2f} wickets (always guessing the average: "
                       f"{wt['baseline']:.2f}) and {et['model']:.2f} runs per over (guessing: {et['baseline']:.2f}).")
            tip = [alt.Tooltip("Bowler:N"), alt.Tooltip("Predicted wickets:Q", format=".2f"),
                   alt.Tooltip("Predicted economy:Q", format=".2f"), alt.Tooltip("Career economy:Q", format=".2f"),
                   alt.Tooltip("Balls vs this XI:Q"), alt.Tooltip("Wickets vs this XI:Q")]
            l, r_ = st.columns(2, gap="large")
            with l:
                st.markdown("Predicted wickets")
                st.altair_chart(bar_chart(W, "Predicted wickets", "Bowler", "Wickets", ".1f", tip, label_fmt=".2f"),
                                width="stretch")
            with r_:
                st.markdown("Predicted economy (runs per over, lower is better)")
                st.altair_chart(bar_chart(W, "Predicted economy", "Bowler", "Economy", ".0f", tip, label_fmt=".2f",
                                          sort="x"), width="stretch")
            st.dataframe(W, hide_index=True, width="stretch",
                         column_config={c: st.column_config.NumberColumn(format="%.2f") for c in
                                        ["Predicted wickets", "Predicted economy", "Career wkts/match", "Career economy", "Economy vs this XI"]})


for tab, content in [(tab1, matchup_tab), (tab2, matrix_tab), (tab3, batter_tab), (tab4, bowler_tab)]:
    with tab:
        content()
