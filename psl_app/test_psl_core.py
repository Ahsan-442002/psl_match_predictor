"""Self-check for the innings table and the CSV loader. Run: python test_psl_core.py"""
import tempfile
from pathlib import Path

from psl_core import PSLEngine, load_csv_source, max_spell_balls, run_range, wicket_chances
from squads import AUCTION

assert [max_spell_balls(o) for o in (0, 15, 16, 17, 18, 19)] == [18, 18, 12, 12, 6, 6]
assert run_range(9.9) == (1, 7, 0.03) and run_range(10) == (1, 18, 0.13) and run_range(33.6) == (8, 45, 0.44)
assert abs(sum(wicket_chances(1.18)) - 1) < 1e-9 and round(wicket_chances(1.18)[0], 2) == 0.31
assert wicket_chances(-0.1) == (1, 0, 0), "a negative average must mean no wickets"

# a CSV that numbers overs 1-20 must load as 0-19, like the JSON files
with tempfile.TemporaryDirectory() as d:
    Path(d, "m.csv").write_text("match_id,date,venue,innings,batting_team,bowling_team,over,batter,non_striker,bowler,runs_batter\n"
                                "1,2026-01-01,X,1,A,B,1,p,q,r,0\n1,2026-01-01,X,1,A,B,20,p,q,r,4\n", encoding="utf-8")
    assert load_csv_source(d)[0]["over"].tolist() == [0, 19], "CSV overs are not shifted to 0-19"

e = PSLEngine()
D = e.D

# rain-shortened chases: 186 in 13 overs, and 68 in 9.4 overs (58 balls)
for match_id, balls_left, rrr in [("1527562", 78, 14.31), ("1075995", 58, 7.03)]:
    b = D[(D["match_id"] == match_id) & (D["innings"] == 2)].iloc[0]
    assert (b["balls_left"], round(b["rrr"], 2)) == (balls_left, rrr), f"{match_id}: {b['balls_left']} balls, rate {b['rrr']}"

# undo the running totals to get each batter's own innings back
t = e.BATINN.sort_values(["batter", "match_order"])
per_match = t.groupby("batter")[["inns", "pos"]].diff().fillna(t[["inns", "pos"]])
position = per_match["pos"].set_axis([t["match_order"], t["batter"]])

first = D[D["seq"] == 0]
for r in first.itertuples():
    assert position[(r.match_order, r.batter)] == 1, f"{r.batter} faced the first ball but is not at position 1"
    assert position[(r.match_order, r.non_striker)] == 2, f"{r.non_striker} opened but is not at position 2"

crease = set(zip(D["match_order"], D["batter"])) | set(zip(D["match_order"], D["non_striker"]))
assert per_match["inns"].sum() == len(crease), "someone at the crease has no innings"
bat, bowl = e.batting_records(), e.bowling_records()
assert bat["runs"].sum() == D["runs_batter"].sum() and bowl["wkts"].sum() == D["is_wkt_bowler"].sum()
everyone, squads = set(e.all_players()), e.squads()
listed = [p for ps in AUCTION.values() for p in ps]
assert len(listed) == len(set(listed)) == 136 and set(AUCTION) == set(e.teams())
# a misspelled name would show up here as a player with no PSL match
assert set(listed) - everyone == {"Ottniel Baartman", "Shayan Jahangir", "Shamar Joseph", "Mir Hamza Sajjad", "Dipendra Singh Airee",
                                  "Khuzaima Bin Tanveer", "Aqib Ilyas", "Gudakesh Motie", "Lachlan Shaw", "Delano Potgieter",
                                  "Abdul Subhan", "Spencer Johnson", "Wasim Akram Jr.", "Khan Zaib"}
assert "Salman Mirza" in squads["Islamabad United"] and "GJ Maxwell" in squads["Hyderabad Kingsmen"], "moves and late signings"
assert sum(map(len, squads.values())) == len({p for ps in squads.values() for p in ps}), "someone is in two squads"
for team in e.teams():
    assert set(e.latest_xi(team)) <= set(squads[team]) and len(e.default_matrix_players(team, team)[1]) >= 5, team
print(f"ok: {len(first)} opening pairs, {len(crease)} innings")
