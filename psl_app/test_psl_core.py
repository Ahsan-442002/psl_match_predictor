"""Self-check for the innings table and the CSV loader. Run: python test_psl_core.py"""
import tempfile
from pathlib import Path

from psl_core import PSLEngine, load_csv_source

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
print(f"ok: {len(first)} opening pairs, {len(crease)} innings")
