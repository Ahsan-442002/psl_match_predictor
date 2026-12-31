"""Data loading, history features and predictions for the PSL ball-by-ball web app.

Rebuilds the history tables from the match files and uses the models saved in models_ballbyball/.
The training notebook (not in the repository) builds those models on the features here: after changing a feature, re-run it.
"""
import csv
import json
import math
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from squads import AUCTION, AUCTION_SEASON

# The project folder holding json/, csv/ and models_ballbyball/ (the parent of this app folder by default).
BASE_DIR = Path(os.environ.get("PSL_DATA_DIR", Path(__file__).resolve().parent.parent))
JSON_DIR = BASE_DIR / "json"
CSV_PATH = BASE_DIR / "csv"
MODEL_DIR = BASE_DIR / "models_ballbyball"

TEST_SEASONS = [2025, 2026]   # held-out final test in the notebook; league priors come from the seasons before these
K_BALLS = 30                  # shrinkage strength for per-ball rates (in balls)
K_INNS = 5                    # shrinkage strength for per-innings/per-match rates

MODEL_FILES = {"ball": "ball_outcome_batter_vs_bowler", "bat": "batter_runs_vs_bowling_xi",
               "wkt": "bowler_wickets_vs_batting_xi", "eco": "bowler_economy_vs_batting_xi"}

BOWLER_WICKETS = {"bowled", "caught", "lbw", "stumped", "caught and bowled", "hit wicket"}
NOT_DISMISSAL = {"retired hurt", "retired not out"}
DELIVERY_COLS = ["match_id", "innings", "over", "seq", "batting_team", "bowling_team", "batter", "non_striker", "bowler",
                 "runs_batter", "extras", "wides", "noballs", "byes", "legbyes", "penalty", "wicket_kind", "player_out", "target", "chase_balls"]

VENUE_ALIASES = {"National Bank Cricket Arena": "National Stadium", "Zayed Cricket Stadium": "Sheikh Zayed Stadium"}
VENUE_CITY = {"Gaddafi Stadium": "Lahore", "National Stadium": "Karachi", "Rawalpindi Cricket Stadium": "Rawalpindi",
              "Multan Cricket Stadium": "Multan", "Dubai International Cricket Stadium": "Dubai",
              "Sharjah Cricket Stadium": "Sharjah", "Sheikh Zayed Stadium": "Abu Dhabi"}

CSV_ALIASES = {"striker": "batter", "batsman": "batter", "runs_off_bat": "runs_batter", "batter_runs": "runs_batter",
               "batsman_runs": "runs_batter", "wicket_type": "wicket_kind", "kind": "wicket_kind", "dismissal_kind": "wicket_kind",
               "player_dismissed": "player_out", "start_date": "date", "inning": "innings", "wide": "wides",
               "noball": "noballs", "no_balls": "noballs", "bye": "byes", "legbye": "legbyes", "leg_byes": "legbyes",
               "extra_runs": "extras", "total_extras": "extras", "runs_extras": "extras", "id": "match_id"}

OUTCOME_LABELS = {"0": "Dot", "1": "1 run", "2": "2 or 3 runs", "4": "Four", "6": "Six", "W": "Wicket"}

# How batters really scored in 2025 and 2026, by predicted runs (model trained on earlier seasons). Measure again after retraining.
# predicted below, middle half of real scores (low, high), share who reached 30
RUN_RANGES = [(10, 1, 7, 0.03), (15, 1, 18, 0.13), (20, 4, 25, 0.20), (25, 6, 33, 0.31), (30, 8, 48, 0.44), (math.inf, 8, 45, 0.44)]


def run_range(predicted):
    return next(r[1:] for r in RUN_RANGES if predicted < r[0])


def wicket_chances(average):
    """Chance of 0, 1, and 2 or more wickets (Poisson) from the predicted average."""
    m = max(float(average), 0.0)
    none = math.exp(-m)
    return none, m * none, 1 - none - m * none


def max_spell_balls(over):
    """Most balls one bowler can still bowl from this over (0-19) on, capped at 18: nobody bowls two overs in a row."""
    return min(18, 6 * ((21 - over) // 2))


def norm_venue(v):
    base = str(v).split(",")[0].strip()
    base = VENUE_ALIASES.get(base, base)
    return f"{base}, {VENUE_CITY[base]}" if base in VENUE_CITY else base


def _phase(over):
    return "powerplay" if over <= 5 else ("middle" if over <= 14 else "death")


# ---------------------------------------------------------------- loading
def parse_json_match(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    info = d["info"]
    mid = Path(path).stem
    teams = info["teams"]
    match = {"match_id": mid, "date": pd.Timestamp(info["dates"][0]), "venue": norm_venue(info["venue"]),
             "teams": teams, "toss_winner": info.get("toss", {}).get("winner"),
             "toss_decision": info.get("toss", {}).get("decision"), "winner": info.get("outcome", {}).get("winner"),
             "players": info.get("players", {}), "source": "json"}
    rows, inn_no = [], 0
    for inn in d.get("innings", []):
        if inn.get("super_over"):
            continue
        inn_no += 1
        team = inn["team"]
        opp = next((t for t in teams if t != team), None)
        target = inn.get("target", {}).get("runs")
        ovs = inn.get("target", {}).get("overs", 20)         # fewer than 20 when rain shortens the chase
        chase_balls = int(ovs) * 6 + round(ovs % 1 * 10)     # 9.4 overs = 9 overs and 4 balls
        seq = 0
        for ov in inn.get("overs", []):
            for dl in ov["deliveries"]:
                ex, wk = dl.get("extras", {}), (dl.get("wickets") or [{}])[0]
                rows.append((mid, inn_no, ov["over"], seq, team, opp, dl["batter"], dl["non_striker"], dl["bowler"],
                             dl["runs"]["batter"], dl["runs"]["extras"], ex.get("wides", 0), ex.get("noballs", 0),
                             ex.get("byes", 0), ex.get("legbyes", 0), ex.get("penalty", 0),
                             wk.get("kind"), wk.get("player_out"), target, chase_balls))
                seq += 1
    people = [(pid, name, match["date"]) for name, pid in info.get("registry", {}).get("people", {}).items()]
    return match, rows, people


def parse_info_lines(lines, match_id):
    info = {"match_id": str(match_id), "teams": [], "players": {}}
    for parts in csv.reader(lines):
        if len(parts) < 3 or parts[0] != "info":
            continue
        key, vals = parts[1], parts[2:]
        if key in ("team", "teams"):
            info["teams"].append(vals[0])
        elif key == "player" and len(vals) >= 2:
            info["players"].setdefault(vals[0], []).append(vals[1])
        elif key == "date" and "date" not in info:
            info["date"] = vals[0]
        elif key in ("venue", "toss_winner", "toss_decision", "winner"):
            info[key] = vals[0]
    return info


def parse_legacy_csv(path):
    lines = Path(path).read_text(encoding="utf-8", errors="ignore").splitlines()
    info = parse_info_lines(lines, Path(path).stem)
    rows = []
    for p in csv.reader(lines):
        if p and p[0] == "ball" and len(p) >= 11:
            rows.append({"match_id": info["match_id"], "innings": int(p[1]), "ball": float(p[2]), "batting_team": p[3],
                         "batter": p[4], "non_striker": p[5], "bowler": p[6], "runs_batter": int(p[7]),
                         "extras": int(p[8]), "wicket_kind": p[9] or None, "player_out": p[10] or None})
    return pd.DataFrame(rows), info


def _clean_mid(v):
    s = str(v)
    return s[:-2] if s.endswith(".0") else s


def load_csv_source(path):
    path = Path(path)
    files = [path] if path.is_file() else sorted(p for p in path.rglob("*.csv") if not p.stem.endswith("_info"))
    frames, infos = [], {}
    for f in files:
        with open(f, encoding="utf-8", errors="ignore") as fh:
            first = fh.readline()
        if first.startswith(("version", "info")):
            df, info = parse_legacy_csv(f)
            infos[info["match_id"]] = info
        else:
            df = pd.read_csv(f, low_memory=False, encoding="utf-8-sig")
            df.columns = [CSV_ALIASES.get(c.strip().lower(), c.strip().lower()) for c in df.columns]
            if "match_id" in df and not {"batter", "bowler"} <= set(df.columns):
                # a one-row-per-match summary file (e.g. PSL_matches.csv): match info, not deliveries
                for r in df.to_dict("records"):
                    teams = [r[c] for c in ("team1", "team2") if c in r and pd.notna(r[c])]
                    infos[_clean_mid(r["match_id"])] = {
                        k: v for k, v in {"teams": teams, "date": r.get("date"), "venue": r.get("venue"),
                                          "toss_winner": r.get("toss_winner"), "toss_decision": r.get("toss_decision"),
                                          "winner": r.get("winner")}.items()
                        if v is not None and not (isinstance(v, float) and np.isnan(v))}
                continue
            if "over" in df and "ball" not in df and pd.to_numeric(df["over"], errors="coerce").min() == 1:
                df["over"] = pd.to_numeric(df["over"], errors="coerce") - 1     # overs numbered 1-20 -> 0-19
            if "match_id" not in df:
                df["match_id"] = f.stem
            info_file = f.with_name(f"{f.stem}_info.csv")
            if info_file.exists():
                infos[f.stem] = parse_info_lines(info_file.read_text(encoding="utf-8").splitlines(), f.stem)
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=DELIVERY_COLS), pd.DataFrame()

    raw = pd.concat(frames, ignore_index=True)
    raw["match_id"] = raw["match_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    if "super_over" in raw:
        raw = raw[~raw["super_over"].astype(str).str.strip().str.lower().isin(["yes", "true", "1"])].copy()
    missing = {"innings", "batter", "bowler", "runs_batter"} - set(raw.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns {missing}. Columns found: {list(raw.columns)}")
    for c in ["extras", "wides", "noballs", "byes", "legbyes", "penalty"]:
        raw[c] = pd.to_numeric(raw[c], errors="coerce").fillna(0).astype(int) if c in raw else 0
    parts = raw[["wides", "noballs", "byes", "legbyes", "penalty"]].sum(axis=1)
    raw["extras"] = np.where(raw["extras"].eq(0), parts, raw["extras"])
    raw["runs_batter"] = pd.to_numeric(raw["runs_batter"], errors="coerce").fillna(0).astype(int)
    raw["innings"] = pd.to_numeric(raw["innings"], errors="coerce")
    raw = raw[raw["innings"].notna() & (raw["innings"] <= 2)].copy()     # innings 3+ are super overs
    raw["innings"] = raw["innings"].astype(int)
    over = np.floor(pd.to_numeric(raw["ball"], errors="coerce")) if "ball" in raw else pd.to_numeric(raw["over"], errors="coerce")
    raw = raw[over.notna()].copy()
    raw["over"] = over[over.notna()].astype(int)
    raw["seq"] = raw.groupby(["match_id", "innings"]).cumcount()
    for c in ["non_striker", "wicket_kind", "player_out", "batting_team", "bowling_team"]:
        if c not in raw:
            raw[c] = None
    raw[["wicket_kind", "player_out"]] = raw[["wicket_kind", "player_out"]].replace({"": None}).where(
        raw[["wicket_kind", "player_out"]].notna(), None)
    raw["target"] = np.nan
    raw["chase_balls"] = 120       # shortcut: CSV files do not say when rain shortens a chase, use JSON for those matches

    matches = []
    for mid, g in raw.groupby("match_id", sort=False):
        info = infos.get(mid, {})
        teams = info.get("teams") or list(pd.unique(pd.concat([g["batting_team"], g["bowling_team"]]).dropna()))
        date = info.get("date") or (g["date"].iloc[0] if "date" in g else None)
        venue = info.get("venue") or (g["venue"].iloc[0] if "venue" in g else "Unknown")
        matches.append({"match_id": mid, "date": pd.to_datetime(date, errors="coerce"), "venue": norm_venue(venue),
                        "teams": teams, "toss_winner": info.get("toss_winner"), "toss_decision": info.get("toss_decision"),
                        "winner": info.get("winner"), "players": info.get("players") or {}, "source": "csv"})
        if g["bowling_team"].isna().all() and len(teams) == 2:
            raw.loc[g.index, "bowling_team"] = g["batting_team"].map({teams[0]: teams[1], teams[1]: teams[0]})
    return raw[DELIVERY_COLS], pd.DataFrame(matches)


# ---------------------------------------------------------------- history helpers
def agg_by(df, keys, spec):
    a = df.groupby(keys + ["match_order"], observed=True).agg(**spec).reset_index()
    a["n"] = 1
    return a


def cum_table(agg, keys, rolling=None):
    cols = [c for c in agg.columns if c not in keys + ["match_order"]]
    t = agg.sort_values("match_order").reset_index(drop=True)
    g = t.groupby(keys, sort=False)[cols]
    t[cols] = g.cumsum() if rolling is None else g.transform(lambda s: s.rolling(rolling, min_periods=1).sum())
    return t


def asof(left, table, keys, prefix):
    cols = [c for c in table.columns if c not in keys + ["match_order"]]
    l = left[keys + ["match_order"]].copy()
    l["match_order"] = l["match_order"].astype("int64")
    l["_row"] = np.arange(len(l))
    l = l.sort_values("match_order", kind="stable")
    m = pd.merge_asof(l, table.sort_values("match_order", kind="stable"), on="match_order", by=keys,
                      allow_exact_matches=False).sort_values("_row")
    return pd.DataFrame(m[cols].fillna(0).to_numpy(), columns=[f"{prefix}_{c}" for c in cols], index=left.index)


def shrink(num, den, prior, k, scale=1.0):
    return scale * (num + k * prior) / (den + k)


def _explode_xi(left, player_col):
    ex = left[[c for c in left.columns if c in ("batter", "bowler", "match_order")]].copy()
    ex[player_col] = left["opp_xi"]
    return ex.explode(player_col).dropna(subset=[player_col])


def _weighted(values, weights, default):
    w = weights.groupby(level=0).sum()
    v = (values * weights).groupby(level=0).sum() / w.replace(0, np.nan)
    return v.fillna(default)


# ---------------------------------------------------------------- engine
class PSLEngine:
    """Loads the data once, builds the history tables, and answers prediction queries."""

    def __init__(self, load_models=True):
        self._load()
        self._situation()
        self._ball_tables()
        self._innings_tables()
        if load_models:              # the notebook trains them, so it starts without
            self._models()

    # ----- data
    def _load(self):
        match_list, rows, people = [], [], []
        for f in sorted(JSON_DIR.glob("*.json")) if JSON_DIR.exists() else []:
            m, r, p = parse_json_match(f)
            match_list.append(m)
            rows.extend(r)
            people.extend(p)
        deliveries = pd.DataFrame(rows, columns=DELIVERY_COLS)
        matches = pd.DataFrame(match_list)
        if CSV_PATH.exists():
            csv_del, csv_matches = load_csv_source(CSV_PATH)
            known = set(matches["match_id"]) if len(matches) else set()
            new_ids = set(csv_matches["match_id"]) - known if len(csv_matches) else set()
            deliveries = pd.concat([deliveries, csv_del[csv_del["match_id"].isin(new_ids)]], ignore_index=True)
            matches = pd.concat([matches, csv_matches[csv_matches["match_id"].isin(new_ids)]], ignore_index=True)
        if matches.empty:
            raise FileNotFoundError(f"No match files found in {JSON_DIR} or {CSV_PATH}")
        bad = matches["date"].isna()
        deliveries = deliveries[~deliveries["match_id"].isin(matches.loc[bad, "match_id"])]
        matches = matches[~bad]

        name_map = {}
        if people:
            ppl = pd.DataFrame(people, columns=["pid", "name", "date"]).sort_values("date")
            latest = ppl.groupby("pid")["name"].last()
            name_map = {n: latest[p] for p, n in ppl.drop_duplicates(["pid", "name"])[["pid", "name"]].itertuples(index=False)
                        if latest[p] != n}
        for c in ["batter", "non_striker", "bowler", "player_out"]:
            deliveries[c] = deliveries[c].replace(name_map)
        matches["players"] = matches["players"].apply(
            lambda d: {t: [name_map.get(p, p) for p in ps] for t, ps in (d or {}).items()})

        matches = matches.sort_values(["date", "match_id"]).reset_index(drop=True)
        matches["match_order"] = np.arange(len(matches))
        matches["season"] = matches["date"].dt.year
        D = deliveries.merge(matches[["match_id", "date", "season", "venue", "match_order"]], on="match_id", how="inner")
        self.D = D.sort_values(["match_order", "innings", "seq"]).reset_index(drop=True)
        self.matches = matches

    def _situation(self):
        D = self.D
        D["one"] = 1
        for c in ["runs_batter", "extras", "wides", "noballs", "byes", "legbyes", "penalty"]:
            D[c] = pd.to_numeric(D[c], errors="coerce").fillna(0).astype(int)
        D["innings"] = D["innings"].astype(int)
        D["over"] = D["over"].astype(int)
        D["total_runs"] = D["runs_batter"] + D["extras"]
        D["faced"] = (D["wides"] == 0).astype(int)
        D["legal"] = ((D["wides"] == 0) & (D["noballs"] == 0)).astype(int)
        D["bowler_runs"] = D["runs_batter"] + D["wides"] + D["noballs"]
        D["is_wkt_bowler"] = D["wicket_kind"].isin(BOWLER_WICKETS).astype(int)
        D["dismissal"] = (D["is_wkt_bowler"].astype(bool) & (D["player_out"] == D["batter"])).astype(int)
        D["any_wicket"] = (D["player_out"].notna() & ~D["wicket_kind"].isin(NOT_DISMISSAL)).astype(int)
        D["boundary"] = D["runs_batter"].isin([4, 6]).astype(int)
        D["bat_dot"] = ((D["faced"] == 1) & (D["runs_batter"] == 0)).astype(int)
        D["bowl_dot"] = ((D["legal"] == 1) & (D["bowler_runs"] == 0)).astype(int)
        D["phase"] = np.select([D["over"] <= 5, D["over"] <= 14], ["powerplay", "middle"], "death")
        D["is_pp"] = (D["phase"] == "powerplay").astype(int) * D["legal"]
        D["is_death"] = (D["phase"] == "death").astype(int) * D["legal"]

        # 2nd-innings target (from the file, or first-innings total + 1 when missing)
        first_total = D[D["innings"] == 1].groupby("match_id")["total_runs"].sum() + 1
        D["target"] = pd.to_numeric(D["target"], errors="coerce")
        D["target"] = np.where(D["innings"] == 2, D["target"].fillna(D["match_id"].map(first_total)), np.nan)

        # match situation BEFORE this ball
        g = D.groupby(["match_id", "innings"])
        D["team_runs_before"] = g["total_runs"].cumsum() - D["total_runs"]
        D["wkts_before"] = g["any_wicket"].cumsum() - D["any_wicket"]
        legal_before = g["legal"].cumsum() - D["legal"]
        # shortcut: a 1st innings always counts as 20 overs, the files do not record when one was shortened
        D["balls_left"] = (np.where(D["innings"] == 2, D["chase_balls"], 120) - legal_before).clip(lower=1)
        D["crr"] = D["team_runs_before"] * 6 / legal_before.clip(lower=1)
        D["is_chase"] = (D["innings"] == 2).astype(int)
        D["runs_needed"] = np.where(D["is_chase"] == 1, D["target"] - D["team_runs_before"], 0)
        D["rrr"] = np.where(D["is_chase"] == 1, D["runs_needed"] * 6 / D["balls_left"], 0)
        gb = D.groupby(["match_id", "innings", "batter"])
        D["bat_balls_before"] = gb["faced"].cumsum() - D["faced"]
        D["bat_runs_before"] = gb["runs_batter"].cumsum() - D["runs_batter"]
        gw = D.groupby(["match_id", "innings", "bowler"])
        D["bowl_balls_before"] = gw["legal"].cumsum() - D["legal"]
        D["bowl_runs_before"] = gw["bowler_runs"].cumsum() - D["bowler_runs"]
        D["bowl_wkts_before"] = gw["is_wkt_bowler"].cumsum() - D["is_wkt_bowler"]
        D["outcome"] = np.select(
            [D["dismissal"] == 1, D["runs_batter"] == 0, D["runs_batter"] == 1, D["runs_batter"].isin([2, 3]),
             D["runs_batter"].isin([4, 5])], ["W", "0", "1", "2", "4"], "6")
        self.faced = D[D["faced"] == 1]

    def _ball_tables(self):
        D, faced = self.D, self.faced
        BAT_SPEC = dict(balls=("one", "sum"), runs=("runs_batter", "sum"), outs=("dismissal", "sum"),
                        dots=("bat_dot", "sum"), bnd=("boundary", "sum"))
        BOWL_SPEC = dict(legal=("legal", "sum"), runs=("bowler_runs", "sum"), wkts=("is_wkt_bowler", "sum"),
                         dots=("bowl_dot", "sum"), bnd=("boundary", "sum"), pp=("is_pp", "sum"), death=("is_death", "sum"))
        self.BAT = cum_table(agg_by(faced, ["batter"], BAT_SPEC), ["batter"])
        self.BATPH = cum_table(agg_by(faced, ["batter", "phase"], BAT_SPEC), ["batter", "phase"])
        self.BOWL = cum_table(agg_by(D, ["bowler"], BOWL_SPEC), ["bowler"])
        self.BOWLPH = cum_table(agg_by(D, ["bowler", "phase"], BOWL_SPEC), ["bowler", "phase"])
        self.PAIR = cum_table(agg_by(faced, ["batter", "bowler"], BAT_SPEC), ["batter", "bowler"])

        tr_f, tr_d = faced[~faced["season"].isin(TEST_SEASONS)], D[~D["season"].isin(TEST_SEASONS)]
        self.G = {"sr": tr_f.runs_batter.sum() / len(tr_f), "out": tr_f.dismissal.sum() / len(tr_f),
                  "dot": tr_f.bat_dot.sum() / len(tr_f), "bnd": tr_f.boundary.sum() / len(tr_f),
                  "econ": tr_d.bowler_runs.sum() / tr_d.legal.sum(), "wkt": tr_d.is_wkt_bowler.sum() / tr_d.legal.sum(),
                  "bdot": tr_d.bowl_dot.sum() / tr_d.legal.sum(), "bbnd": tr_d.boundary.sum() / tr_d.legal.sum()}
        # expected batter runs of each outcome class, from the training seasons
        rv = tr_f.groupby("outcome")["runs_batter"].mean().to_dict()
        rv["W"] = 0.0
        self.RUN_VALUE = rv
        self.TYPICAL = faced.groupby(["innings", "over"])[
            ["team_runs_before", "wkts_before", "bowl_balls_before", "bowl_runs_before"]].median()
        self.FIRST_INNINGS_MEDIAN = int(D[D["innings"] == 1].groupby("match_id")["total_runs"].sum().median())

    def _innings_tables(self):
        D, faced, matches = self.D, self.faced, self.matches
        xi = {}
        for m in matches.itertuples():
            for team, ps in (m.players or {}).items():
                xi[(m.match_id, team)] = list(ps)
        seen_bat = pd.concat([D[["match_id", "batting_team", "batter"]].rename(columns={"batter": "p"}),
                              D[["match_id", "batting_team", "non_striker"]].rename(columns={"non_striker": "p"})])
        seen_bowl = D[["match_id", "bowling_team", "bowler"]].rename(columns={"bowling_team": "batting_team", "bowler": "p"})
        for (mid, team), g in pd.concat([seen_bat, seen_bowl]).dropna().groupby(["match_id", "batting_team"]):
            xi.setdefault((mid, team), list(pd.unique(g["p"])))
        self.XI = xi

        META = ["match_id", "match_order", "season", "venue", "innings", "batting_team", "bowling_team"]
        # everyone at the crease has an innings, even without facing a ball; the striker ranks ahead of the non-striker
        strike = D[META + ["batter", "runs_batter", "faced"]].assign(arrive=D["seq"] * 2)
        other = D[META + ["non_striker"]].rename(columns={"non_striker": "batter"}).assign(runs_batter=0, faced=0, arrive=D["seq"] * 2 + 1)
        outs = D[D["any_wicket"] == 1].groupby(["match_id", "innings", "player_out"]).size().clip(upper=1)
        bat_inn = (pd.concat([strike, other]).groupby(META + ["batter"])
                   .agg(runs=("runs_batter", "sum"), balls=("faced", "sum"), arrive=("arrive", "min")).reset_index())
        bat_inn["position"] = bat_inn.groupby(["match_id", "innings"])["arrive"].rank()
        bat_inn["out"] = [int(outs.get((m, i, b), 0)) for m, i, b in zip(bat_inn.match_id, bat_inn.innings, bat_inn.batter)]
        bat_inn["is30"] = (bat_inn["runs"] >= 30).astype(int)
        bat_inn["one"] = 1
        bowl_m = D.groupby(META + ["bowler"]).agg(legal=("legal", "sum"), runs=("bowler_runs", "sum"),
                                                  wkts=("is_wkt_bowler", "sum"), dots=("bowl_dot", "sum"),
                                                  pp=("is_pp", "sum"), death=("is_death", "sum")).reset_index()
        bowl_m["economy"] = bowl_m["runs"] * 6 / bowl_m["legal"].clip(lower=1)
        bowl_m["one"] = 1
        bat_inn["opp_xi"] = [xi.get((m, t), []) for m, t in zip(bat_inn.match_id, bat_inn.bowling_team)]
        bowl_m["opp_xi"] = [xi.get((m, t), []) for m, t in zip(bowl_m.match_id, bowl_m.batting_team)]
        self.bat_inn, self.bowl_m = bat_inn, bowl_m      # one row per innings / per bowler and match: the training tables

        INN_SPEC = dict(inns=("one", "sum"), runs=("runs", "sum"), balls=("balls", "sum"), outs=("out", "sum"),
                        is30=("is30", "sum"), pos=("position", "sum"))
        self.BATINN = cum_table(agg_by(bat_inn, ["batter"], INN_SPEC), ["batter"])
        self.BATINN10 = cum_table(agg_by(bat_inn, ["batter"], dict(inns=("one", "sum"), runs=("runs", "sum"),
                                                                   balls=("balls", "sum"))), ["batter"], rolling=10)
        self.BATVEN = cum_table(agg_by(bat_inn, ["batter", "venue"], dict(inns=("one", "sum"), runs=("runs", "sum"))),
                                ["batter", "venue"])
        self.BOWLM10 = cum_table(agg_by(bowl_m, ["bowler"], dict(legal=("legal", "sum"), runs=("runs", "sum"),
                                                                 wkts=("wkts", "sum"))), ["bowler"], rolling=10)
        self.BOWLVEN = cum_table(agg_by(bowl_m, ["bowler", "venue"], dict(legal=("legal", "sum"), runs=("runs", "sum"),
                                                                          wkts=("wkts", "sum"))), ["bowler", "venue"])
        tr_bi = bat_inn[~bat_inn["season"].isin(TEST_SEASONS)]
        tr_bm = bowl_m[~bowl_m["season"].isin(TEST_SEASONS)]
        self.GI = {"runs_inn": tr_bi.runs.mean(), "balls_inn": tr_bi.balls.mean(), "out_inn": tr_bi.out.mean(),
                   "p30": tr_bi.is30.mean(), "pos": tr_bi.position.mean(), "wkts_m": tr_bm.wkts.mean(),
                   "legal_m": tr_bm.legal.mean()}

        self.MAX_ORDER = int(matches["match_order"].max())
        self.LATEST = int(matches["season"].max())
        self.bat_balls = faced.groupby("batter").size()
        self.bowl_balls = D.groupby("bowler")["legal"].sum()
        last_seen = pd.concat([D.groupby("batter")["season"].max(), D.groupby("bowler")["season"].max(),
                               D.groupby("non_striker")["season"].max()], axis=1).max(axis=1)
        self.last_season = last_seen

    def _models(self):
        self.bundles = {}
        for k, name in MODEL_FILES.items():
            f = MODEL_DIR / f"{name}.joblib"
            if not f.exists():
                raise FileNotFoundError(f"Model file not found: {f}. Download it from the repository or retrain the models.")
            self.bundles[k] = joblib.load(f)
        self.CLASSES = list(self.bundles["ball"]["model"].classes_)

    # ----- feature builders (used for training and for predictions)
    def ball_history_features(self, left):
        G, F = self.G, pd.DataFrame(index=left.index)
        b = asof(left, self.BAT, ["batter"], "b")
        F["bat_balls"] = b.b_balls
        F["bat_sr"] = shrink(b.b_runs, b.b_balls, G["sr"], K_BALLS, 100)
        F["bat_out_pct"] = shrink(b.b_outs, b.b_balls, G["out"], K_BALLS, 100)
        F["bat_dot_pct"] = shrink(b.b_dots, b.b_balls, G["dot"], K_BALLS, 100)
        F["bat_bnd_pct"] = shrink(b.b_bnd, b.b_balls, G["bnd"], K_BALLS, 100)
        bp = asof(left, self.BATPH, ["batter", "phase"], "bp")
        F["batph_balls"] = bp.bp_balls
        F["batph_sr"] = shrink(bp.bp_runs, bp.bp_balls, F.bat_sr / 100, K_BALLS, 100)
        F["batph_out_pct"] = shrink(bp.bp_outs, bp.bp_balls, F.bat_out_pct / 100, K_BALLS, 100)
        w = asof(left, self.BOWL, ["bowler"], "w")
        F["bowl_balls"] = w.w_legal
        F["bowl_econ"] = shrink(w.w_runs, w.w_legal, G["econ"], K_BALLS, 6)
        F["bowl_wkt_pct"] = shrink(w.w_wkts, w.w_legal, G["wkt"], K_BALLS, 100)
        F["bowl_dot_pct"] = shrink(w.w_dots, w.w_legal, G["bdot"], K_BALLS, 100)
        F["bowl_bnd_pct"] = shrink(w.w_bnd, w.w_legal, G["bbnd"], K_BALLS, 100)
        wp = asof(left, self.BOWLPH, ["bowler", "phase"], "wp")
        F["bowlph_balls"] = wp.wp_legal
        F["bowlph_econ"] = shrink(wp.wp_runs, wp.wp_legal, F.bowl_econ / 6, K_BALLS, 6)
        F["bowlph_wkt_pct"] = shrink(wp.wp_wkts, wp.wp_legal, F.bowl_wkt_pct / 100, K_BALLS, 100)
        h = asof(left, self.PAIR, ["batter", "bowler"], "h")
        F["h2h_balls"] = h.h_balls
        F["h2h_outs"] = h.h_outs
        F["h2h_sr"] = shrink(h.h_runs, h.h_balls, F.bat_sr / 100, K_BALLS, 100)
        F["h2h_out_pct"] = shrink(h.h_outs, h.h_balls, (F.bat_out_pct + F.bowl_wkt_pct) / 200, K_BALLS, 100)
        F["h2h_dot_pct"] = shrink(h.h_dots, h.h_balls, F.bat_dot_pct / 100, K_BALLS, 100)
        F["h2h_bnd_pct"] = shrink(h.h_bnd, h.h_balls, F.bat_bnd_pct / 100, K_BALLS, 100)
        return F

    def batter_innings_features(self, left):
        G, GI, F = self.G, self.GI, pd.DataFrame(index=left.index)
        c = asof(left, self.BATINN, ["batter"], "c")
        F["bat_inns"] = c.c_inns
        F["bat_runs_per_inn"] = shrink(c.c_runs, c.c_inns, GI["runs_inn"], K_INNS)
        F["bat_sr"] = shrink(c.c_runs, c.c_balls, G["sr"], K_BALLS, 100)
        F["bat_balls_per_inn"] = shrink(c.c_balls, c.c_inns, GI["balls_inn"], K_INNS)
        F["bat_out_rate"] = shrink(c.c_outs, c.c_inns, GI["out_inn"], K_INNS)
        F["bat_p30"] = shrink(c.c_is30, c.c_inns, GI["p30"], K_INNS)
        F["bat_avg_position"] = shrink(c.c_pos, c.c_inns, GI["pos"], K_INNS)
        f = asof(left, self.BATINN10, ["batter"], "f")
        F["form10_runs_per_inn"] = shrink(f.f_runs, f.f_inns, F.bat_runs_per_inn, 3)
        F["form10_sr"] = shrink(f.f_runs, f.f_balls, F.bat_sr / 100, K_BALLS, 100)
        v = asof(left, self.BATVEN, ["batter", "venue"], "v")
        F["venue_runs_per_inn"] = shrink(v.v_runs, v.v_inns, F.bat_runs_per_inn, K_INNS)
        ex = _explode_xi(left, "bowler")
        h = asof(ex, self.PAIR, ["batter", "bowler"], "h").groupby(level=0).sum().reindex(F.index, fill_value=0)
        F["h2h_balls_vs_xi"] = h.h_balls
        F["h2h_outs_vs_xi"] = h.h_outs
        F["h2h_sr_vs_xi"] = shrink(h.h_runs, h.h_balls, F.bat_sr / 100, K_BALLS, 100)
        F["h2h_out_pct_vs_xi"] = shrink(h.h_outs, h.h_balls, G["out"], K_BALLS, 100)
        a = asof(ex, self.BOWL, ["bowler"], "a")
        usage = a.a_legal / a.a_n.clip(lower=1)
        F["attack_econ"] = _weighted(shrink(a.a_runs, a.a_legal, G["econ"], K_BALLS, 6), usage, G["econ"] * 6).reindex(F.index).fillna(G["econ"] * 6)
        F["attack_wkt_pct"] = _weighted(shrink(a.a_wkts, a.a_legal, G["wkt"], K_BALLS, 100), usage, G["wkt"] * 100).reindex(F.index).fillna(G["wkt"] * 100)
        F["attack_dot_pct"] = _weighted(shrink(a.a_dots, a.a_legal, G["bdot"], K_BALLS, 100), usage, G["bdot"] * 100).reindex(F.index).fillna(G["bdot"] * 100)
        F["attack_experience"] = np.log1p(a.a_legal.groupby(level=0).sum()).reindex(F.index).fillna(0)
        return F

    def bowler_match_features(self, left):
        G, GI, F = self.G, self.GI, pd.DataFrame(index=left.index)
        c = asof(left, self.BOWL, ["bowler"], "c")
        F["bowl_matches"] = c.c_n
        F["bowl_wkts_per_match"] = shrink(c.c_wkts, c.c_n, GI["wkts_m"], K_INNS)
        F["bowl_balls_per_match"] = shrink(c.c_legal, c.c_n, GI["legal_m"], K_INNS)
        F["bowl_econ"] = shrink(c.c_runs, c.c_legal, G["econ"], K_BALLS, 6)
        F["bowl_wkt_pct"] = shrink(c.c_wkts, c.c_legal, G["wkt"], K_BALLS, 100)
        F["bowl_dot_pct"] = shrink(c.c_dots, c.c_legal, G["bdot"], K_BALLS, 100)
        F["bowl_pp_share"] = shrink(c.c_pp, c.c_legal, 0.3, K_BALLS)
        F["bowl_death_share"] = shrink(c.c_death, c.c_legal, 0.25, K_BALLS)
        f = asof(left, self.BOWLM10, ["bowler"], "f")
        F["form10_wkts_per_match"] = shrink(f.f_wkts, f.f_n, F.bowl_wkts_per_match, 3)
        F["form10_econ"] = shrink(f.f_runs, f.f_legal, F.bowl_econ / 6, K_BALLS, 6)
        v = asof(left, self.BOWLVEN, ["bowler", "venue"], "v")
        F["venue_econ"] = shrink(v.v_runs, v.v_legal, F.bowl_econ / 6, K_BALLS, 6)
        F["venue_wkts_per_match"] = shrink(v.v_wkts, v.v_n, F.bowl_wkts_per_match, K_INNS)
        ex = _explode_xi(left, "batter")
        h = asof(ex, self.PAIR, ["batter", "bowler"], "h").groupby(level=0).sum().reindex(F.index, fill_value=0)
        F["h2h_balls_vs_xi"] = h.h_balls
        F["h2h_wkts_vs_xi"] = h.h_outs
        F["h2h_econ_vs_xi"] = shrink(h.h_runs, h.h_balls, F.bowl_econ / 6, K_BALLS, 6)
        F["h2h_wkt_pct_vs_xi"] = shrink(h.h_outs, h.h_balls, F.bowl_wkt_pct / 100, K_BALLS, 100)
        b = asof(ex, self.BAT, ["batter"], "b")
        exposure = b.b_balls / b.b_n.clip(lower=1)
        F["lineup_sr"] = _weighted(shrink(b.b_runs, b.b_balls, G["sr"], K_BALLS, 100), exposure, G["sr"] * 100).reindex(F.index).fillna(G["sr"] * 100)
        F["lineup_out_pct"] = _weighted(shrink(b.b_outs, b.b_balls, G["out"], K_BALLS, 100), exposure, G["out"] * 100).reindex(F.index).fillna(G["out"] * 100)
        F["lineup_bnd_pct"] = _weighted(shrink(b.b_bnd, b.b_balls, G["bnd"], K_BALLS, 100), exposure, G["bnd"] * 100).reindex(F.index).fillna(G["bnd"] * 100)
        F["lineup_experience"] = np.log1p(b.b_balls.groupby(level=0).sum()).reindex(F.index).fillna(0)
        return F

    # ----- lists for the UI
    def teams(self):
        return sorted(set(self.D["batting_team"].dropna()))

    def venues(self):
        return self.matches["venue"].value_counts().index.tolist()

    def batters(self, min_balls=1, since=None):
        s = self.bat_balls[self.bat_balls >= min_balls]
        if since:
            s = s[self.last_season.reindex(s.index).fillna(0) >= since]
        return sorted(s.index)

    def bowlers(self, min_balls=1, since=None):
        s = self.bowl_balls[self.bowl_balls >= min_balls]
        if since:
            s = s[self.last_season.reindex(s.index).fillna(0) >= since]
        return sorted(s.index)

    def all_players(self):
        xi_players = {p for ps in self.XI.values() for p in ps}
        return sorted(set(self.bat_balls.index) | set(self.bowl_balls.index) | xi_players)

    def latest_xi(self, team):
        m = self.matches
        mids = m[m["teams"].apply(lambda ts: team in ts)].sort_values("match_order")["match_id"]
        if mids.empty:
            raise ValueError(f"Team '{team}' not found")
        return self.XI.get((mids.iloc[-1], team), [])

    def batting_records(self):
        """Real career totals, not the adjusted rates the models use."""
        t = self.bat_inn.groupby("batter").agg(inns=("one", "sum"), runs=("runs", "sum"), balls=("balls", "sum"))
        return t.assign(per_inns=t.runs / t.inns, sr=100 * t.runs / t.balls.where(t.balls > 0))

    def bowling_records(self):
        t = self.bowl_m.groupby("bowler").agg(matches=("one", "sum"), wkts=("wkts", "sum"), runs=("runs", "sum"), legal=("legal", "sum"))
        return t.assign(econ=6 * t.runs / t.legal.where(t.legal > 0))

    def squads(self):
        """Each team's current squad: the auction list, plus later signings, with players who moved listed where they last played."""
        now = self.matches[self.matches["season"] == self.LATEST]
        team_of = {p: t for t, ps in AUCTION.items() for p in ps} if self.LATEST == AUCTION_SEASON else {}
        for m in now.itertuples():
            team_of.update({p: t for t in m.teams for p in self.XI.get((m.match_id, t), [])})
        squads = {t: [] for t in self.teams()}
        for p, t in sorted(team_of.items()):
            squads[t].append(p)
        return squads

    # ----- predictions
    def matchup_frame(self, pairs, venue, over=10, innings=1, batter_balls=10, target=None):
        st = self.TYPICAL.loc[(innings, over)]
        X = pd.DataFrame(pairs, columns=["batter", "bowler"])
        legal_before = over * 6
        X = X.assign(phase=_phase(over), venue=norm_venue(venue), season=self.LATEST, match_order=self.MAX_ORDER + 1,
                     innings=innings, over=over, team_runs_before=st.team_runs_before, wkts_before=st.wkts_before,
                     balls_left=120 - legal_before, crr=st.team_runs_before * 6 / max(legal_before, 1),
                     is_chase=int(innings == 2), bat_balls_before=batter_balls, bat_runs_before=round(batter_balls * 1.2),
                     bowl_balls_before=st.bowl_balls_before, bowl_runs_before=st.bowl_runs_before, bowl_wkts_before=0)
        tgt = target or self.FIRST_INNINGS_MEDIAN + 1
        X["runs_needed"] = np.where(innings == 2, tgt - X["team_runs_before"], 0)
        X["rrr"] = np.where(innings == 2, X["runs_needed"] * 6 / X["balls_left"], 0)
        return pd.concat([X, self.ball_history_features(X)], axis=1)

    def head_to_head(self, batter, bowler):
        rec = self.PAIR[(self.PAIR.batter == batter) & (self.PAIR.bowler == bowler)].tail(1)
        if not len(rec):
            return None
        r = rec.iloc[0]
        return {"balls": int(r.balls), "runs": int(r.runs), "outs": int(r.outs), "dots": int(r.dots),
                "boundaries": int(r.bnd), "sr": 100 * r.runs / max(r.balls, 1)}

    def predict_matchup(self, batter, bowler, venue, over=10, innings=1, batter_balls=10, balls_n=12, target=None):
        b = self.bundles["ball"]
        X = self.matchup_frame([(batter, bowler)], venue, over, innings, batter_balls, target)
        p = b["model"].predict_proba(X[b["features"]])[0]
        probs = dict(zip(self.CLASSES, p))
        xr = sum(probs[c] * self.RUN_VALUE[c] for c in self.CLASSES)
        return {"probs": probs, "exp_sr": xr * 100, "p_out": 1 - (1 - probs["W"]) ** balls_n,
                "h2h": self.head_to_head(batter, bowler),
                "batter_career": {"balls": int(X.bat_balls[0]), "sr": float(X.bat_sr[0]), "out_pct": float(X.bat_out_pct[0])},
                "bowler_career": {"balls": int(X.bowl_balls[0]), "econ": float(X.bowl_econ[0]),
                                  "wkt_pct": float(X.bowl_wkt_pct[0])}}

    def default_matrix_players(self, batting_team, bowling_team):
        batters = [p for p in self.latest_xi(batting_team) if p in self.bat_balls.index][:8]
        last = self.D[self.D["bowling_team"] == bowling_team]
        bowlers = last.loc[last["match_order"] == last["match_order"].max(), "bowler"].unique().tolist()
        return batters, bowlers

    def matchup_matrix(self, batters, bowlers, venue, over=10, innings=1, balls_n=12, batter_balls=10):
        b = self.bundles["ball"]
        pairs = [(x, y) for x in batters for y in bowlers]
        P = b["model"].predict_proba(self.matchup_frame(pairs, venue, over, innings, batter_balls)[b["features"]])
        pw = P[:, self.CLASSES.index("W")]
        sr = P @ np.array([self.RUN_VALUE[c] for c in self.CLASSES]) * 100
        return pd.DataFrame({"batter": [p[0] for p in pairs], "bowler": [p[1] for p in pairs],
                             "exp_sr": sr, "p_out": 1 - (1 - pw) ** balls_n, "p_wicket_ball": pw})

    def predict_batters(self, batters, opposition_xi, venue, innings=1):
        b = self.bundles["bat"]
        left = pd.DataFrame([{"batter": p, "match_order": self.MAX_ORDER + 1, "venue": norm_venue(venue),
                              "innings": innings, "season": self.LATEST, "opp_xi": list(opposition_xi)} for p in batters])
        X = pd.concat([left, self.batter_innings_features(left)], axis=1)
        return pd.DataFrame({"Batter": X["batter"], "Predicted runs": b["model"].predict(X[b["features"]]),
                             "Career runs/inns": X["bat_runs_per_inn"], "Career SR": X["bat_sr"],
                             "Last-10 runs/inns": X["form10_runs_per_inn"], "Innings": X["bat_inns"].astype(int),
                             "Balls vs this XI": X["h2h_balls_vs_xi"].astype(int),
                             "Outs vs this XI": X["h2h_outs_vs_xi"].astype(int), "SR vs this XI": X["h2h_sr_vs_xi"],
                             "Attack economy": X["attack_econ"]})

    def predict_bowlers(self, bowlers, opposition_xi, venue, innings=1):
        w, e = self.bundles["wkt"], self.bundles["eco"]
        left = pd.DataFrame([{"bowler": p, "match_order": self.MAX_ORDER + 1, "venue": norm_venue(venue),
                              "innings": innings, "season": self.LATEST, "opp_xi": list(opposition_xi)} for p in bowlers])
        X = pd.concat([left, self.bowler_match_features(left)], axis=1)
        return pd.DataFrame({"Bowler": X["bowler"], "Predicted wickets": w["model"].predict(X[w["features"]]),
                             "Predicted economy": e["model"].predict(X[e["features"]]),
                             "Career wkts/match": X["bowl_wkts_per_match"], "Career economy": X["bowl_econ"],
                             "Matches": X["bowl_matches"].astype(int), "Balls vs this XI": X["h2h_balls_vs_xi"].astype(int),
                             "Wickets vs this XI": X["h2h_wkts_vs_xi"].astype(int),
                             "Economy vs this XI": X["h2h_econ_vs_xi"]})
