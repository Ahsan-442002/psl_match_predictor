"""Clicks through the app without a browser. Run: python test_app.py"""
from pathlib import Path

from streamlit.testing.v1 import AppTest

from player_names import FULL_NAMES, full_name

at = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=90).run()


def ok(step):
    assert not at.exception, f"{step}: {at.exception[0].value}"


def warnings():
    return " ".join(w.value for w in at.warning)


ok("first load")
shown = " ".join(h.proto.body for h in at.get("html"))
assert ">Kusal Mendis<" in shown
assert not [n for n, full in FULL_NAMES.items() if n != full and f">{n}<" in shown], "initials shown in a chart or table"
assert not at.warning and not at.info, "the default line-ups should need no warning"

# limits follow the over, and the chosen values move with them
at.slider(key="m_bb").set_value(20).run()
at.slider(key="m_n").set_value(18).run()
for innings in (1, 2):
    for over, faced, spell in [(20, 60, 6), (1, 5, 18)]:
        at.radio(key="m_inn").set_value(innings)
        at.radio(key="x_inn").set_value(innings)
        at.slider(key="x_over").set_value(over)
        at.slider(key="m_over").set_value(over).run()
        ok(f"over {over}, innings {innings}")
        assert at.slider(key="m_bb").max == faced and at.slider(key="m_bb").value <= faced
        assert at.slider(key="m_n").max == spell and at.slider(key="m_n").value <= spell

# a target below the usual score at that point is not possible
at.number_input(key="m_tgt").set_value(80).run()
at.slider(key="m_over").set_value(20).run()
ok("low target")
assert at.number_input(key="m_tgt").value > 150

# nobody can bowl to himself
batter = at.selectbox(key="m_bat").value
assert batter not in at.selectbox(key="m_bowl").options

# empty and short line-ups
xi = at.multiselect(key="b_xi_Karachi Kings").value
at.multiselect(key="b_xi_Karachi Kings").set_value([]).run()
ok("empty XI")
assert "Karachi Kings" in warnings()
at.multiselect(key="b_xi_Karachi Kings").set_value(xi[:9]).run()
ok("nine players")
assert not at.warning and "9 players" in at.info[0].value

# a retired player can be chosen by hand with the toggle off, and turning it back on must not break anything
at.toggle(key="active").set_value(False).run()
ok("all players")
# full names everywhere: no initials left, and no two players share a name
everyone = at.multiselect(key="b_bats_Lahore Qalandars").options
assert "Chris Gayle" in everyone and "Kusal Mendis" in everyone
assert len(set(everyone)) == len(everyone)
left = [n for n in everyone if n.split()[0].isupper() and n not in ("AB de Villiers", "JP Duminy")]
assert not left, f"add these to player_names.py: {left}"
at.multiselect(key="b_bats_Lahore Qalandars").set_value(xi[:1]).run()
ok("same player on both sides")
assert full_name(xi[0]) in warnings()
bats = at.multiselect(key="b_bats_Lahore Qalandars")
bats.set_value(["CH Gayle", "Shaheen Shah Afridi"]).run()
ok("retired player")
assert not at.warning
at.toggle(key="active").set_value(True).run()
ok("active players again")
assert "Chris Gayle" not in at.multiselect(key="b_bats_Lahore Qalandars").options

# team lists hold only that team's squad, and a player with no PSL record still works
lahore = at.multiselect(key="b_bats_Lahore Qalandars")
assert "Gudakesh Motie" in lahore.options and "Babar Azam" not in lahore.options
lahore.set_value(["Gudakesh Motie", "Fakhar Zaman"]).run()
at.multiselect(key="w_bowls_Lahore Qalandars").set_value(["Gudakesh Motie"]).run()
at.checkbox(key="w_reg").set_value(False).run()
at.multiselect(key="x_bowls_Lahore Qalandars").set_value(["Gudakesh Motie"]).run()
ok("player with no PSL record")
assert sum("Gudakesh Motie" in c.value for c in at.caption) == 3

# every team, both innings
for i, team in enumerate(at.selectbox(key="x_bt").options):
    for key in ("x_bt", "b_team", "w_team"):
        at.selectbox(key=key).set_value(team)
    at.radio(key="w_inn").set_value(i % 2 + 1).run()
    ok(team)
print("ok: app")
