# PSL Matchup Predictor

A web app that uses machine learning to predict Pakistan Super League (PSL) cricket matchups: what happens on the next ball, how many runs a batter will score, and how many wickets a bowler will take.

It is built on ball-by-ball data from 357 PSL matches (February 2016 to May 2026, 83,749 deliveries), provided by [Cricsheet](https://cricsheet.org).

## What the app does

| Tab | What you get |
|---|---|
| **Matchup** | The chance of a dot, 1, 2 or 3, four, six or wicket on the next ball, the expected strike rate, the chance of getting out to that bowler, and the real head-to-head record |
| **Heatmap** | Expected strike rate, or the chance of getting out, for every batter in one team against every bowler in the other |
| **Batter runs** | Expected runs, the usual range and the chance of 30 or more for each batter, against the opposition's bowling at a chosen venue |
| **Bowlers** | The chance of 0, 1, and 2 or more wickets for each bowler, and expected runs per over against the opposition's batting |

You choose the players, teams, venue and innings. For the two ball-by-ball tabs you can also choose the over. Each team offers its 2026 squad (the auction list, updated with who actually played) and starts with the XI from its most recent match. Turn off "Only active players" to choose anyone in the data.

## Run it on your computer

You need [Git](https://git-scm.com/) and Python 3.10.

```
git clone https://github.com/Ahsan-442002/psl_match_predictor.git
cd psl_match_predictor
python -m venv .venv
```

Activate the environment:

- Windows (PowerShell): `.venv\Scripts\Activate.ps1`
- macOS or Linux: `source .venv/bin/activate`

Then install the packages and start the app:

```
pip install -r psl_app/requirements.txt
streamlit run psl_app/app.py
```

The app opens at http://localhost:8501. The first load takes about 15 seconds while it reads the match files.

Keep the package versions in `requirements.txt`. The models were saved with scikit-learn 1.7.2 and may not load in another version.

## The models

There are four models, one for each question:

| Model | Predicts | Type | Inputs |
|---|---|---|---|
| Ball outcome | Dot, 1, 2 or 3, four, six or wicket | Histogram gradient boosting | 39 |
| Batter runs | Runs in an innings | Extra Trees | 21 |
| Bowler wickets | Wickets in a match | ElasticNet | 23 |
| Bowler economy | Runs conceded per over | K-nearest neighbours | 23 |

The inputs describe:

- **Career and form:** overall record, and the last 10 innings or matches
- **Conditions:** venue and phase of the innings (powerplay, middle or death overs)
- **Opposition:** head-to-head record and the strength of the other XI
- **Match situation** (ball outcome only): score, wickets, balls left and required run rate

For each past match, a player's record is calculated only from earlier matches. Players with little history are pulled toward the league average, so a few lucky balls don't produce an extreme prediction.

### How accurate are they?

The models were trained on the 2016 to 2024 seasons, then tested on 2025 and 2026, which they had not seen. The baseline always guesses the average. Lower is better. After testing, the saved models were retrained on all seasons, so the app uses the latest matches too.

| Model | Measure | Model | Baseline |
|---|---|---|---|
| Ball outcome | Log loss | **1.460** | 1.516 |
| Batter runs | Average miss, in runs | **14.8** | 16.4 |
| Bowler wickets | Average miss, in wickets | 0.783 | **0.776** |
| Bowler economy | Average miss, in runs per over | **2.35** | 2.42 |

Cricket is hard to predict, so these are modest gains:

- **Batter runs** shows the clearest improvement, but still misses by about 15 runs on average.
- **Bowler wickets** does no better than guessing the average on this measure. Treat it as a rough guide. The predictions come from the bowler's own record: they don't change with the opposition or the innings, and barely with the venue.
- **Bowler economy** is only slightly better than guessing.

### Limits

- The chance of getting out counts only wickets credited to the bowler, not run-outs. It also assumes the same chance on every ball.
- Chases shortened by rain use their real length, but a first innings always counts as 20 overs.
- The app doesn't know about injuries, team news, pitch reports or weather.

Predictions are estimates from past matches, not certainties.

## What's in this repository

```
.streamlit/           app theme and settings
json/                 357 match files, one per match
models_ballbyball/    the 4 trained models
psl_app/
  app.py              the web interface
  psl_core.py         data loading, model inputs and predictions
  squads.py           2026 squads from the auction list
  player_names.py     Full names shown in the app
  test_psl_core.py    checks for the data loading and innings records
  test_app.py         clicks through the app and checks its limits and warnings
  requirements.txt    Python packages
  run_app.bat         Windows shortcut (needs a Miniconda environment named python_ml)
```

The code that trains the models is not included. The trained models are, so the app runs without it.

To run the checks:

```
python psl_app/test_psl_core.py
python psl_app/test_app.py
```

## Use the predictions in Python

Run this from the project folder:

```python
import sys
sys.path.insert(0, "psl_app")
from psl_core import PSLEngine

engine = PSLEngine()
result = engine.predict_matchup("Babar Azam", "Shaheen Shah Afridi", "National Stadium, Karachi", over=3)
print(result["probs"])     # chance of each outcome; "W" is a wicket
print(result["exp_sr"])    # expected strike rate
```

Overs count from 0 here, so `over=3` is the 4th over.
