# PSL Matchup Predictor (web app)

An interactive web app for the PSL prediction models. It has four tabs:

| Tab | What it predicts |
|---|---|
| Matchup | Chances of a dot, 1, 2/3, 4, 6 or wicket on the next ball, plus expected strike rate, the chance of getting out to that bowler and the real head-to-head record |
| Heatmap | Expected strike rate and the chance of getting out for every batter of one team against every bowler of the other |
| Batter runs | Expected runs, the usual range and the chance of 30 or more for each batter against the opposition bowling XI at a venue |
| Bowlers | The chance of 0, 1, and 2 or more wickets for each bowler (from his own record), and expected runs per over against the opposition batting XI |

## Run it on your PC

Double-click `run_app.bat`. Your browser opens at http://localhost:8501.

Or, from a terminal in the project folder:

```
conda activate python_ml
streamlit run psl_app/app.py
```

The first visit takes about 15 seconds while the app loads the match files. After that it responds instantly.

**Let others on your Wi-Fi use it:** keep the app running and send them the "Network URL" Streamlit prints, for example `http://192.168.1.20:8501`.

## Put it online (free): Streamlit Community Cloud

1. Create a GitHub repository with this layout. These are the only folders the app needs (about 60 MB):
   ```
   json/                 match files
   csv/                  optional CSV data
   models_ballbyball/    the 4 .joblib models
   psl_app/              this folder
   ```
2. Go to https://share.streamlit.io, sign in with GitHub, and choose **Create app**.
3. Pick the repository and set **Main file path** to `psl_app/app.py`. Under **Advanced settings**, choose **Python 3.10**.
4. Click **Deploy**. You get a public link such as `https://your-app.streamlit.app` that anyone can open.

`requirements.txt` pins the exact library versions the models were saved with. Keep scikit-learn at 1.7.2, or the `.joblib` files may not load.

## After a new season

1. Add the new match files to `json/` (or `csv/`).
2. Re-run the training notebook (not included in this repository) to retrain and save the models, then measure `RUN_RANGES` in `psl_core.py` again.
3. Put the new auction list in `squads.py`, and add full names for new players listed by initials to `player_names.py`.
4. Restart the app (or push to GitHub, if it is deployed).

## Files

- `app.py`: the web interface
- `psl_core.py`: data loading, history features and predictions. The notebook imports it for training, so if you change a feature here, re-run the notebook.
- `.streamlit/config.toml` (in the project folder): theme
- `squads.py`: squads from the auction list
- `player_names.py`: full names shown in the app, because the match files use initials
- `test_psl_core.py`, `test_app.py`: checks for the engine and the app
- `requirements.txt`: Python packages
- `run_app.bat`: one-click launcher for Windows
