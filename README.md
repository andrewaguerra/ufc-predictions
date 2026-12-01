# UFC Fight Predictions

Predicts UFC fight winners from fighters' past performance. Fight data is scraped from
[UFCStats](http://ufcstats.com) in R, cleaned in R, and modeled in Python.

## Pipeline

1. **`DataScraping.R`**: scrapes every completed event, its fights, and round-by-round
   stats with `rvest`/`httr2`, with retries and a progress bar. Re-runs append only new
   cards to `Data/fight_data_raw.csv`.
2. **`DataCleaning.R`**: reshapes head-to-head rows into one row per fighter per fight
   (strikes landed/attempted/avoided, takedowns, knockdowns, submissions, control) and
   writes `Data/fight_data.csv`.
3. **`ufc_winner_model.py`**: builds pre-fight features and trains the models.

## Modeling

- **No look-ahead:** every feature is an exponentially weighted mean (half-life of 5
  fights) of a fighter's *previous* fights, plus win streak, days since last fight, and
  experience. Post-fight columns that would leak the result are dropped.
- **One row per bout:** each fight becomes the difference between the two fighters'
  features, with fighters ordered alphabetically so the target is balanced (50.2%).
- **Temporal split:** train on the earliest 80% of fights and test on the latest 20%,
  with an assertion that fails if the training data contains future dates.

## Results

Test set: 154 fights from May 2023 onward (trained on 615 earlier fights).

| Model | Accuracy | ROC AUC | Log loss | Brier |
|---|---|---|---|---|
| Logistic regression | **0.604** | **0.589** | **0.702** | **0.251** |
| XGBoost | 0.591 | 0.565 | 0.766 | 0.273 |

Both beat a coin flip, and the simpler model generalizes better on this small dataset.
Betting markets are a tougher benchmark; comparing against closing odds is a natural next step.

## Run it

```bash
# R: install.packages(c("tidyverse", "rvest", "httr2", "xml2", "progress", "here"))
Rscript DataScraping.R   # slow: fetches every event
Rscript DataCleaning.R

python -m venv .venv && source .venv/bin/activate
pip install pandas numpy scikit-learn xgboost joblib
python ufc_winner_model.py   # saves models/ufc_winner_model.pkl
```
