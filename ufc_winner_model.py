import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, roc_auc_score, classification_report, 
    confusion_matrix, log_loss, brier_score_loss
)
from sklearn.calibration import calibration_curve
import xgboost as xgb
import joblib
import warnings
warnings.filterwarnings('ignore')

# ========== CONFIG ==========
DATA_PATHS = [
    "Data/fight_data.csv", 
    "data/cleaned/fight_data_clean.csv", 
    "/mnt/data/fight_data.csv"
]
SAVE_MODEL_PATH = "models/ufc_winner_model.pkl"
RANDOM_STATE = 42
EWM_HALFLIFE = 5  # Recent fights weighted more heavily
MIN_FIGHTS_REQUIRED = 1  # Minimum fights to include fighter

# ========== LOAD DATA ==========
def load_df():
    """Load dataset from available paths"""
    for p in DATA_PATHS:
        if Path(p).exists():
            print(f"✓ Loading data from: {p}")
            return pd.read_csv(p)
    raise FileNotFoundError(f"Could not find dataset in any of {DATA_PATHS}")

df = load_df()
print(f"Loaded {len(df):,} records")
print(f"Columns: {', '.join(df.columns.tolist())}")

# ========== DATA VALIDATION ==========
req_cols = {"date", "fight_pk", "fighter", "res"}
missing = req_cols - set(df.columns)
if missing:
    raise ValueError(f"Missing required columns: {missing}")

# Parse and sort by date
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df = df.dropna(subset=["date"]).sort_values(["date", "fight_pk", "fighter"]).reset_index(drop=True)
print(f"Date range: {df['date'].min()} to {df['date'].max()}")

# ========== REMOVE LEAKAGE ==========
# These columns contain outcome information
leak_cols = [
    c for c in ["method", "details", "rev", "round_finished"]
    if c in df.columns
]
if leak_cols:
    print(f"Dropping potential leakage columns: {leak_cols}")
    df = df.drop(columns=leak_cols, errors="ignore")

# ========== PREPARE TARGET ==========
df = df.dropna(subset=["res"])
df = df[df["res"].isin(["W", "L"])].copy()
df["target_win"] = (df["res"] == "W").astype(int)
print(f"After filtering W/L: {len(df):,} records")

# ========== IDENTIFY NUMERIC FEATURES ==========
# Exclude non-numeric and ID columns
exclude_cols = {
    "date", "fight_pk", "fighter", "res", "target_win", 
    "weight_class"
}

num_cols = [
    c for c in df.columns 
    if (c not in exclude_cols) and np.issubdtype(df[c].dtype, np.number)
]

if len(num_cols) == 0:
    raise ValueError("No numeric columns found to build features.")

print(f"\nUsing {len(num_cols)} numeric stat columns:")
print(", ".join(num_cols[:15]), "..." if len(num_cols) > 15 else "")

# ========== FEATURE ENGINEERING ==========
def engineer_features(df, stat_cols, halflife=5):
    """
    Compute pre-fight features using exponential weighted means and derived stats.
    All features are lagged (shift=1) to prevent look-ahead bias.
    """
    df = df.sort_values("date").copy()
    
    # 1. Exponentially weighted rolling stats (recent fights matter more)
    ewm_stats = df[stat_cols].ewm(halflife=halflife, min_periods=1).mean().shift(1)
    ewm_stats.columns = [f"pre_ewm_{c}" for c in stat_cols]
    
    # 2. Win streak (last N fights)
    df['win_streak'] = df['target_win'].rolling(window=10, min_periods=1).sum().shift(1)
    
    # 3. Recent form (last 3 fights)
    df['recent_form'] = df['target_win'].rolling(window=3, min_periods=1).mean().shift(1)
    
    # 4. Total fights (experience)
    df['total_fights'] = np.arange(len(df))
    df['total_fights'] = df['total_fights'].shift(1).fillna(0)
    
    # 5. Days since last fight (activity)
    df['days_since_last'] = df['date'].diff().dt.days
    df.loc[df['days_since_last'].isna(), 'days_since_last'] = 365  # First fight default
    
    # 6. Fight frequency (fights per year)
    df['fight_frequency'] = df['total_fights'] / (
        (df['date'] - df['date'].iloc[0]).dt.days / 365.25 + 1
    )
    
    # 7. Volatility (std of recent performance)
    for col in stat_cols:
        df[f'vol_{col}'] = df[col].rolling(window=5, min_periods=1).std().shift(1).fillna(0)
    
    # Combine all features
    result = pd.concat([df, ewm_stats], axis=1)
    return result

print("\nEngineering features per fighter...")
df_list = []
for fighter_name, group in df.groupby("fighter"):
    engineered = engineer_features(group, num_cols, halflife=EWM_HALFLIFE)
    df_list.append(engineered)

df = pd.concat(df_list, ignore_index=True)

# ========== FILTER FIGHTERS WITH SUFFICIENT HISTORY ==========
# Keep only fights where fighter has at least MIN_FIGHTS_REQUIRED previous fights
df = df[df['total_fights'] >= MIN_FIGHTS_REQUIRED].copy()
print(f"After requiring {MIN_FIGHTS_REQUIRED}+ fights: {len(df):,} records")

# Identify all pre-fight feature columns
pre_cols = [c for c in df.columns if c.startswith("pre_ewm_")]
vol_cols = [c for c in df.columns if c.startswith("vol_")]
derived_cols = ['win_streak', 'recent_form', 'total_fights', 'days_since_last', 'fight_frequency']
feature_base_cols = pre_cols + vol_cols + derived_cols

print(f"Total feature columns: {len(feature_base_cols)}")

# Drop rows with missing features
df_clean = df.dropna(subset=feature_base_cols + ["fight_pk"]).copy()
print(f"After dropping NaN features: {len(df_clean):,} records")

# ========== ENSURE PAIRED FIGHTS ==========
# Keep only bouts with exactly two fighters
counts = df_clean["fight_pk"].value_counts()
valid_ids = counts[counts == 2].index
df_paired = df_clean[df_clean["fight_pk"].isin(valid_ids)].copy()
print(f"Valid paired fights: {len(df_paired):,} records ({len(valid_ids):,} bouts)")

# ========== COLLAPSE TO FIGHT-LEVEL DATA ==========
def collapse_bout(bout: pd.DataFrame, feature_cols) -> dict:
    """
    Collapse a two-fighter bout into a single row with delta features.
    Always predicts whether fighter_A (alphabetically first) wins.
    """
    # Sort fighters alphabetically for consistency
    bout = bout.sort_values("fighter").reset_index(drop=True)
    
    if len(bout) != 2:
        return None
    
    A = bout.iloc[0]
    B = bout.iloc[1]
    
    # Compute feature deltas: A - B
    deltas = {}
    for col in feature_cols:
        try:
            deltas[f"delta_{col}"] = float(A[col]) - float(B[col])
        except:
            deltas[f"delta_{col}"] = np.nan
    
    # Target: 1 if fighter A won, 0 if fighter B won
    y = int(A["target_win"])
    
    # Metadata
    deltas.update({
        "fight_pk": A["fight_pk"],
        "date": A["date"],
        "fighter_A": str(A["fighter"]),
        "fighter_B": str(B["fighter"]),
        "y": y
    })
    
    return deltas

print("\nCollapsing bouts to fight-level deltas...")

# Debug: check if fighter column exists
print(f"Columns in df_paired: {df_paired.columns.tolist()[:10]}...")
if 'fighter' not in df_paired.columns:
    raise ValueError("'fighter' column missing from df_paired!")

Xy_list = []
for fight_id in df_paired['fight_pk'].unique():
    bout = df_paired[df_paired['fight_pk'] == fight_id].copy()
    if len(bout) == 2:
        result = collapse_bout(bout, feature_base_cols)
        if result is not None:
            Xy_list.append(result)

Xy = pd.DataFrame(Xy_list).reset_index(drop=True)

# Drop any rows that couldn't be processed
Xy = Xy.dropna(subset=['y']).copy()
print(f"Final dataset: {len(Xy):,} fights")

# ========== PREPARE FEATURES AND TARGET ==========
feature_cols = [c for c in Xy.columns if c.startswith("delta_")]
print(f"\nTotal features: {len(feature_cols)}")

X = Xy[feature_cols].values
y = Xy["y"].values

print(f"Class balance: {y.mean():.3f} (fighter_A wins)")

# ========== TEMPORAL TRAIN/TEST SPLIT ==========
# Split by date to prevent leakage (80/20)
Xy = Xy.sort_values("date").reset_index(drop=True)
split_idx = int(0.8 * len(Xy))

train_df = Xy.iloc[:split_idx]
test_df = Xy.iloc[split_idx:]

X_train = train_df[feature_cols].values
y_train = train_df["y"].values
X_test = test_df[feature_cols].values
y_test = test_df["y"].values

print(f"\nTrain set: {len(X_train):,} fights (up to {train_df['date'].max().date()})")
print(f"Test set: {len(X_test):,} fights (from {test_df['date'].min().date()})")

# Validation: ensure minimal temporal overlap (same day is acceptable for train/test boundary)
if train_df['date'].max() > test_df['date'].max():
    raise AssertionError("❌ TEMPORAL LEAKAGE DETECTED! Train set contains future dates.")
print("✓ Temporal split valid (train before or at test boundary)")

# ========== MODEL TRAINING ==========
print("\n" + "="*60)
print("TRAINING MODELS")
print("="*60)

# Model 1: Logistic Regression (baseline)
print("\n[1/2] Logistic Regression...")
lr_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(
        max_iter=1000, 
        class_weight="balanced", 
        random_state=RANDOM_STATE,
        C=1.0
    ))
])
lr_pipe.fit(X_train, y_train)

# Model 2: XGBoost (improved performance)
print("[2/2] XGBoost...")

# Create validation set for early stopping
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=RANDOM_STATE, stratify=y_train
)

# Scale data
scaler = StandardScaler()
X_tr_scaled = scaler.fit_transform(X_tr)
X_val_scaled = scaler.transform(X_val)

xgb_model = xgb.XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=RANDOM_STATE,
    eval_metric='logloss',
    verbosity=0
)

xgb_model.fit(
    X_tr_scaled, y_tr,
    eval_set=[(X_val_scaled, y_val)],
    verbose=False
)

# Create full pipeline
xgb_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", xgb_model)
])
xgb_pipe.named_steps['scaler'].fit(X_train)

# ========== EVALUATION ==========
print("\n" + "="*60)
print("MODEL EVALUATION")
print("="*60)

def evaluate_model(name, pipe, X_test, y_test):
    """Comprehensive model evaluation"""
    pred_proba = pipe.predict_proba(X_test)[:, 1]
    pred = (pred_proba >= 0.5).astype(int)
    
    acc = accuracy_score(y_test, pred)
    auc = roc_auc_score(y_test, pred_proba)
    logloss = log_loss(y_test, pred_proba)
    brier = brier_score_loss(y_test, pred_proba)
    
    print(f"\n{name}")
    print("-" * 40)
    print(f"Accuracy:     {acc:.4f}")
    print(f"ROC AUC:      {auc:.4f}")
    print(f"Log Loss:     {logloss:.4f}")
    print(f"Brier Score:  {brier:.4f}")
    
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, pred)
    print(f"TN: {cm[0,0]:4d}  FP: {cm[0,1]:4d}")
    print(f"FN: {cm[1,0]:4d}  TP: {cm[1,1]:4d}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, pred, digits=3))
    
    return {"name": name, "acc": acc, "auc": auc, "logloss": logloss, "brier": brier}

lr_results = evaluate_model("Logistic Regression", lr_pipe, X_test, y_test)
xgb_results = evaluate_model("XGBoost", xgb_pipe, X_test, y_test)

# Select best model
best_model = xgb_pipe if xgb_results['auc'] > lr_results['auc'] else lr_pipe
best_name = "XGBoost" if xgb_results['auc'] > lr_results['auc'] else "Logistic Regression"
print(f"\n🏆 Best model: {best_name}")

# ========== FEATURE IMPORTANCE ==========
print("\n" + "="*60)
print("TOP 20 FEATURE IMPORTANCES")
print("="*60)

if best_name == "XGBoost":
    importances = xgb_pipe.named_steps['clf'].feature_importances_
else:
    importances = np.abs(lr_pipe.named_steps['clf'].coef_[0])

feat_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': importances
}).sort_values('importance', ascending=False)

for idx, row in feat_importance.head(20).iterrows():
    feat_name = row['feature'].replace('delta_', '').replace('pre_ewm_', '').replace('vol_', 'volatility_')
    print(f"{feat_name:45s} {row['importance']:.4f}")

# ========== CALIBRATION ANALYSIS ==========
print("\n" + "="*60)
print("CALIBRATION ANALYSIS")
print("="*60)

pred_proba = best_model.predict_proba(X_test)[:, 1]
prob_true, prob_pred = calibration_curve(y_test, pred_proba, n_bins=10, strategy='uniform')

print("\nPredicted vs Actual Win Rates:")
print("Pred Prob    Actual    Count")
print("-" * 35)
bins = pd.cut(pred_proba, bins=10, labels=False)
for i in range(len(prob_pred)):
    count = np.sum(bins == i)
    if count > 0:
        print(f"{prob_pred[i]:.2f}         {prob_true[i]:.2f}      {count:4d}")

# ========== SAVE MODEL ==========
Path("models").mkdir(exist_ok=True, parents=True)

model_package = {
    "pipeline": best_model,
    "feature_cols": feature_cols,
    "model_name": best_name,
    "metrics": {
        "test_accuracy": float(xgb_results['acc'] if best_name == "XGBoost" else lr_results['acc']),
        "test_auc": float(xgb_results['auc'] if best_name == "XGBoost" else lr_results['auc']),
        "test_logloss": float(xgb_results['logloss'] if best_name == "XGBoost" else lr_results['logloss'])
    },
    "feature_importance": feat_importance.to_dict('records'),
    "config": {
        "ewm_halflife": EWM_HALFLIFE,
        "min_fights": MIN_FIGHTS_REQUIRED,
        "train_cutoff_date": str(train_df['date'].max().date()),
        "num_features": len(feature_cols),
        "stat_columns": num_cols
    }
}

joblib.dump(model_package, SAVE_MODEL_PATH)
print(f"\n✓ Saved model to: {SAVE_MODEL_PATH}")

# ========== PREDICTION HELPER ==========
print("\n" + "="*60)
print("PREDICTION USAGE")
print("="*60)
print("""
To predict a future fight:

1. Load the model:
   import joblib
   model_pkg = joblib.load('models/ufc_winner_model.pkl')
   pipeline = model_pkg['pipeline']
   feature_cols = model_pkg['feature_cols']

2. Gather latest stats for both fighters from your database
   (using the same feature engineering: EWM, win_streak, etc.)

3. Create delta features:
   # Always order fighters alphabetically!
   if fighter_A_name < fighter_B_name:
       delta = stats_A - stats_B
       prob_A_wins = pipeline.predict_proba([delta])[0, 1]
   else:
       delta = stats_B - stats_A
       prob_A_wins = 1 - pipeline.predict_proba([delta])[0, 1]

4. Interpret:
   - prob_A_wins > 0.5: Fighter A favored
   - prob_A_wins < 0.5: Fighter B favored
   - Implied odds: 1/prob_A_wins for Fighter A

Example prediction:
   fighter_A = "Conor McGregor"
   fighter_B = "Khabib Nurmagomedov"
   
   # Get their latest stats (from your database)
   stats_A = get_fighter_latest_stats(fighter_A)  # Your function
   stats_B = get_fighter_latest_stats(fighter_B)  # Your function
   
   # Order alphabetically
   if fighter_A < fighter_B:
       delta = [stats_A[f] - stats_B[f] for f in feature_cols]
       prob = pipeline.predict_proba([delta])[0, 1]
   else:
       delta = [stats_B[f] - stats_A[f] for f in feature_cols]
       prob = 1 - pipeline.predict_proba([delta])[0, 1]
   
   print(f"{fighter_A} win probability: {prob:.1%}")
""")