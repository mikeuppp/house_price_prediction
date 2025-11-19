"""
house_price_pipeline.py

Full pipeline for house price prediction:
- load CSV
- inspect & clean
- feature engineering & encoding
- train multiple models (Linear, Ridge, RandomForest, GradientBoosting)
- evaluate and save best model + predictions + visualizations
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import joblib

# === CONFIG ===
DATA_PATH = "real_estate_data.csv"   # set to your CSV path
OUT_DIR = "house_price_outputs"
os.makedirs(OUT_DIR, exist_ok=True)
RANDOM_STATE = 42

# === 1) Load & basic inspection ===
df = pd.read_csv(DATA_PATH)
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print(df.head())

# Try to detect target column name commonly used
possible_targets = ['price','SalePrice','sale_price','Sale_Price','amount']
target = None
for t in possible_targets:
    if t in df.columns:
        target = t
        break
if target is None:
    # fallback: choose numeric col with largest variance (print warning)
    numeric_candidates = df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_candidates:
        raise ValueError("No numeric columns found to use as target.")
    variances = df[numeric_candidates].var().sort_values(ascending=False)
    target = variances.index[0]
    print("Warning: Could not find standard target name. Using:", target)

print("Using target:", target)

# === 2) Missing values check ===
mv = df.isna().sum().sort_values(ascending=False)
print("Missing values (top):")
print(mv.head(30))

# === 3) Feature selection ===
# Exclude ID-like and date-like columns
exclude_keywords = ['id','date','timestamp','sale_date']
feature_cols = [c for c in df.columns if c != target and c.lower() not in exclude_keywords]
numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
cat_cols = df[feature_cols].select_dtypes(include=['object','category']).columns.tolist()

print("Numeric cols:", numeric_cols)
print("Categorical cols:", cat_cols)

# === 4) Quick EDA plots ===
plt.figure(figsize=(8,4))
plt.hist(df[target].dropna(), bins=60)
plt.title(f"Distribution of {target}")
plt.xlabel("Price")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "price_distribution.png"))
plt.show()

# Scatter price vs likely living area if present
living_candidates = [c for c in numeric_cols if 'sqft' in c.lower() or 'living' in c.lower() or 'area' in c.lower()]
if len(living_candidates) > 0:
    living_col = living_candidates[0]
    plt.figure(figsize=(6,4))
    plt.scatter(df[living_col], df[target], s=8, alpha=0.3)
    plt.title(f"{target} vs {living_col}")
    plt.xlabel(living_col)
    plt.ylabel(target)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "price_vs_livingarea.png"))
    plt.show()

# Boxplot of price by a categorical like zipcode if present
zipcode_candidates = [c for c in cat_cols if 'zip' in c.lower() or 'zipcode' in c.lower()]
if zipcode_candidates:
    z = zipcode_candidates[0]
    # use top 12 zips for plot clarity
    top_zips = df[z].value_counts().nlargest(12).index
    subset = df[df[z].isin(top_zips)]
    plt.figure(figsize=(10,5))
    subset.boxplot(column=target, by=z, rot=45)
    plt.title(f"{target} by {z} (top 12)")
    plt.suptitle("")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"price_by_{z}.png"))
    plt.show()

# === 5) Preprocessing pipeline ===
# For categories with high cardinality (zipcode etc.) keep top-k and map rest to 'OTHER' to keep one-hot manageable
def top_k_to_other(series, k=20):
    top = series.value_counts().nlargest(k).index
    return series.where(series.isin(top), other='OTHER')

df_prep = df.copy()
for c in cat_cols:
    df_prep[c] = top_k_to_other(df_prep[c], k=20)

X = df_prep[numeric_cols + cat_cols].copy()
y = df_prep[target].copy()

# train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=RANDOM_STATE)

# numeric pipeline: median imputation + scaling
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# categorical pipeline: one-hot, ignore unknowns at transform
categorical_pipeline = Pipeline([
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_pipeline, numeric_cols),
    ("cat", categorical_pipeline, cat_cols)
], remainder='drop')

# === 6) Models to train ===
models = [
    ("LinearRegression", LinearRegression()),
    ("Ridge", Ridge(random_state=RANDOM_STATE)),
    ("RandomForest", RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)),
    ("GradientBoosting", GradientBoostingRegressor(n_estimators=200, random_state=RANDOM_STATE))
]

results = []
pipelines = {}

for name, estimator in models:
    print(f"Training {name} ...")
    pipe = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    print(f" -> {name}: MAE={mae:.2f}, RMSE={rmse:.2f}, R2={r2:.4f}")
    results.append({"model": name, "MAE": mae, "RMSE": rmse, "R2": r2})
    pipelines[name] = pipe

results_df = pd.DataFrame(results).sort_values("RMSE")
results_df.to_csv(os.path.join(OUT_DIR, "model_results.csv"), index=False)
print("\nModel summary:")
print(results_df)

# === 7) Feature importance for tree-based models ===
def get_feature_names_from_preprocessor(preproc):
    feature_names = []
    for name, transformer, cols in preproc.transformers_:
        if name == 'num':
            feature_names.extend(cols)
        elif name == 'cat':
            # extractor for OneHotEncoder
            ohe = transformer.named_steps['onehot']
            cat_feature_names = ohe.get_feature_names_out(cols)
            feature_names.extend(cat_feature_names)
    return feature_names

feature_names = get_feature_names_from_preprocessor(preprocessor)

for tree_name in ["RandomForest", "GradientBoosting"]:
    if tree_name in pipelines:
        model = pipelines[tree_name].named_steps['model']
        if hasattr(model, "feature_importances_"):
            fi_vals = model.feature_importances_
            fi = pd.DataFrame({"feature": feature_names, "importance": fi_vals})
            fi = fi.sort_values("importance", ascending=False).head(30)
            fi.to_csv(os.path.join(OUT_DIR, f"{tree_name}_feature_importance.csv"), index=False)
            print(f"\nTop features for {tree_name}:")
            print(fi)
            # plot
            plt.figure(figsize=(8,6))
            plt.barh(fi['feature'][::-1], fi['importance'][::-1])
            plt.title(f"Top feature importances: {tree_name}")
            plt.xlabel("Importance")
            plt.tight_layout()
            plt.savefig(os.path.join(OUT_DIR, f"{tree_name}_feature_importance.png"))
            plt.show()

# === 8) Save best model and sample predictions ===
best_model = results_df.iloc[0]["model"]
best_pipeline = pipelines[best_model]
joblib.dump(best_pipeline, os.path.join(OUT_DIR, f"best_model_{best_model}.joblib"))
print("Saved best model:", best_model)

preds = best_pipeline.predict(X_test)
pred_df = X_test.copy()
pred_df[f"actual_{target}"] = y_test.values
pred_df[f"pred_{target}"] = preds
pred_df.to_csv(os.path.join(OUT_DIR, "test_set_predictions.csv"), index=False)
print("Saved test set predictions and model results to", OUT_DIR)

# === 9) Quick evaluation plots (predicted vs actual) ===
plt.figure(figsize=(6,6))
plt.scatter(y_test, preds, s=8, alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], linestyle="--")
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Predicted vs Actual")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "predicted_vs_actual.png"))
plt.show()

# === End ===
print("Done. Outputs are in:", os.path.abspath(OUT_DIR))
