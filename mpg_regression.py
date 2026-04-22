33# ============================================================
# MPG Regression Project
# Topics: Load Libraries, Load Data, Clean, EDA, Visualization,
#         Correlation, Hypothesis Testing, Model, Train, Predict
# ============================================================

# ── 1. LOAD LIBRARIES ────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import warnings
warnings.filterwarnings("ignore")

print("=" * 60)
print("  MPG REGRESSION PROJECT")
print("=" * 60)
print("\n[1] Libraries loaded successfully.\n")

# ── 2. LOAD DATASET ──────────────────────────────────────────
#PATH = r"C:\Users\ACER\Downloads\mpg.csv"
df = pd.read_csv("mpg.csv");

print("[2] Dataset Loaded")
print(f"    Shape : {df.shape}")
print(f"    Columns: {list(df.columns)}\n")
print(df.head())

# ── 3. DATA CLEANING ─────────────────────────────────────────
print("\n" + "=" * 60)
print("[3] DATA CLEANING")
print("=" * 60)

print("\nMissing values before cleaning:")
print(df.isnull().sum())

# Replace '?' with NaN (common in UCI MPG dataset)
df.replace("?", np.nan, inplace=True)

# Convert horsepower to numeric if it exists
if "horsepower" in df.columns:
    df["horsepower"] = pd.to_numeric(df["horsepower"], errors="coerce")

# Drop rows with any NaN
df.dropna(inplace=True)
df.reset_index(drop=True, inplace=True)

# Drop non-numeric / identifier columns if present
drop_cols = [c for c in ["car name", "name"] if c in df.columns]
if drop_cols:
    df.drop(columns=drop_cols, inplace=True)

print("\nMissing values after cleaning:")
print(df.isnull().sum())
print(f"\nClean dataset shape: {df.shape}")

# ── 4. EDA ───────────────────────────────────────────────────
print("\n" + "=" * 60)
print("[4] EXPLORATORY DATA ANALYSIS (EDA)")
print("=" * 60)

print("\nDescriptive Statistics:")
print(df.describe())

print("\nData Types:")
print(df.dtypes)

# ── 5. VISUALIZATION ─────────────────────────────────────────
print("\n[5] Generating Visualizations...")

# 5a. Distribution of target variable
target = "mpg" if "mpg" in df.columns else df.columns[0]
print(f"    Target variable: '{target}'")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Graph 1: MPG Distribution & Normality Check", fontsize=14, fontweight="bold", y=1.02)

axes[0].hist(df[target], bins=20, color="steelblue", edgecolor="white")
axes[0].set_title(f"1a. Histogram — Distribution of {target.upper()}")
axes[0].set_xlabel(target)
axes[0].set_ylabel("Frequency")

stats.probplot(df[target], dist="norm", plot=axes[1])
axes[1].set_title(f"1b. Q-Q Plot — Normality of {target.upper()}")
plt.tight_layout()
plt.savefig("plot_distribution.png", dpi=100, bbox_inches="tight")
plt.show()
print("    Saved: plot_distribution.png")

# 5b. Pairplot of numeric features
numeric_df = df.select_dtypes(include=[np.number])
pair_cols = numeric_df.columns[:6].tolist()   # limit to 6 cols for readability
pair_grid = sns.pairplot(numeric_df[pair_cols], diag_kind="kde", plot_kws={"alpha": 0.4})
pair_grid.fig.suptitle("Graph 2: Pairplot — Relationships Between Features", fontsize=14, fontweight="bold", y=1.02)
plt.savefig("plot_pairplot.png", dpi=100, bbox_inches="tight")
plt.show()
print("    Saved: plot_pairplot.png")

# 5c. Boxplots
box_axes = numeric_df.plot(kind="box", subplots=True, layout=(2, -1),
                figsize=(14, 7), sharex=False, sharey=False)
plt.suptitle("Graph 3: Boxplots — Spread & Outliers of Each Feature",
             fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("plot_boxplots.png", dpi=100, bbox_inches="tight")
plt.show()
print("    Saved: plot_boxplots.png")

# ── 6. CORRELATION ───────────────────────────────────────────
print("\n" + "=" * 60)
print("[6] CORRELATION ANALYSIS")
print("=" * 60)

corr_matrix = numeric_df.corr()
print("\nCorrelation Matrix:")
print(corr_matrix)

plt.figure(figsize=(10, 7))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm",
            square=True, linewidths=0.5)
plt.title("Graph 4: Correlation Heatmap — Feature Relationships",
          fontsize=14, fontweight="bold", pad=15)
plt.tight_layout()
plt.savefig("plot_correlation.png", dpi=100, bbox_inches="tight")
plt.show()
print("    Saved: plot_correlation.png")

print(f"\nTop correlations with '{target}':")
print(corr_matrix[target].sort_values(ascending=False))

# ── 7. HYPOTHESIS TESTING ────────────────────────────────────
print("\n" + "=" * 60)
print("[7] HYPOTHESIS TESTING")
print("=" * 60)

# Pearson correlation test between each feature and target
print(f"\nPearson Correlation Test (feature vs '{target}'):")
print(f"{'Feature':<20} {'r':>8} {'p-value':>12} {'Significant?':>14}")
print("-" * 58)
for col in numeric_df.columns:
    if col == target:
        continue
    r, p = stats.pearsonr(numeric_df[col], numeric_df[target])
    sig = "Yes ✓" if p < 0.05 else "No"
    print(f"{col:<20} {r:>8.4f} {p:>12.4e} {sig:>14}")

# Normality test on target
stat, p_norm = stats.shapiro(numeric_df[target].sample(min(50, len(numeric_df)), random_state=42))
print(f"\nShapiro-Wilk Normality Test on '{target}':")
print(f"  Statistic = {stat:.4f}, p-value = {p_norm:.4f}")
print(f"  Normal distribution? {'Yes' if p_norm > 0.05 else 'No (skewed)'}")

# ── 8. CREATE MODEL ──────────────────────────────────────────
print("\n" + "=" * 60)
print("[8] CREATE MODEL")
print("=" * 60)

features = [c for c in numeric_df.columns if c != target]
X = numeric_df[features]
y = numeric_df[target]

print(f"\nFeatures used : {features}")
print(f"Target        : {target}")

# ── 9. TRAIN MODEL ───────────────────────────────────────────
print("\n" + "=" * 60)
print("[9] TRAIN MODEL")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

model = LinearRegression()
model.fit(X_train_sc, y_train)

print(f"\nTrain size : {X_train.shape[0]} samples")
print(f"Test  size : {X_test.shape[0]} samples")
print("\nModel Coefficients:")
for feat, coef in zip(features, model.coef_):
    print(f"  {feat:<20}: {coef:.4f}")
print(f"  {'Intercept':<20}: {model.intercept_:.4f}")

# ── 10. PREDICTION ───────────────────────────────────────────
print("\n" + "=" * 60)
print("[10] PREDICTION")
print("=" * 60)

y_pred = model.predict(X_test_sc)

# Actual vs Predicted plot
plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_pred, alpha=0.6, color="steelblue", edgecolors="white")
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()], "r--", lw=2, label="Perfect Fit")
plt.xlabel("Actual MPG")
plt.ylabel("Predicted MPG")
plt.title("Graph 5: Actual vs Predicted MPG — Model Performance",
          fontsize=13, fontweight="bold")
plt.legend()
plt.tight_layout()
plt.savefig("plot_actual_vs_predicted.png", dpi=100, bbox_inches="tight")
plt.show()
print("    Saved: plot_actual_vs_predicted.png")

# Residuals plot
residuals = y_test - y_pred
plt.figure(figsize=(8, 4))
plt.scatter(y_pred, residuals, alpha=0.6, color="coral", edgecolors="white")
plt.axhline(0, color="black", linestyle="--")
plt.xlabel("Predicted MPG")
plt.ylabel("Residuals")
plt.title("Graph 6: Residuals Plot — Error Distribution of Predictions",
          fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("plot_residuals.png", dpi=100, bbox_inches="tight")
plt.show()
print("    Saved: plot_residuals.png")

# ── 11. PRINT RESULTS ────────────────────────────────────────
print("\n" + "=" * 60)
print("[11] RESULTS SUMMARY")
print("=" * 60)

mae  = mean_absolute_error(y_test, y_pred)
mse  = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2   = r2_score(y_test, y_pred)

print(f"\n  Mean Absolute Error  (MAE)  : {mae:.4f}")
print(f"  Mean Squared Error   (MSE)  : {mse:.4f}")
print(f"  Root Mean Sq. Error  (RMSE) : {rmse:.4f}")
print(f"  R² Score                    : {r2:.4f}")
print(f"\n  Model explains {r2*100:.2f}% of the variance in MPG.")

print("\n" + "=" * 60)
print("  PROJECT COMPLETE")
print("=" * 60)
