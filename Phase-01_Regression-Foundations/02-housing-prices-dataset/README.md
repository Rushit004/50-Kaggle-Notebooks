# 🟢 02 · Housing Price Regression
**Phase:** Regression Foundations · **Dataset:** [Housing Prices Dataset](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset)

| Rows | Features | Best Model | Best Holdout R² | Best RMSE |
|---|---|---|---|---|
| 545 | 12 | Linear Regression | 0.6529 | 1,324,506.96 |

---

## 📋 Problem
Predict house price from a mix of numerical (`area`, `bedrooms`, `bathrooms`, `stories`, `parking`) and categorical (`mainroad`, `guestroom`, `basement`, `hotwaterheating`, `airconditioning`, `prefarea`, `furnishingstatus`) features — the first notebook in this phase that needs categorical encoding alongside scaling, not just a clean numeric table.

---

## 🔬 EDA Insights
- `area` is the strongest single predictor of `price` (r = 0.54), followed by `bathrooms` (0.52) and `stories` (0.42) — nothing dominates the way `Square_Footage` did in notebook 1 (r = 0.99).
- Every binary amenity — main-road access, guestroom, basement, hot water heating, air conditioning, preferred area — shows a visibly higher median price in the "yes" group via boxplots, even though these features are invisible to `.corr()` before encoding. Furnished homes price above semi-furnished, which price above unfurnished.
- No missing values, 0 duplicates across 545 rows. Both `price` and `area` are right-skewed.

---

## ⚙️ Preprocessing & Feature Decisions
- Numeric features (`area`, `bedrooms`, `bathrooms`, `stories`, `parking`) scaled with `StandardScaler`.
- 6 binary categoricals mapped `yes`/`no` → `1`/`0` with `np.where`.
- `furnishingstatus` (3 categories) one-hot encoded with `drop='first'` → 2 dummy columns, avoiding the dummy-variable trap.
- 80/20 train-test split, `random_state=42`.
- **Issue found:** the scaler was fit on the full dataframe *before* the split (not on `X_train` only), so test-set statistics leaked into the scaling parameters. Effect on these results is likely small at 545 rows, but the correct order is `split → fit_transform(train) → transform(test)` — flagging this rather than quietly treating the numbers below as leak-free.

---

## 🧪 Models & Results
| Model | Best Params | Holdout RMSE | Holdout R² |
|---|---|---|---|
| **Linear Regression** | — | **1,324,506.96** | **0.6529** |
| Lasso | α = 100 | 1,324,622.27 | 0.6529 |
| Ridge | α = 10 | 1,338,441.99 | 0.6456 |
| ElasticNet | α = 0.1, l1_ratio = 0.7 | 1,342,205.76 | 0.6436 |

**What worked:** Plain Linear Regression again edged out the regularized variants, though this time by a hair — Lasso landed at the identical R² (0.6529) with an RMSE only ~115 higher.

**What didn't:** All four models plateau around R² ≈ 0.65. With 12 mixed numeric/categorical features explaining only ~65% of price variance (vs. notebook 1's ~99.8% with one dominant numeric feature), there's real unexplained variance left, and tuning `alpha`/`l1_ratio` across a 6–30-point grid didn't close it. The notebook's own conclusion names target skew as the likely culprit but doesn't test a log-transform — that's the natural next experiment.

**Lesson:** Ridge/Lasso/ElasticNet were tuned with `GridSearchCV(cv=5)`, but Linear Regression's headline R² comes from a single holdout split with no cross-validation — not a fair comparison. Combined with the scaling-order issue above, the next version of this notebook should: (1) split before scaling, (2) run `cross_val_score` on Linear Regression too, so all four models sit on the same footing the way notebook 1's table did.

---

## 🔁 Reusable Pattern
`binary-map → one-hot (drop first) → scale → split → GridSearchCV` — pattern for tabular regression with mixed categorical/numeric features:
```python
# Binary yes/no -> 1/0
for col in binary_cols:
    df[col] = np.where(df[col] == 'yes', 1, 0)

# Multi-category -> one-hot (drop first avoids the dummy trap)
ohe = OneHotEncoder(drop='first', sparse_output=False)
encoded = ohe.fit_transform(df[['furnishingstatus']])
encoded_df = pd.DataFrame(encoded, columns=ohe.get_feature_names_out(['furnishingstatus']), index=df.index)
df = pd.concat([df.drop('furnishingstatus', axis=1), encoded_df], axis=1)

# Regularization sweep
param_grid = {'alpha': [0.001, 0.01, 0.1, 1, 10, 100]}
grid = GridSearchCV(Ridge(), param_grid, cv=5, scoring='r2', n_jobs=-1)
grid.fit(X_train, y_train)
```

---

## 📌 Concepts Used
`Linear Regression` · `Ridge Regression` · `Lasso Regression` · `ElasticNet` · `GridSearchCV` · `StandardScaler` · `One-Hot Encoding` · `Binary Encoding` · `Correlation Analysis`

---

## 💭 Takeaway
Mixed numeric + categorical data is a step harder than notebook 1's clean numeric set — R² dropped from ~0.998 to ~0.65 once no single feature was near-perfectly correlated with price. Regularization barely moved the needle here for the same reason as notebook 1: correlations among the 12 features aren't high enough for multicollinearity to be the real bottleneck. The two things actually worth fixing next: scale *after* splitting, not before, and log-transform the skewed target before modeling.