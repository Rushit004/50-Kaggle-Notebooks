# 🟢 01 · House Price Regression
**Phase:** Regression Foundations · **Dataset:** [House Price Regression Dataset](https://www.kaggle.com/datasets/prokshitha/home-value-insights)

| Rows | Features | Best Model | Best CV R² | Best MAE |
|---|---|---|---|---|
| 1,000 | 7 | Linear Regression | 0.9985 | 8,174.58 |

---
## 📋 Problem
Predict house sale price from structural and quality features, establishing the baseline regression pipeline (EDA → preprocessing → model → evaluation) that later notebooks in this phase build on.

---
## 🔬 EDA Insights
- `Square_Footage` correlates with `House_Price` at **0.99** — it's doing almost all the predictive work.
- `Num_Bathrooms` (−0.002) and `Neighborhood_Quality` (−0.008) are essentially uncorrelated with price in this dataset.
- No missing values, no duplicates, target distribution near-symmetric (skew −0.06) — a clean, low-noise dataset.

---
## ⚙️ Preprocessing & Feature Decisions
- 80/20 train-test split, `StandardScaler` on all numeric features.
- **Decision:** kept all 7 features rather than dropping the weakly-correlated ones.

---
## 🧪 Models & Results
| Model | Holdout MAE | Holdout R² | CV Mean R² |
|---|---|---|---|
| Linear Regression | **8,174.58** | 0.9984 | 0.9985 |
| Ridge (alpha=10) | 9,048.11 | 0.9981 | 0.9985 |

**What worked:** Plain Linear Regression — the relationship is linear enough that nothing fancier was needed.
**What didn't:** Ridge regularization added nothing (near-identical CV R² to plain OLS) — expected, since low correlation among features means little multicollinearity to correct. Also, an earlier pass that manually dropped the 3 weak-correlation columns actually performed *worse* (R² 0.994 vs. 0.998) — manual correlation-based filtering discarded signal a regularized model could still use. **Lesson: don't hand-drop low-correlation features before letting the model see them — correlation with the target isn't the same as no predictive value.**

---
## 🔁 Reusable Pattern
`scale → split → cross_val_score` — standard pattern for any tabular regression baseline:
```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
ss = StandardScaler()
X_train_trf = ss.fit_transform(X_train)
X_test_trf = ss.transform(X_test)

model = LinearRegression()
scores = cross_val_score(model, X, y, cv=5, scoring='r2')
```

---
## 📌 Concepts Used
`Linear Regression` · `Ridge Regression` · `StandardScaler` · `Train/Test Split` · `Cross-Validation` · `Correlation Analysis`

---
## 💭 Takeaway
A clean baseline dataset where one feature dominates — good for confirming the pipeline works end-to-end, but the real lesson was procedural: trust the model over manual correlation-based filtering unless you have a strong reason to drop a feature.
