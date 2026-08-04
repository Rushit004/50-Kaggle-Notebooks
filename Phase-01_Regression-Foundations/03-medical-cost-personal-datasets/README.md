# 🟡 03 · Medical Insurance Charges Regression
**Phase:** Advanced Regression & FE · **Dataset:** [Medical Cost Personal Datasets](https://www.kaggle.com/datasets/mirichoi0218/insurance)

| Rows | Features | Best Model | Best CV R² | Best MAE |
|---|---|---|---|---|
| 1,337 | 6 | Linear Regression | 0.7463 | 0.2607* |

*MAE/RMSE reported on the log1p-transformed target, not raw dollars — see Preprocessing.

🔗 [View & Run this Notebook on Kaggle](https://www.kaggle.com/code/rushittholiya/03-medical-cost-personal-datasets)

---

## 📋 Problem
Predict individual medical insurance charges from demographic, lifestyle, and regional features. This notebook extends the phase-01 baseline pattern into mixed numeric/categorical preprocessing and a head-to-head comparison of regularized linear models.

---

## 🔬 EDA Insights
- Smoking status is the single strongest driver of cost: non-smokers average roughly $8K in charges, while smokers average $30K–33K.
- `age` (r = 0.30) and `bmi` (r = 0.20) show only weak-to-moderate correlation with charges; `children` (r = 0.07) is nearly irrelevant.
- `charges` is heavily right-skewed with a bimodal shape among smokers (peaks near $20K and $40K) — a strong candidate for a log transform before modeling.
- Only 1 duplicate row and zero missing values — cleaning was minimal.
- The combination of smoking **and** high BMI (≥30) produces the highest charges of any group, an interaction that no single feature captures on its own.

---

## ⚙️ Preprocessing & Feature Decisions
- Dropped 1 duplicate row (1,338 → 1,337).
- `ColumnTransformer`: `StandardScaler` on `age`, `bmi`, `children`; `OneHotEncoder` on `sex`, `smoker`, `region`.
- **Decision:** log1p-transformed the target (`charges`) to correct its strong right skew — every R²/MAE/RMSE below is measured in log space, not original dollars.
- 80/20 train-test split (`random_state=42`).

---

## 🧪 Models & Results
| Model | Holdout MAE | Holdout R² | CV Mean R² |
|---|---|---|---|
| Linear Regression | **0.2607** | 0.8295 | 0.7463 |
| Ridge (best α=1) | 0.2611 | 0.8293 | 0.7464 |
| Lasso (best α=0.001) | 0.2612 | 0.8287 | 0.7464 |
| ElasticNet (best α=0.001, l1_ratio=0.3) | 0.2612 | 0.8291 | 0.7464 |

**What worked:** Plain Linear Regression — it matched or beat every tuned regularized variant on holdout MAE and R², despite none of the tuning.

**What didn't:** Running `GridSearchCV` across 7 alphas for Ridge/Lasso and 30 alpha × l1_ratio combos for ElasticNet bought less than 0.0001 CV R² over the untuned baseline. Same root cause as notebook 01 — low correlation between features means there's little multicollinearity for regularization to fix. **Lesson: check the correlation matrix before reaching for regularization; tuning is wasted compute on well-conditioned, low-collinearity features.**

---

## 🔁 Reusable Pattern
Mixed numeric/categorical preprocessing with a skewed-target log transform:
```python
trf = ColumnTransformer([
    ('scale_num', StandardScaler(), ['age', 'bmi', 'children']),
    ('ohe_cat', OneHotEncoder(handle_unknown='error'), ['sex', 'smoker', 'region'])
])

y = np.log1p(y)  # fix right-skewed target before splitting
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train_trf = trf.fit_transform(X_train)
X_test_trf = trf.transform(X_test)
```

---

## 📌 Concepts Used
`Linear Regression` · `Ridge Regression` · `Lasso Regression` · `ElasticNet` · `ColumnTransformer` · `OneHotEncoder` · `StandardScaler` · `Log Transformation` · `GridSearchCV` · `Cross-Validation` · `Correlation Analysis`

---

## 💭 Takeaway
A second, independent confirmation of the phase-01 lesson: when features aren't strongly collinear, regularized regression is a tuning exercise with no real payoff. The actual signal in this notebook was catching the skewed target early and encoding categoricals correctly — not which linear model variant ultimately won.

---

📎 More notebooks like this on my [Kaggle Profile](https://www.kaggle.com/rushittholiya)