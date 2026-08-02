# 50 Kaggle ML Notebooks Challenge

A plan to build 50 Kaggle notebooks across 50 different datasets — each notebook covering the **full data science lifecycle**: preprocessing → EDA → feature engineering → model training → evaluation. Datasets are sequenced to build complexity and cover a wide spread of feature types and ML model families (regression, classification, imbalanced/fraud, clustering, dimensionality reduction, recommenders, time series, NLP, computer vision).

## How to Use This

- Keep every notebook's structure identical: **Problem → Load & Inspect → EDA → Preprocessing → Feature Engineering → Model(s) → Evaluation → Conclusion.** Consistency makes 50 notebooks skimmable at a glance.
- Work through the phases in order — later phases assume comfort with the techniques from earlier ones.

## Phases

1. [Regression Foundations](#phase-1--regression-foundations-notebooks-1-6) — Notebooks 1–6
2. [Advanced Regression & Feature Engineering](#phase-2--advanced-regression--feature-engineering-notebooks-7-11) — Notebooks 7–11
3. [Classification Foundations](#phase-3--classification-foundations-notebooks-12-16) — Notebooks 12–16
4. [Classification with Heavy Categorical Feature Engineering](#phase-4--classification-with-heavy-categorical-feature-engineering-notebooks-17-21) — Notebooks 17–21
5. [Imbalanced Data, Fraud & Risk Modeling](#phase-5--imbalanced-data-fraud--risk-modeling-notebooks-22-26) — Notebooks 22–26
6. [Unsupervised Learning: Clustering & Dimensionality Reduction](#phase-6--unsupervised-learning-clustering--dimensionality-reduction-notebooks-27-31) — Notebooks 27–31
7. [Association Rules & Recommender Systems](#phase-7--association-rules--recommender-systems-notebooks-32-34) — Notebooks 32–34
8. [Time Series Forecasting](#phase-8--time-series-forecasting-notebooks-35-38) — Notebooks 35–38
9. [NLP & Text Classification](#phase-9--nlp--text-classification-notebooks-39-44) — Notebooks 39–44
10. [Geospatial & Signal Data](#phase-10--geospatial--signal-data-notebooks-45-46) — Notebooks 45–46
11. [Computer Vision Capstone](#phase-11--computer-vision-capstone-notebooks-47-50) — Notebooks 47–50

---

## Phase 1 — Regression Foundations (Notebooks 1–6)

| # | Dataset | Core Focus |
|---|---|---|
| 1 | [House Price Regression Dataset](https://www.kaggle.com/datasets/prokshitha/home-value-insights) | Linear Regression, basic EDA |
| 2 | [Housing Prices Dataset](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset) | Multiple regression, feature scaling |
| 3 | [Medical Cost Personal Datasets (Insurance)](https://www.kaggle.com/datasets/mirichoi0218/insurance) | Regression + categorical encoding |
| 4 | [Red Wine Quality](https://www.kaggle.com/datasets/uciml/red-wine-quality-cortez-et-al-2009) | Regression → classification, Random Forest |
| 5 | [California Housing Prices](https://www.kaggle.com/datasets/camnugent/california-housing-prices) | Geospatial features, Ridge/Lasso |
| 6 | [Concrete Compressive Strength](https://www.kaggle.com/datasets/elikplim/concrete-compressive-strength-data-set) | Nonlinear regression, polynomial features, SVR |

## Phase 2 — Advanced Regression & Feature Engineering (Notebooks 7–11)

| # | Dataset | Core Focus |
|---|---|---|
| 7 | [House Prices – Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) | Heavy feature engineering, XGBoost/LightGBM, stacking |
| 8 | [Vehicle Dataset from CarDekho](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho) | Categorical-heavy price prediction |
| 9 | [Students Performance in Exams](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams) | EDA-heavy, multi-target regression |
| 10 | [Life Expectancy (WHO)](https://www.kaggle.com/datasets/kumarajarshi/life-expectancy-who) | Missing-value imputation, panel data |
| 11 | [World Happiness Report](https://www.kaggle.com/datasets/unsdsn/world-happiness) | Multi-year EDA, correlation analysis |

## Phase 3 — Classification Foundations (Notebooks 12–16)

| # | Dataset | Core Focus |
|---|---|---|
| 12 | [Titanic – ML from Disaster](https://www.kaggle.com/competitions/titanic) | Binary classification, missing data |
| 13 | [Iris Species](https://www.kaggle.com/datasets/uciml/iris) | Multiclass baseline, KNN/SVM |
| 14 | [Breast Cancer Wisconsin (Diagnostic)](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data) | High-dim numeric, feature scaling |
| 15 | [Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) | Binary medical, class imbalance |
| 16 | [Heart Disease Data](https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data) | Medical classification, ensembles |

## Phase 4 — Classification with Heavy Categorical Feature Engineering (Notebooks 17–21)

| # | Dataset | Core Focus |
|---|---|---|
| 17 | [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) | Categorical-heavy churn prediction |
| 18 | [Adult Census Income](https://www.kaggle.com/datasets/uciml/adult-census-income) | Large mixed categorical/numeric |
| 19 | [Bank Marketing Dataset](https://www.kaggle.com/datasets/janiobachmann/bank-marketing-dataset) | Imbalanced marketing classification |
| 20 | [Mushroom Classification](https://www.kaggle.com/datasets/uciml/mushroom-classification) | All-categorical, one-hot encoding |
| 21 | [IBM HR Analytics Employee Attrition](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) | HR classification, feature importance |

## Phase 5 — Imbalanced Data, Fraud & Risk Modeling (Notebooks 22–26)

| # | Dataset | Core Focus |
|---|---|---|
| 22 | [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) | Extreme imbalance, SMOTE, anomaly detection |
| 23 | [Porto Seguro's Safe Driver Prediction](https://www.kaggle.com/competitions/porto-seguro-safe-driver-prediction) | Anonymized features, Gini metric |
| 24 | [Santander Customer Transaction Prediction](https://www.kaggle.com/competitions/santander-customer-transaction-prediction) | Large-scale anonymized binary classification |
| 25 | [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) | Large-scale fraud, feature engineering at scale |
| 26 | [Loan Prediction Problem Dataset](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset) | Missing values, business classification |

## Phase 6 — Unsupervised Learning: Clustering & Dimensionality Reduction (Notebooks 27–31)

| # | Dataset | Core Focus |
|---|---|---|
| 27 | [Mall Customer Segmentation Data](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python) | K-Means / Hierarchical clustering |
| 28 | [E-Commerce Data](https://www.kaggle.com/datasets/carrie1/ecommerce-data) | RFM analysis + clustering |
| 29 | [Human Activity Recognition with Smartphones](https://www.kaggle.com/datasets/uciml/human-activity-recognition-with-smartphones) | High-dim classification + PCA |
| 30 | [Gene Expression Cancer RNA-Seq](https://www.kaggle.com/datasets/debatreyadas/gene-expression-cancer-rna-seq) | Dimensionality reduction, ultra-high-dim |
| 31 | [Gene Expression Dataset (Golub et al.)](https://www.kaggle.com/datasets/crawford/gene-expression) | PCA + cancer-type classification |

## Phase 7 — Association Rules & Recommender Systems (Notebooks 32–34)

| # | Dataset | Core Focus |
|---|---|---|
| 32 | [Groceries Dataset](https://www.kaggle.com/datasets/heeraldedhia/groceries-dataset) | Apriori, association rule mining |
| 33 | [Instacart Market Basket Analysis](https://www.kaggle.com/competitions/instacart-market-basket-analysis) | Large-scale market basket analysis |
| 34 | [MovieLens 100K Dataset](https://www.kaggle.com/datasets/prajitdatta/movielens-100k-dataset) | Collaborative filtering recommender |

## Phase 8 — Time Series Forecasting (Notebooks 35–38)

| # | Dataset | Core Focus |
|---|---|---|
| 35 | [Air Passengers](https://www.kaggle.com/datasets/rakannimer/air-passengers) | Classic univariate series, trend/seasonality, ARIMA |
| 36 | [Rossmann Store Sales](https://www.kaggle.com/datasets/pratyushakar/rossmann-store-sales) | Multivariate forecasting |
| 37 | [Bike Sharing Demand](https://www.kaggle.com/c/bike-sharing-demand) | Time-based regression with weather features |
| 38 | [NYC Taxi Trip Duration](https://www.kaggle.com/c/nyc-taxi-trip-duration) | Geospatial + time feature engineering |

## Phase 9 — NLP & Text Classification (Notebooks 39–44)

| # | Dataset | Core Focus |
|---|---|---|
| 39 | [IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) | Binary sentiment, TF-IDF/Bag of Words |
| 40 | [Twitter US Airline Sentiment](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment) | Multiclass sentiment |
| 41 | [Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) | Binary text classification |
| 42 | [Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) | Large-scale text + ratings |
| 43 | [News Category Dataset](https://www.kaggle.com/datasets/rmisra/news-category-dataset) | Multiclass (40+ categories) |
| 44 | [Jigsaw Toxic Comment Classification](https://www.kaggle.com/competitions/jigsaw-toxic-comment-classification-challenge) | Multi-label text classification |

## Phase 10 — Geospatial & Signal Data (Notebooks 45–46)

| # | Dataset | Core Focus |
|---|---|---|
| 45 | [New York City Airbnb Open Data](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data) | Regression + text + geospatial |
| 46 | [Connectionist Bench (Sonar, Mines vs. Rocks)](https://www.kaggle.com/datasets/mohamedkhaledsadik/connectionist-bench-sonar-mines-vs-rocks) | Small-n, large-p signal classification |

## Phase 11 — Computer Vision Capstone (Notebooks 47–50)

| # | Dataset | Core Focus |
|---|---|---|
| 47 | [Digit Recognizer (MNIST)](https://www.kaggle.com/c/digit-recognizer) | Image classification basics → CNN |
| 48 | [Fashion MNIST](https://www.kaggle.com/datasets/zalando-research/fashionmnist) | CNN benchmarking |
| 49 | [Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification) | Multiclass scenes, transfer learning |
| 50 | [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) | Medical imaging, transfer learning capstone |
