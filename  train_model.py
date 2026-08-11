import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV


# ==========================================
# 1. Load Dataset
# ==========================================

df = pd.read_csv("student_data.csv")


# ==========================================
# 2. Clean Data
# ==========================================

df = df.dropna()


# ==========================================
# 3. Create Target
# ==========================================

# Pass = 1
# Fail = 0

df["Pass"] = (df["Final Score"] >= 60).astype(int)


# ==========================================
# 4. Select Features
# ==========================================

features = [
    "Attendance",
    "Assignment Score",
    "Midterm Score"
]

X = df[features]
y = df["Pass"]


# ==========================================
# 5. Train/Test Split
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ==========================================
# 6. Create Pipeline
# ==========================================

pipeline = Pipeline(
    [
        ("scaler", StandardScaler()),
        ("model", LogisticRegression())
    ]
)


# ==========================================
# 7. Hyperparameter Tuning
# ==========================================

param_grid = {
    "model__C": [0.01, 0.1, 1, 10, 100],
    "model__solver": ["liblinear", "lbfgs"],
    "model__max_iter": [100, 200, 500]
}


grid_search = GridSearchCV(
    pipeline,
    param_grid,
    cv=2,
    scoring="f1"
)


grid_search.fit(
    X_train,
    y_train
)


# ==========================================
# 8. Save Best Model
# ==========================================

best_model = grid_search.best_estimator_

joblib.dump(
    best_model,
    "model.pkl"
)


print("Model trained successfully.")
print("Best Parameters:")
print(grid_search.best_params_)

print("\nModel saved as model.pkl")