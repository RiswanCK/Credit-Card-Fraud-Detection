import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

df = pd.read_csv("cleaned_creditcard.csv")

X = df.drop("Class", axis=1)
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
    )

scaler = StandardScaler()

X_train = X_train.copy()
X_test = X_test.copy()

X_train["Amount"] = scaler.fit_transform(X_train[["Amount"]]).ravel()
X_test["Amount"] = scaler.transform(X_test[["Amount"]]).ravel()

X_train["Time"] = scaler.fit_transform(X_train[["Time"]]).ravel()
X_test["Time"] = scaler.transform(X_test[["Time"]]).ravel()

smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

print("\nPreprocessing Completed!")

print("Training Shape:", X_train_smote.shape)
print("Testing Shape:", X_test.shape)


from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV

rf = RandomForestClassifier( random_state=42, n_jobs=-1)

param_grid = {
    "n_estimators": [100, 150, 200],
    "max_depth": [8, 12, 16, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2"]
}

random_search = RandomizedSearchCV(
    estimator=rf,
    param_distributions=param_grid,
    n_iter=10,
    scoring="average_precision",
    cv=3,
    random_state=42,
    n_jobs=-1,
    verbose=2)

print("\nStarting Hyperparameter Tuning...")

random_search.fit( X_train_smote, y_train_smote)

print("\nOptimization Completed!")
print("\nBest Parameters:")
print(random_search.best_params_)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

best_model = random_search.best_estimator_

y_pred = best_model.predict(X_test)

y_prob = best_model.predict_proba(X_test)[:, 1]

print("\nOPTIMIZED RANDOM FOREST RESULTS")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))
print("Average Precision:", average_precision_score(y_test, y_prob))

import joblib
joblib.dump(best_model, "optimized_random_forest.pkl")
joblib.dump(scaler, "scaler.pkl")

