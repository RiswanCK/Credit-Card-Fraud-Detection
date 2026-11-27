# ==========================================
# CREDIT CARD FRAUD DETECTION USING ML
# ==========================================

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from imblearn.over_sampling import SMOTE

from xgboost import XGBClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

import joblib

print("Libraries Imported Successfully!")


df = pd.read_csv("creditcard.csv")

print("\nDataset Loaded Successfully!")


print("\nFirst Five Records:")

print(df.head())

print("\nDataset Shape:")

print(df.shape)

print("\nColumn Names:")

print(df.columns)

print("\nData Types:")

print(df.dtypes)

print("\nDataset Information:")

df.info()

print("\nStatistical Summary:")

print(df.describe())

print("\nMissing Values:")

print(df.isnull().sum())

print("\nTotal Missing Values:")

print(df.isnull().sum().sum())

print("\nDuplicate Records:")

print(df.duplicated().sum())

print("\nTransaction Categories:")

print(df['Class'].value_counts())

print("\nTransaction Percentages:")

print(df['Class'].value_counts(normalize=True) * 100)

df = df.drop_duplicates()

print("\nDuplicates Removed Successfully!")
print("New Dataset Shape:", df.shape)

print("\nSTAGE 1 COMPLETED SUCCESSFULLY!")

# Visualizing Class Distribution
plt.figure(figsize=(7, 5))
sns.countplot(x='Class', data=df)
plt.title("Genuine vs Fraudulent Transactions")
plt.xlabel("Transaction Class")
plt.ylabel("Number of Transactions")
plt.xticks([0, 1], ['Genuine', 'Fraud'])
plt.show()


df.to_csv("cleaned_creditcard.csv", index=False)
print("\nCleaned Dataset Saved Successfully!")

# Loading Cleaned Dataset

df = pd.read_csv("cleaned_creditcard.csv")

print(df.shape)

# Transaction Amount Distribution
plt.figure(figsize=(10, 5))
sns.histplot(df['Amount'], bins=50, kde=True)
plt.title("Distribution of Transaction Amount")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")
plt.show()

# Comparing Transaction Amounts
plt.figure(figsize=(10, 5))
sns.histplot(data=df, x='Amount', hue='Class', bins=50, kde=True)
plt.title("Fraud vs Genuine Transaction Amount")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")
plt.show()

# Amount Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df['Amount'], kde=True)
plt.title("Amount Distribution")
plt.show()

# Time Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df['Time'], bins=50, kde=True)
plt.title("Transaction Time Distribution")
plt.xlabel("Time")
plt.ylabel("Frequency")
plt.show()

# Class Distribution
plt.figure(figsize=(7, 5))
sns.countplot(x='Class', data=df)
plt.title("Class Distribution")
plt.xlabel("Class (0 = Genuine, 1 = Fraud)")
plt.ylabel("Count")
plt.show()

# Bivariate Analysis
plt.figure(figsize=(8, 5))
sns.boxplot(x='Class', y='Amount', data=df)
plt.title("Transaction Amount vs Class")
plt.xlabel("Class (0 = Genuine, 1 = Fraud)")
plt.ylabel("Transaction Amount")
plt.show()

# Detecting Amount Outliers
plt.figure(figsize=(8, 5))
sns.boxplot(x=df['Amount'])
plt.title("Outlier Detection in Transaction Amount")
plt.show()

# IQR Method
Q1 = df['Amount'].quantile(0.25)
Q3 = df['Amount'].quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

print("Lower Limit:", lower_limit)
print("Upper Limit:", upper_limit)

outliers = df[
    (df['Amount'] < lower_limit) |
    (df['Amount'] > upper_limit)
]

print("Number of Outliers:", len(outliers))

# Correlation Heatmap
plt.figure(figsize=(16, 12))
correlation = df.corr()
sns.heatmap(correlation, cmap='coolwarm', annot=False)
plt.title("Correlation Heatmap")
plt.show()

# Finding Correlation with Class
class_correlation = df.corr()['Class'].sort_values(ascending=False)
print("\nCorrelation with Class:")
print(class_correlation)

# Visualizing Top Correlations
top_features = class_correlation.drop('Class').abs().sort_values(ascending=False).head(10)

plt.figure(figsize=(10, 6))
sns.barplot(x=top_features.values, y=top_features.index)
plt.title("Top 10 Features Correlated with Fraud")
plt.xlabel("Absolute Correlation")
plt.ylabel("Features")
plt.show()

import pandas as pd
import numpy as np

df = pd.read_csv("cleaned_creditcard.csv")
print("Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)

X = df.drop('Class', axis=1)
y = df['Class']

print("Features Shape:", X.shape)
print("Target Shape:", y.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
    )

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)
print("Training Target:", y_train.shape)
print("Testing Target:", y_test.shape)

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train['Amount'] = scaler.fit_transform(X_train[['Amount']]).ravel()
X_test['Amount'] = scaler.transform(X_test[['Amount']]).ravel()
X_train['Time'] = scaler.fit_transform(X_train[['Time']]).ravel()
X_test['Time'] = scaler.transform(X_test[['Time']]).ravel()

print("Feature Scaling Completed Successfully!")

from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train, y_train
)

print("Before SMOTE:")
print(y_train.value_counts())

print("\nAfter SMOTE:")
print(y_train_smote.value_counts())

print("\nFinal Training Dataset Shape:")
print(X_train_smote.shape)

print("\nFinal Testing Dataset Shape:")
print(X_test.shape)

print("\nTraining Class Distribution:")
print(y_train_smote.value_counts())

print("\nTesting Class Distribution:")
print(y_test.value_counts())

import pandas as pd
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# MODEL 1 - LOGISTIC REGRESSION
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train_smote, y_train_smote)
lr_predictions = lr_model.predict(X_test)

# MODEL 2 - DECISION TREE
dt_model = DecisionTreeClassifier(max_depth=8, random_state=42)
dt_model.fit(X_train_smote, y_train_smote)
dt_predictions = dt_model.predict(X_test)

# MODEL 3 - RANDOM FOREST
rf_model = RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
rf_model.fit(X_train_smote, y_train_smote)
rf_predictions = rf_model.predict(X_test)

# MODEL 4 - XGBOOST
from xgboost import XGBClassifier

xgb_model = XGBClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    random_state=42,
    eval_metric='logloss', 
    n_jobs=-1)
xgb_model.fit(X_train_smote, y_train_smote)
xgb_predictions = xgb_model.predict(X_test)

# MODEL PREDICTION COMPARISON
print("\nMODEL PREDICTIONS")
print("Logistic Regression:", lr_predictions[:10])
print("Decision Tree:", dt_predictions[:10])
print("Random Forest:", rf_predictions[:10])
print("XGBoost:", xgb_predictions[:10])

# SAVING TRAINED MODELS
import joblib

joblib.dump(lr_model, "logistic_regression.pkl")
joblib.dump(dt_model, "decision_tree.pkl")
joblib.dump(rf_model, "random_forest.pkl")
joblib.dump(xgb_model, "xgboost_model.pkl")


from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve
)

import matplotlib.pyplot as plt
import seaborn as sns

# ACCURACY SCORE
print("\nMODEL ACCURACY")
print("Logistic Regression:", accuracy_score(y_test, lr_predictions))
print("Decision Tree:", accuracy_score(y_test, dt_predictions))
print("Random Forest:", accuracy_score(y_test, rf_predictions))
print("XGBoost:", accuracy_score(y_test, xgb_predictions))

# PRECISION SCORE
print("\nMODEL PRECISION")
print("Logistic Regression:", precision_score(y_test, lr_predictions))
print("Decision Tree:", precision_score(y_test, dt_predictions))
print("Random Forest:", precision_score(y_test, rf_predictions))
print("XGBoost:", precision_score(y_test, xgb_predictions))

# RECALL SCORE
print("\nMODEL RECALL")
print("Logistic Regression:", recall_score(y_test, lr_predictions))
print("Decision Tree:", recall_score(y_test, dt_predictions))
print("Random Forest:", recall_score(y_test, rf_predictions))
print("XGBoost:", recall_score(y_test, xgb_predictions))

# F1 SCORE
print("\nMODEL F1 SCORE")
print("Logistic Regression:", f1_score(y_test, lr_predictions))
print("Decision Tree:", f1_score(y_test, dt_predictions))
print("Random Forest:", f1_score(y_test, rf_predictions))
print("XGBoost:", f1_score(y_test, xgb_predictions))

cm = confusion_matrix(y_test, lr_predictions)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Logistic Regression Confusion Matrix")
plt.xlabel("Predicted Values")
plt.ylabel("Actual Values")
plt.show()

# CONFUSION MATRIX FUNCTION

def plot_confusion_matrix(y_true, y_pred, model_name):

    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(model_name + " Confusion Matrix")
    plt.xlabel("Predicted Values")
    plt.ylabel("Actual Values")
    plt.show()

plot_confusion_matrix(y_test, dt_predictions, "Decision Tree")
plot_confusion_matrix(y_test, rf_predictions, "Random Forest")
plot_confusion_matrix(y_test, xgb_predictions, "XGBoost")

# CLASSIFICATION REPORT

print("\nLOGISTIC REGRESSION REPORT")
print(classification_report(y_test, lr_predictions))

print("\nDECISION TREE REPORT")
print(classification_report(y_test, dt_predictions))

print("\nRANDOM FOREST REPORT")
print(classification_report(y_test, rf_predictions))

print("\nXGBOOST REPORT")
print(classification_report(y_test, xgb_predictions))

# ROC-AUC CURVE

models = {
    "Logistic Regression": lr_model,
    "Decision Tree": dt_model,
    "Random Forest": rf_model,
    "XGBoost": xgb_model
}

plt.figure(figsize=(10, 7))

for name, model in models.items():

    y_probability = model.predict_proba(X_test)[:, 1]
    fpr, tpr, thresholds = roc_curve( y_test, y_probability)
    auc_score = roc_auc_score( y_test, y_probability)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_score:.3f})")

plt.plot([0, 1], [0, 1], linestyle='--')
plt.title("ROC-AUC Curve Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.show()

# MODEL COMPARISON TABLE
results = {
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "XGBoost"
    ],

    "Accuracy": [
        accuracy_score(y_test, lr_predictions),
        accuracy_score(y_test, dt_predictions),
        accuracy_score(y_test, rf_predictions),
        accuracy_score(y_test, xgb_predictions)
    ],

    "Precision": [
        precision_score(y_test, lr_predictions),
        precision_score(y_test, dt_predictions),
        precision_score(y_test, rf_predictions),
        precision_score(y_test, xgb_predictions)
    ],

    "Recall": [
        recall_score(y_test, lr_predictions),
        recall_score(y_test, dt_predictions),
        recall_score(y_test, rf_predictions),
        recall_score(y_test, xgb_predictions)
    ],

    "F1 Score": [
        f1_score(y_test, lr_predictions),
        f1_score(y_test, dt_predictions),
        f1_score(y_test, rf_predictions),
        f1_score(y_test, xgb_predictions)
    ]
}

results_df = pd.DataFrame(results)

print("\nFINAL MODEL COMPARISON")
print(results_df.round(4))

results_df.to_csv( "model_comparison.csv", index=False)
print("\nModel Comparison Saved Successfully!")