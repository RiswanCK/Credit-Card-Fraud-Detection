import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("cleaned_creditcard.csv")

X = df.drop("Class", axis=1)
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
    )

amount_scaler = StandardScaler()
time_scaler = StandardScaler()

amount_scaler.fit(X_train[["Amount"]])
time_scaler.fit(X_train[["Time"]])

joblib.dump(amount_scaler, "amount_scaler.pkl")
joblib.dump(time_scaler, "time_scaler.pkl")
joblib.dump(X.columns.tolist(), "feature_columns.pkl")

print("Preprocessing files saved successfully!")
print("Amount scaler saved.")
print("Time scaler saved.")
print("Feature columns saved.")