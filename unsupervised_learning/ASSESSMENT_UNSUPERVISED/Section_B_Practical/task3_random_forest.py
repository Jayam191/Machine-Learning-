
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

np.random.seed(42)

n = 200

order_value = np.random.uniform(100, 1500, n)
delivery_distance_km = np.random.uniform(1, 20, n)
hour_of_day = np.random.randint(0, 24, n)
restaurant_rating = np.random.uniform(1, 5, n)

risk_score = (
    delivery_distance_km * 2
    + (5 - restaurant_rating) * 5
    + np.where((hour_of_day >= 21) | (hour_of_day <= 5), 8, 0)
    + np.random.normal(0, 8, n)
)

cancelled = np.zeros(n, dtype=int)

high_risk_indices = np.argsort(risk_score)[-45:]
cancelled[high_risk_indices] = 1

data = {
    "order_value": order_value,
    "delivery_distance_km": delivery_distance_km,
    "hour_of_day": hour_of_day,
    "restaurant_rating": restaurant_rating,
    "cancelled": cancelled
}

df = pd.DataFrame(data)

print("Original Dataset:")
print(df.head())

print("\nTarget Distribution:")
print(df["cancelled"].value_counts())

print("\nCancellation Percentage:")
print(df["cancelled"].value_counts(normalize=True) * 100)

X = df.drop("cancelled", axis=1)
y = df["cancelled"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

model = RandomForestClassifier(
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Not Cancelled", "Cancelled"]
    )
)

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

tn, fp, fn, tp = cm.ravel()

print("\nConfusion Matrix:")
print("                 Predicted")
print("                 0       1")
print(f"Actual 0       {tn:4d}    {fp:4d}")
print(f"Actual 1       {fn:4d}    {tp:4d}")

print("\nConfusion Matrix Values:")
print("True Negative (TN):", tn)
print("False Positive (FP):", fp)
print("False Negative (FN):", fn)
print("True Positive (TP):", tp)
