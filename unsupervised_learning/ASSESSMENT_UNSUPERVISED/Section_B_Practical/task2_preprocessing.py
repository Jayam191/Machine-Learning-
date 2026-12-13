
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

data = {
    "order_id": [
        101, 102, 103, 104, 105, 106,
        107, 108, 109, 110, 111, 112
    ],
    "restaurant_rating": [
        4.5, 4.2, None, 3.8, 4.7, None,
        4.1, 3.5, 4.8, 4.3, 3.9, 4.6
    ],
    "payment_method": [
        "Cash", "Card", "Wallet", "Cash",
        "Card", "Wallet", "Cash", "Card",
        "Wallet", "Cash", "Card", "Wallet"
    ],
    "cuisine_type": [
        "Indian", "Chinese", "Italian", "Fast Food",
        "Indian", "Chinese", "Italian", "Fast Food",
        "Indian", "Chinese", "Italian", "Fast Food"
    ],
    "order_value": [
        250.0, 450.0, 300.0, 150.0,
        600.0, 350.0, 500.0, 200.0,
        700.0, 400.0, 550.0, 320.0
    ]
}

df = pd.DataFrame(data)

print("Original Dataset:")
print(df)

rating_mean = df["restaurant_rating"].mean()

df["restaurant_rating"] = df["restaurant_rating"].fillna(
    rating_mean
)

print("\nMissing Values After Imputation:")
print(df.isnull().sum())

df = pd.get_dummies(
    df,
    columns=["payment_method", "cuisine_type"],
    dtype=int
)

print("\nAfter One-Hot Encoding:")
print(df)

scaler = MinMaxScaler()

numeric_columns = [
    "restaurant_rating",
    "order_value"
]

df[numeric_columns] = scaler.fit_transform(
    df[numeric_columns]
)

print("\nFinal Preprocessed Dataset:")
print(df.to_string(index=False))

print("\nFinal Dataset Shape:", df.shape)

print("\nFinal Missing Values:")
print(df.isnull().sum())
