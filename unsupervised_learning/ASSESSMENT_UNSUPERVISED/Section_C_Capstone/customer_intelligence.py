
import numpy as np
import pandas as pd
import statistics

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

np.random.seed(42)

n = 200

order_value = np.random.uniform(100, 1500, n)
delivery_distance_km = np.random.uniform(1, 20, n)
restaurant_rating = np.random.uniform(1, 5, n)

risk_score = (
    delivery_distance_km * 2
    + (5 - restaurant_rating) * 5
    + np.random.normal(0, 8, n)
)

cancelled = np.zeros(n, dtype=int)
cancelled[np.argsort(risk_score)[-45:]] = 1

training_data = pd.DataFrame({
    "order_value": order_value,
    "delivery_distance_km": delivery_distance_km,
    "restaurant_rating": restaurant_rating,
    "cancelled": cancelled
})

X_train = training_data.drop("cancelled", axis=1)
y_train = training_data["cancelled"]

rf_model = RandomForestClassifier(
    random_state=42,
    n_estimators=100
)

rf_model.fit(X_train, y_train)

customer_data = pd.DataFrame({
    "monthly_orders": np.concatenate([
        np.random.normal(8, 2, 50),
        np.random.normal(20, 3, 50),
        np.random.normal(35, 4, 50)
    ]),
    "avg_spend": np.concatenate([
        np.random.normal(200, 30, 50),
        np.random.normal(500, 50, 50),
        np.random.normal(900, 70, 50)
    ]),
    "avg_rating": np.concatenate([
        np.random.normal(3.5, 0.3, 50),
        np.random.normal(4.2, 0.2, 50),
        np.random.normal(4.7, 0.15, 50)
    ])
})

customer_data["monthly_orders"] = (
    customer_data["monthly_orders"].round().clip(lower=1)
)

customer_data["avg_rating"] = customer_data["avg_rating"].clip(1, 5)

delivery_data = pd.DataFrame({
    "delivery_time": np.random.normal(35, 10, 150),
    "order_value": np.random.uniform(100, 1500, 150)
})

def statistical_summary():

    print("\nSTATISTICAL SUMMARY")
    print("=" * 45)

    columns = ["delivery_time", "order_value"]

    for column in columns:

        values = delivery_data[column].tolist()

        mean_value = statistics.mean(values)
        median_value = statistics.median(values)
        std_value = statistics.stdev(values)

        if mean_value > median_value:
            skew = "Right-Skewed"
        elif mean_value < median_value:
            skew = "Left-Skewed"
        else:
            skew = "Approximately Symmetrical"

        print(f"\nFeature: {column}")
        print(f"Mean: {mean_value:.2f}")
        print(f"Median: {median_value:.2f}")
        print(f"Standard Deviation: {std_value:.2f}")
        print(f"Skewness Direction: {skew}")

        if skew == "Right-Skewed":
            print("Interpretation: Extreme high values pull the mean upward.")
        elif skew == "Left-Skewed":
            print("Interpretation: Extreme low values pull the mean downward.")
        else:
            print("Interpretation: Mean and median are approximately equal.")

def predict_cancellation():

    print("\nPREDICT CANCELLATION RISK")
    print("=" * 45)

    try:

        order = float(input("Enter order value (100-1500): "))
        distance = float(input("Enter delivery distance in km (1-20): "))
        rating = float(input("Enter restaurant rating (1-5): "))

        if not 100 <= order <= 1500:
            raise ValueError("Order value must be between 100 and 1500.")

        if not 1 <= distance <= 20:
            raise ValueError("Delivery distance must be between 1 and 20 km.")

        if not 1 <= rating <= 5:
            raise ValueError("Restaurant rating must be between 1 and 5.")

        new_order = pd.DataFrame({
            "order_value": [order],
            "delivery_distance_km": [distance],
            "restaurant_rating": [rating]
        })

        prediction = rf_model.predict(new_order)
        probability = rf_model.predict_proba(new_order)[0][1]

        if prediction[0] == 1:
            print("\nResult: High Cancellation Risk")
        else:
            print("\nResult: Low Cancellation Risk")

        print(f"Cancellation Probability: {probability * 100:.2f}%")

    except ValueError as error:
        print("\nInvalid Input:", error)

def customer_segmentation():

    print("\nCUSTOMER SEGMENTATION")
    print("=" * 45)

    scaler = StandardScaler()

    scaled_data = scaler.fit_transform(customer_data)

    model = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    )

    customer_data["cluster"] = model.fit_predict(scaled_data)

    print("\nNumber of Customers in Each Cluster:")

    counts = customer_data["cluster"].value_counts().sort_index()

    for cluster, count in counts.items():
        print(f"Cluster {cluster}: {count} customers")

    centroids = scaler.inverse_transform(model.cluster_centers_)

    centroid_df = pd.DataFrame(
        centroids,
        columns=["monthly_orders", "avg_spend", "avg_rating"]
    )

    print("\nCluster Centroids:")
    print(centroid_df.round(2).to_string(index=True))

def main():

    while True:

        print("\n")
        print("=" * 50)
        print(" FOOD DELIVERY CUSTOMER INTELLIGENCE SYSTEM ")
        print("=" * 50)

        print("1. View Statistical Summary")
        print("2. Predict Cancellation Risk for a New Order")
        print("3. Run Customer Segmentation")
        print("4. Exit")

        choice = input("\nEnter your choice (1-4): ").strip()

        if choice == "1":
            statistical_summary()

        elif choice == "2":
            predict_cancellation()

        elif choice == "3":
            customer_segmentation()

        elif choice == "4":
            print("\nThank you for using the system!")
            break

        else:
            print("\nInvalid choice! Please enter a number between 1 and 4.")

if __name__ == "__main__":
    main()
