
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

np.random.seed(42)

group1 = np.column_stack([
    np.random.normal(8, 2, 60),
    np.random.normal(200, 40, 60),
    np.random.normal(3.5, 0.4, 60)
])

group2 = np.column_stack([
    np.random.normal(20, 3, 60),
    np.random.normal(500, 60, 60),
    np.random.normal(4.2, 0.3, 60)
])

group3 = np.column_stack([
    np.random.normal(35, 4, 60),
    np.random.normal(900, 80, 60),
    np.random.normal(4.7, 0.2, 60)
])

data = np.vstack([group1, group2, group3])

data[:, 2] = np.clip(data[:, 2], 1, 5)

df = pd.DataFrame(
    data,
    columns=[
        "monthly_orders",
        "avg_order_value",
        "avg_delivery_rating"
    ]
)

df["monthly_orders"] = df["monthly_orders"].round().astype(int)

print("Customer Dataset:")
print(df.head())

print("\nDataset Shape:", df.shape)

scaler = StandardScaler()

scaled_data = scaler.fit_transform(df)

inertia_values = []

k_values = range(2, 10)

for k in k_values:
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    model.fit(scaled_data)

    inertia_values.append(model.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(
    list(k_values),
    inertia_values,
    marker="o"
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method for Optimal K")
plt.xticks(list(k_values))
plt.grid(True)
plt.show()

optimal_k = 3

final_model = KMeans(
    n_clusters=optimal_k,
    random_state=42,
    n_init=10
)

df["cluster"] = final_model.fit_predict(scaled_data)

print("\nCluster Assignments:")
print(df.head(10))

print("\nNumber of Customers in Each Cluster:")
print(df["cluster"].value_counts().sort_index())

pca = PCA(n_components=2)

pca_data = pca.fit_transform(scaled_data)

df["PC1"] = pca_data[:, 0]
df["PC2"] = pca_data[:, 1]

plt.figure(figsize=(9, 6))

for cluster in sorted(df["cluster"].unique()):
    cluster_data = df[df["cluster"] == cluster]

    plt.scatter(
        cluster_data["PC1"],
        cluster_data["PC2"],
        label=f"Cluster {cluster}"
    )

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Customer Segmentation using K-Means and PCA")
plt.legend()
plt.grid(True)
plt.show()

print("\nExplained Variance Ratio:")
print(pca.explained_variance_ratio_)

print("\nTotal Explained Variance:")
print(pca.explained_variance_ratio_.sum())
