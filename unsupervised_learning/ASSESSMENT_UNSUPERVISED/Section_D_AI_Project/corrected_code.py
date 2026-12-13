
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

np.random.seed(42)

n = 180

data = {
    "monthly_orders": np.random.randint(1, 40, n),
    "avg_spend": np.random.uniform(100, 1500, n),
    "avg_rating": np.random.uniform(1, 5, n)
}

df = pd.DataFrame(data)

print("Customer Dataset:")
print(df.head())

print("\nDataset Shape:", df.shape)

features = [
    "monthly_orders",
    "avg_spend",
    "avg_rating"
]

scaler = StandardScaler()

scaled_data = scaler.fit_transform(df[features])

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
plt.title("Elbow Method")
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

print("\nCluster Counts:")
print(df["cluster"].value_counts().sort_index())

centroids = scaler.inverse_transform(
    final_model.cluster_centers_
)

centroid_df = pd.DataFrame(
    centroids,
    columns=features
)

print("\nCluster Centroids:")
print(centroid_df.round(2))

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
