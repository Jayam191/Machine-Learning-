
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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

inertia_values = []

for k in range(2, 10):
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    model.fit(df)

    inertia_values.append(model.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(range(2, 10), inertia_values, marker="o")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.grid(True)
plt.show()

optimal_k = 3

final_model = KMeans(
    n_clusters=optimal_k,
    random_state=42,
    n_init=10
)

df["cluster"] = final_model.fit_predict(
    df[["monthly_orders", "avg_spend", "avg_rating"]]
)

print("\nCluster Counts:")
print(df["cluster"].value_counts().sort_index())

print("\nCluster Centroids:")
centroids = final_model.cluster_centers_

centroid_df = pd.DataFrame(
    centroids,
    columns=["monthly_orders", "avg_spend", "avg_rating"]
)

print(centroid_df.round(2))

pca = PCA(n_components=2)

pca_data = pca.fit_transform(
    df[["monthly_orders", "avg_spend", "avg_rating"]]
)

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
