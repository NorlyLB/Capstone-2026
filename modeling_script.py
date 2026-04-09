
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

# Assuming 'df_pca' (PCA transformed DataFrame) is available from previous steps
# If running this script standalone, you would need to load your data and perform preprocessing/PCA first.

# --- K-Means Clustering ---
print("### Running K-Means Clustering ###")

X = df_pca.drop(columns=['KMeans_Cluster', 'DBSCAN_Cluster'], errors='ignore') # Ensure previous cluster columns are removed if present

# Elbow Method
wcss = []  # Within-Cluster Sum of Squares
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(10, 6))
plt.plot(range(1, 11), wcss, marker='o', linestyle='--')
plt.title('Elbow Method For Optimal K')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('WCSS')
plt.xticks(np.arange(1, 11, 1))
plt.grid(True)
plt.show()

# Silhouette Score Method
silhouette_scores = []
for i in range(2, 11):  # Silhouette score is not defined for k=1
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(X)
    score = silhouette_score(X, kmeans.labels_)
    silhouette_scores.append(score)
    print(f'K-Means: Silhouette Score for K={i}: {score:.2f}')

plt.figure(figsize=(10, 6))
plt.plot(range(2, 11), silhouette_scores, marker='o', linestyle='--')
plt.title('Silhouette Score For Optimal K')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Silhouette Score')
plt.xticks(np.arange(2, 11, 1))
plt.grid(True)
plt.show()

# Based on the plots and scores, the optimal K is often chosen from here
# For the purpose of this script, let's assume optimal_k is determined externally or by observation.
# For example, if K=2 had the highest score or clear elbow:
optimal_k = 2 # This should be determined by visual inspection and domain knowledge
print(f"
Selected Optimal K for K-Means: {optimal_k}")

# Train K-Means with the optimal K
kmeans_model = KMeans(n_clusters=optimal_k, init='k-means++', random_state=42, n_init=10)
kmeans_labels = kmeans_model.fit_predict(X)

# Add cluster labels to the PCA DataFrame for visualization
df_pca['KMeans_Cluster'] = kmeans_labels

# Visualize the K-Means clusters
plt.figure(figsize=(12, 8))
sns.scatterplot(x='PC_1', y='PC_2', hue='KMeans_Cluster', data=df_pca, palette='viridis', s=100, alpha=0.7)
plt.title(f'K-Means Clustering (K={optimal_k}) on PCA Components')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.legend(title='Cluster')
plt.grid(True)
plt.show()

print("First 5 rows of PCA data with K-Means cluster assignments:")
display(df_pca.head())

# --- DBSCAN Clustering ---
print("
### Running DBSCAN Clustering ###")

# For finding optimal eps, let's use k=2*n_dimensions as a common heuristic for min_samples
min_samples = 2 * X.shape[1]  # Using 2 * number of features as a common heuristic
print(f"Using min_samples = {min_samples} (2 * number of PCA components)")

neighbors = NearestNeighbors(n_neighbors=min_samples)
neighbors_fit = neighbors.fit(X)
distances, indices = neighbors_fit.kneighbors(X)

distances = np.sort(distances[:, min_samples - 1], axis=0)

plt.figure(figsize=(12, 6))
plt.plot(distances)
plt.title(f'K-Distance Graph for DBSCAN (k={min_samples})')
plt.xlabel('Data points sorted by distance')
plt.ylabel(f'{min_samples}-th Nearest Neighbor Distance')
plt.grid(True)
plt.show()

print("
--- Interpreting the K-Distance Graph ---")
print("Look for the 'elbow' or 'knee' in the curve to determine an appropriate `eps` value.")
print("Points above this elbow are often considered outliers.")

# Based on visual inspection, let's select an initial eps.
# From visual inspection of the K-distance graph, the elbow appeared around 2.5 in the notebook output.
optimal_eps = 2.5
print(f"
Selected initial eps: {optimal_eps}")

print("
Now, we'll run DBSCAN with this initial eps and min_samples and evaluate the number of clusters and noise points.")

# Train DBSCAN with the determined parameters
dbscan_model = DBSCAN(eps=optimal_eps, min_samples=min_samples)
dbscan_labels = dbscan_model.fit_predict(X)

# Add cluster labels to the PCA DataFrame for visualization
df_pca['DBSCAN_Cluster'] = dbscan_labels

# Number of clusters in labels, ignoring noise if present.
n_clusters_ = len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)
n_noise_ = list(dbscan_labels).count(-1)

print(f'Estimated number of clusters: {n_clusters_}')
print(f'Estimated number of noise points: {n_noise_}')

# Visualize the DBSCAN clusters
plt.figure(figsize=(12, 8))
sns.scatterplot(x='PC_1', y='PC_2', hue='DBSCAN_Cluster', data=df_pca, palette='viridis', s=100, alpha=0.7)
plt.title(f'DBSCAN Clustering (eps={optimal_eps}, min_samples={min_samples}) on PCA Components')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.legend(title='Cluster')
plt.grid(True)
plt.show()

print("First 5 rows of PCA data with DBSCAN cluster assignments:")
display(df_pca.head())
