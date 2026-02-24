# ==============================
# Cost of Living - Clustering
# ==============================

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # Disable GUI

import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ------------------------------
# Paths
# ------------------------------
df = pd.read_csv("cost_of_living.csv")
OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------------------
# Load dataset
# ------------------------------
df = pd.read_csv("cost_of_living.csv")

# ------------------------------
# Feature selection
# ------------------------------
features = [
    "Cost of Living Index",
    "Rent Index",
    "Groceries Index",
    "Restaurant Price Index",
    "Local Purchasing Power Index"
]

X = df[features]

# ------------------------------
# Feature scaling
# ------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ------------------------------
# K-Means clustering
# ------------------------------
kmeans = KMeans(n_clusters=3, random_state=42)
df["Cluster"] = kmeans.fit_predict(X_scaled)

# ------------------------------
# Save clustered dataset
# ------------------------------
df.to_csv(os.path.join(OUTPUT_DIR, "clustered_output.csv"), index=False)

# ------------------------------
# Cluster visualization
# ------------------------------
plt.figure(figsize=(6, 4))
plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=df["Cluster"]
)

plt.xlabel("Cost of Living Index (scaled)")
plt.ylabel("Rent Index (scaled)")
plt.title("K-Means Clustering of Countries")

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "clustering_plot.png"))
plt.close()

print("✅ Clustering completed.")
print("📁 Results saved in 'outputs/' folder.")
