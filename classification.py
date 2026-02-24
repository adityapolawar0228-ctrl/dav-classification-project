# ==============================
# Cost of Living - Classification
# ==============================

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # Disable GUI

import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# ------------------------------
# Paths
# ------------------------------
DATA_FILE = "Cost_of_Living_Index_by_Country_2024(in).csv"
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

# ------------------------------
# Label creation
# ------------------------------
def cost_label(value):
    if value < 40:
        return "Low"
    elif value < 70:
        return "Medium"
    else:
        return "High"

df["Cost_Category"] = df["Cost of Living Index"].apply(cost_label)

# ------------------------------
# Train-test split
# ------------------------------
X = df[features]
y = df["Cost_Category"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ------------------------------
# Model training
# ------------------------------
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# ------------------------------
# Predictions
# ------------------------------
y_pred = model.predict(X_test)

# ------------------------------
# Save classification report
# ------------------------------
report = classification_report(y_test, y_pred)

with open(os.path.join(OUTPUT_DIR, "classification_report.txt"), "w") as f:
    f.write(report)

# ------------------------------
# Save classified dataset
# ------------------------------
df.to_csv(os.path.join(OUTPUT_DIR, "classified_output.csv"), index=False)

# ------------------------------
# Confusion Matrix
# ------------------------------
from sklearn.metrics import ConfusionMatrixDisplay

labels = ["Low", "Medium", "High"]

disp = ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    display_labels=labels,
    cmap="Blues"
)

disp.ax_.set_title("Confusion Matrix - Random Forest")

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"))
plt.close()


print("✅ Classification completed.")
print("📁 Results saved in 'outputs/' folder.")
