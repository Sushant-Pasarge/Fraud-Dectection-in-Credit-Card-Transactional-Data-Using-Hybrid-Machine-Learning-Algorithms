# train_knn_nb.py
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# -----------------------------
# 1. Load dataset
# -----------------------------
data = pd.read_csv("creditcard.csv")

# -----------------------------
# 2. Load the SAME scaler & pca as used in SVM/LR
# -----------------------------
scaler = joblib.load("scaler.jb")
pca = joblib.load("pca.jb")

# -----------------------------
# 3. Prepare features
# -----------------------------
X = data.drop("Class", axis=1)
y = data["Class"]

# Align features
X = X.reindex(columns=scaler.feature_names_in_, fill_value=0)

# Apply SAME scaler & pca
X_scaled = scaler.transform(X)
X_pca = pca.transform(X_scaled)

print(f"✅ PCA components from pca.jb: {X_pca.shape[1]}")

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X_pca, y, test_size=0.3, random_state=42, stratify=y
)

# -----------------------------
# 4. Train models
# -----------------------------
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

nb = GaussianNB()
nb.fit(X_train, y_train)

# -----------------------------
# 5. Evaluate
# -----------------------------
for name, model in [("KNN", knn), ("Naïve Bayes", nb)]:
    y_pred = model.predict(X_test)
    print(f"\n{name} Performance:")
    print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
    print(f"F1-score:  {f1_score(y_test, y_pred):.4f}")

# -----------------------------
# 6. Save models
# -----------------------------
joblib.dump(knn, "knn_model.jb")
joblib.dump(nb, "naive_bayes_model.jb")

print("🎉 KNN & Naïve Bayes retrained and saved with SAME PCA!")
