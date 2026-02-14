import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv("dataset.csv")

# Separate fraud & non-fraud
frauds = data[data["Class"] == 1]
non_frauds = data[data["Class"] == 0].sample(n=5000, random_state=42)  # sample 5k normal

# Create smaller balanced dataset
data_small = pd.concat([frauds, non_frauds]).sample(frac=1, random_state=42)  # shuffle
X = data_small.drop("Class", axis=1)
y = data_small["Class"]

# Train-Test split (70-30)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# PCA (reduce to 28 features as in paper)
pca = PCA(n_components=28)
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

# Train Logistic Regression
print("🔹 Training Logistic Regression...")
lr_model = LogisticRegression(max_iter=1000, class_weight="balanced")
lr_model.fit(X_train_pca, y_train)

# Train SVM
print("🔹 Training SVM...")
svm_model = SVC(kernel="rbf", probability=True, class_weight="balanced")
svm_model.fit(X_train_pca, y_train)

# -------------------------
# Evaluation Function
# -------------------------
def evaluate_model(name, y_true, y_pred):
    print(f"\n📊 {name} Performance:")
    print(f"Accuracy:  {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision: {precision_score(y_true, y_pred):.4f}")
    print(f"Recall:    {recall_score(y_true, y_pred):.4f}")
    print(f"F1-score:  {f1_score(y_true, y_pred):.4f}")
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_true, y_pred)
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))

    # Plot Confusion Matrix
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap="Blues", xticklabels=["Normal", "Fraud"], yticklabels=["Normal", "Fraud"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"{name} - Confusion Matrix")
    plt.show()

# -------------------------
# Evaluate Logistic Regression
# -------------------------
lr_pred = lr_model.predict(X_test_pca)
evaluate_model("Logistic Regression", y_test, lr_pred)

# -------------------------
# Evaluate SVM
# -------------------------
svm_pred = svm_model.predict(X_test_pca)
evaluate_model("SVM", y_test, svm_pred)

# -------------------------
# Evaluate Hybrid Voting
# -------------------------
hybrid_pred = []
for i in range(len(lr_pred)):
    votes = [lr_pred[i], svm_pred[i]]
    hybrid_pred.append(1 if sum(votes) >= 1 else 0)

evaluate_model("Hybrid Model (SVM + LR)", y_test, hybrid_pred)

# -------------------------
# Save models & preprocessing
# -------------------------
joblib.dump(lr_model, "logistic_model.jb")
joblib.dump(svm_model, "svm_model.jb")
joblib.dump(scaler, "scaler.jb")
joblib.dump(pca, "pca.jb")

print("\n🎉 Models trained, evaluated & saved successfully!")


 