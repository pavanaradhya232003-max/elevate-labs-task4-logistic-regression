print("Loading libraries... please wait 10-20 seconds (do not press Ctrl+C)...")

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Prevents GUI window freeze
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score, roc_auc_score, roc_curve

print("Libraries loaded! Training model...\n")

# 1. Load dataset & split
X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Standardize features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 3. Train Logistic Regression model
model = LogisticRegression()
model.fit(X_train, y_train)

# 4. Predict & Evaluate
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print(f"Precision: {precision_score(y_test, y_pred):.2f}")
print(f"Recall:    {recall_score(y_test, y_pred):.2f}")
print(f"ROC-AUC:   {roc_auc_score(y_test, y_prob):.2f}\n")

# 5. Threshold Tuning
for t in [0.3, 0.5, 0.7]:
    pred_t = (y_prob >= t).astype(int)
    print(f"Threshold {t} -> Precision: {precision_score(y_test, pred_t):.2f}, Recall: {recall_score(y_test, pred_t):.2f}")

# 6. Save ROC Curve & Sigmoid plot
fpr, tpr, _ = roc_curve(y_test, y_prob)
z = np.linspace(-10, 10, 100)

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_test, y_prob):.2f}")
plt.plot([0, 1], [0, 1], '--')
plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(z, 1 / (1 + np.exp(-z)))
plt.title("Sigmoid Function")
plt.xlabel("z")
plt.ylabel("Probability")

plt.tight_layout()
plt.savefig("results.png")
print("\nDone! Plot saved as 'results.png' in your task 4 folder.")