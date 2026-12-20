# ==============================
#  IMPORTING THE IMPORTANT LIBRARIES
# ==============================

import joblib
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score
)


# ==========================================
# STEP 1: LOAD PROCESSED DATA
# ==========================================

project_folder = Path(__file__).resolve().parent
data_path = project_folder / "processed_data.pkl"

if not data_path.exists():
    raise FileNotFoundError(
        "processed_data.pkl was not found. "
        "Please run  data_preprocessing.py first."
    )

data = joblib.load(data_path)

x_train = data["X_train"]
y_train = data["y_train"]

x_val = data["X_val"]
y_val = data["y_val"]

x_test = data["X_test"]
y_test = data["y_test"]

print("Processed data loaded successfully!")

print("Training Shape:", x_train.shape)
print("Validation Shape:", x_val.shape)
print("Testing Shape:", x_test.shape)


# ==========================================
# STEP 2: TRAIN LOGISTIC REGRESSION MODEL
# ==========================================

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model.fit(x_train, y_train)

print("\nModel Training Completed Successfully!")


# ==========================================
# STEP 3: VALIDATION PREDICTIONS
# ==========================================

y_val_prob = model.predict_proba(x_val)[:, 1]

precision, recall, thresholds = precision_recall_curve(
    y_val,
    y_val_prob
)

# Select threshold with the highest validation F1-score

f1_scores = (
    2 * precision[:-1] * recall[:-1]
    / (precision[:-1] + recall[:-1] + 1e-10)
)

best_index = np.argmax(f1_scores)
best_threshold = thresholds[best_index]

print("\nBest Validation Threshold:", best_threshold)
print("Best Validation F1 Score:", f1_scores[best_index])


# ==========================================
# STEP 4: VALIDATION EVALUATION
# ==========================================

y_val_pred = (y_val_prob >= best_threshold).astype(int)

print("\nVALIDATION RESULTS")

print("Accuracy:", accuracy_score(y_val, y_val_pred))
print("Precision:", precision_score(y_val, y_val_pred, zero_division=0))
print("Recall:", recall_score(y_val, y_val_pred, zero_division=0))
print("F1 Score:", f1_score(y_val, y_val_pred, zero_division=0))
print("ROC-AUC:", roc_auc_score(y_val, y_val_prob))

print("\nValidation Classification Report:")
print(classification_report(y_val, y_val_pred, zero_division=0))


# ==========================================
# STEP 5: FINAL TEST EVALUATION
# ==========================================

y_test_prob = model.predict_proba(x_test)[:, 1]

y_test_pred = (
    y_test_prob >= best_threshold
).astype(int)

print("\nFINAL TEST RESULTS")

print("Accuracy:", accuracy_score(y_test, y_test_pred))
print("Precision:", precision_score(y_test, y_test_pred, zero_division=0))
print("Recall:", recall_score(y_test, y_test_pred, zero_division=0))
print("F1 Score:", f1_score(y_test, y_test_pred, zero_division=0))
print("ROC-AUC:", roc_auc_score(y_test, y_test_prob))
print(
    "Average Precision:",
    average_precision_score(y_test, y_test_prob)
)

print("\nFinal Test Classification Report:")
print(classification_report(y_test, y_test_pred, zero_division=0))


# ==========================================
# STEP 6: CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(y_test, y_test_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Genuine", "Fraud"]
)

display.plot(cmap="Blues")
plt.title("Credit Card Fraud Detection - Confusion Matrix")
plt.show()


# ==========================================
# STEP 7: PRECISION-RECALL CURVE
# ==========================================

test_precision, test_recall, _ = precision_recall_curve(
    y_test,
    y_test_prob
)

plt.figure(figsize=(8, 6))

plt.plot(test_recall, test_precision)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve - Test Data")

plt.grid()
plt.show()


# ==========================================
# STEP 8: SAVE TRAINED MODEL
# ==========================================

model_path = project_folder / "fraud_detection_model.pkl"

joblib.dump(
    {
        "model": model,
        "threshold": float(best_threshold),
        "scaler": data["scaler"]
    },
    model_path
)

print("\nTrained Model Saved Successfully!")
print("Model Path:", model_path)

print("\nMODEL TRAINING AND EVALUATION COMPLETED!")
