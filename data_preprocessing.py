# Fist upon all we pre process the data for better understanding.

import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE



# STEP 1: LOAD DATASET
# ==========================================

project_folder = Path(__file__).resolve().parent

dataset_files = list(project_folder.rglob("creditcard.csv"))

if not dataset_files:
    csv_files = list(project_folder.rglob("*.csv"))

    if len(csv_files) == 1:
        dataset_path = csv_files[0]
    else:
        raise FileNotFoundError(
            "creditcard.csv nahi mila. "
            "Dataset file ka naam creditcard.csv rakho "
            "aur project folder mein rakho."
        )
else:
    dataset_path = dataset_files[0]

df = pd.read_csv(dataset_path)

print("Dataset loaded successfully!")
print("Original Dataset Shape:", df.shape)



# STEP 2: REMOVE DUPLICATES
# ==========================================

print("\nDuplicate Records:", df.duplicated().sum())

df = df.drop_duplicates()

print("Dataset Shape After Removing Duplicates:", df.shape)



# STEP 3: SEPARATE FEATURES AND TARGET
# ==========================================

X = df.drop("Class", axis=1)
y = df["Class"]

print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)

print("\nOriginal Class Distribution:")
print(y.value_counts())



# STEP 4: TRAIN, VALIDATION, TEST SPLIT
# ==========================================

# First: Separate 15% testing data

x_temp, x_test, y_temp, y_test = train_test_split(
    X,
    y,
    test_size=0.15,
    random_state=42,
    stratify=y
)

# Second: Separate 15% validation data
# Remaining data: 70% training

x_train, x_val, y_train, y_val = train_test_split(
    x_temp,
    y_temp,
    test_size=0.1764706,
    random_state=42,
    stratify=y_temp
)

print("\nData Split Completed!")

print("Training Shape:", x_train.shape)
print("Validation Shape:", x_val.shape)
print("Testing Shape:", x_test.shape)

print("\nTraining Class Distribution Before SMOTE:")
print(y_train.value_counts())



# STEP 5: FEATURE SCALING
# ==========================================

scaler = StandardScaler()

# Fit scaler only on training data

x_train = x_train.copy()
x_val = x_val.copy()
x_test = x_test.copy()

columns_to_scale = ["Time", "Amount"]

x_train[columns_to_scale] = scaler.fit_transform(
    x_train[columns_to_scale]
)

x_val[columns_to_scale] = scaler.transform(
    x_val[columns_to_scale]
)

x_test[columns_to_scale] = scaler.transform(
    x_test[columns_to_scale]
)

print("\nFeature Scaling Completed!")



# STEP 6: APPLY SMOTE
# ==========================================

smote = SMOTE(
    random_state=42,
    k_neighbors=5
)

x_train_resampled, y_train_resampled = smote.fit_resample(
    x_train,
    y_train
)

print("\nSMOTE Applied Successfully!")

print("Resampled Training Shape:", x_train_resampled.shape)

print("\nTraining Class Distribution After SMOTE:")
print(pd.Series(y_train_resampled).value_counts())



# STEP 7: SAVE PROCESSED DATA
# ==========================================

processed_data = {
    "X_train": x_train_resampled,
    "y_train": y_train_resampled,
    "X_val": x_val,
    "y_val": y_val,
    "X_test": x_test,
    "y_test": y_test,
    "scaler": scaler
}

joblib.dump(processed_data, "processed_data.pkl")

print("\nProcessed data saved successfully!")

print("\nFinal Data Shapes:")
print("Training:", x_train_resampled.shape)
print("Validation:", x_val.shape)
print("Testing:", x_test.shape)

print("\nDATA PREPROCESSING COMPLETED SUCCESSFULLY!")
