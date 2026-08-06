"""
DecodeLabs - Project 2: Data Classification Using AI
------------------------------------------------------
Goal: Build a basic classification model using a small dataset.

Pipeline followed (matches project requirements):
  1. Load and understand a dataset
  2. Split data into training and testing sets
  3. Apply a simple classification algorithm (KNN)
  4. Evaluate the model
"""

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# -----------------------------------------------------
# STEP 1: Load and understand the dataset
# -----------------------------------------------------
print("=" * 55)
print("STEP 1: Loading and Understanding the Dataset")
print("=" * 55)

iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["species"] = iris.target
df["species_name"] = df["species"].map(dict(enumerate(iris.target_names)))

print(f"\nDataset shape: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"Features: {list(iris.feature_names)}")
print(f"Classes (labels): {list(iris.target_names)}")
print("\nFirst 5 rows:")
print(df.head())
print("\nClass distribution:")
print(df["species_name"].value_counts())


# -----------------------------------------------------
# STEP 2: Split data into training and testing sets
# -----------------------------------------------------
print("\n" + "=" * 55)
print("STEP 2: Splitting Data (80% train / 20% test)")
print("=" * 55)

X = iris.data              # features
y = iris.target            # labels

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,      # 20% for testing
    random_state=42,    # reproducibility
    stratify=y          # keep class balance in both sets
)

print(f"Training samples: {X_train.shape[0]}")
print(f"Testing samples:  {X_test.shape[0]}")


# -----------------------------------------------------
# STEP 3: Apply a simple classification algorithm
# -----------------------------------------------------
print("\n" + "=" * 55)
print("STEP 3: Training the Classification Model (KNN)")
print("=" * 55)

model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)
print("Model trained successfully using K-Nearest Neighbors (k=3).")


# -----------------------------------------------------
# STEP 4: Evaluate the model on the test set
# -----------------------------------------------------
print("\n" + "=" * 55)
print("STEP 4: Evaluating the Model")
print("=" * 55)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print(f"\nAccuracy on test data: {acc * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# -----------------------------------------------------
# BONUS: Predict a brand-new, unseen flower sample
# -----------------------------------------------------
print("\n" + "=" * 55)
print("BONUS: Predicting a New Sample")
print("=" * 55)

new_sample = [[5.1, 3.5, 1.4, 0.2]]  # sepal_len, sepal_wid, petal_len, petal_wid
prediction = model.predict(new_sample)
print(f"New sample {new_sample[0]} -> Predicted species: {iris.target_names[prediction[0]]}")