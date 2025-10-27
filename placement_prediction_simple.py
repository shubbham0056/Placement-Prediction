# Placement Prediction - Simplified (Random Forest)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib

print("✅ Libraries imported successfully!")

# Load dataset
df = pd.read_csv("Placement_Data_Full_Class.csv")
print("✅ Dataset loaded successfully!")
print("Shape:", df.shape)

# Clean and encode
df.drop(["sl_no", "salary"], axis=1, inplace=True, errors="ignore")
le = LabelEncoder()
for col in df.select_dtypes("object").columns:
    df[col] = le.fit_transform(df[col])

print("✅ Data cleaned and encoded!")

# Split data
X = df.drop("status", axis=1)
y = df["status"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print("✅ Data split complete!")

# Train Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
print("✅ Model trained successfully!")

# Evaluate model
y_pred = model.predict(X_test)
print("📈 Accuracy:", round(accuracy_score(y_test, y_pred), 3))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Confusion matrix
plt.figure(figsize=(5, 4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, cmap="Greens", fmt="d")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# Save model
joblib.dump(model, "placement_model_simple.joblib")
print("💾 Model saved as placement_model_simple.joblib")
