import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

# Build CSV path safely (works on any system)
DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "diabetes.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "scaler.pkl")

# Check if dataset exists
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset not found at {DATA_PATH}. Place diabetes.csv inside the data/ folder."
    )

# Load dataset
df = pd.read_csv(DATA_PATH)

# Ensure 'Outcome' column exists
if "Outcome" not in df.columns:
    raise KeyError("Your diabetes.csv must include the column 'Outcome' as the target.")

# Split features and labels
X = df.drop(columns=["Outcome"])
y = df["Outcome"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Random Forest model
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train_scaled, y_train)

# Evaluate
y_pred = model.predict(X_test_scaled)
print("\n=========================")
print(" MODEL PERFORMANCE")
print("=========================")
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Save model and scaler
joblib.dump(model, MODEL_PATH)
joblib.dump(scaler, SCALER_PATH)

print("\n=========================")
print(f"Saved model -> {MODEL_PATH}")
print(f"Saved scaler -> {SCALER_PATH}")
print("=========================\n")
