import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURES_PATH = PROJECT_ROOT / "outputs" / "features.csv"
MODEL_PATH = PROJECT_ROOT / "outputs" / "models" / "logreg_model.joblib"

from joblib import dump

def train_ml_model(features_df):
    
    feature_cols = [
        "acc_magnitude_mean",
        "acc_magnitude_std",
        "acc_magnitude_var",
        "acc_magnitude_rms",
        "acc_magnitude_energy",
        "acc_magnitude_jerk_std",
        "gyro_magnitude_mean",
        "gyro_magnitude_std",
        "gyro_magnitude_energy",
        "gyro_magnitude_spectral_entropy"
    ]
    
    X = features_df[feature_cols]
    y = features_df["activity"]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    print(f"\nLogistic Regression accuracy (test): {acc:.3f}")

    print("\nConfusion matrix (vs. proxy labels):")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report (vs. proxy labels):")
    print(classification_report(y_test, y_pred))

    # Saving model 

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    dump(model, MODEL_PATH)
    print(f"Model saved to: {MODEL_PATH}")

    features_df["ml_pred"] = model.predict(X)
    
    return features_df, model




# ---------------------
# Main
# ---------------------

if __name__ == "__main__":
    features_df = pd.read_csv(FEATURES_PATH)
    features_df, model = train_ml_model(features_df)
    print("Training completed.")