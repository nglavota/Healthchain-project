import pandas as pd
from pathlib import Path
from joblib import load

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURES_PATH = PROJECT_ROOT / "outputs" / "features.csv"
MODEL_PATH = PROJECT_ROOT / "outputs" / "models" / "logreg_model.joblib"

DATA_PATH = PROJECT_ROOT / "data" / "healthchain_sensor_data.parquet"

OUTPUT_PATH = PROJECT_ROOT / "outputs" / "predictions" / "healthchain_sensor_data_labeled.csv"




WINDOW_SIZE = 52
STEP = 26




# ---------------------
# Main
# ---------------------

def main():
    features_df = pd.read_csv(FEATURES_PATH)
    model = load(MODEL_PATH)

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

    features_df["activity_label"] = model.predict(features_df[feature_cols])

    # Loading original dataset

    data_df = pd.read_parquet(DATA_PATH)

    # creating empty activity column
    data_df["activity"] = None

    # per-window output + joining to original dataset

    for i, row in features_df.iterrows():

        start = i * STEP
        end = start + WINDOW_SIZE

        label = row["activity_label"]

        data_df.loc[start:end, "activity"] = label


    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    data_df.to_csv(OUTPUT_PATH, index=False)

    print(f"Labeled dataset saved to: {OUTPUT_PATH}")




if __name__ == "__main__":
    main()