import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from scipy.signal import welch
from scipy.stats import entropy
import matplotlib.pyplot as plt

### TASK 2: Activity classification + Python code + CSV output

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "healthchain_sensor_data.parquet"


## 1) Preprocessing

# Sorting and handling duplicates according to the strategy defined in Task 1

def load_and_preprocess():
    print("Loading data...")
    df = pd.read_parquet(DATA_PATH)
    print(f"Loaded {len(df)} rows and {df.shape[1]} columns.")

    # 1. Sorting by sensor_id, datetime, timestamp_ms
    df = df.sort_values(["sensor_id", "datetime", "timestamp_ms"])

    # 2. Duplicate aggregation using mean
    df = df.groupby(["sensor_id", "datetime", "timestamp_ms"], as_index=False).mean(numeric_only=True)
    print(f"After sorting and duplicate aggregation using mean: {len(df)} rows and {df.shape[1]} columns.")
    return df


# Normalization per senzor

def normalize_per_sensor(df):
    sensor_cols = ["AccX", "AccY", "AccZ",
                   "GyroX", "GyroY", "GyroZ",
                   "MagnX", "MagnY", "MagnZ"]

    df_norm_list = []

    for sensor_id, df_sensor in df.groupby("sensor_id"):
        df_sensor = df_sensor.copy()
        scaler = StandardScaler()
        df_sensor.loc[:, sensor_cols] = scaler.fit_transform(df_sensor[sensor_cols])
        df_norm_list.append(df_sensor)

    df_normalized = pd.concat(df_norm_list, ignore_index=True)
    return df_normalized


## 2) Windowing

def create_windows(df, window_size=52, overlap=0.5):
    windowed_list = []

    for sensor_id, sensor_data in df.groupby("sensor_id"):
        n_samples = len(sensor_data)
        step = int(window_size * (1 - overlap))
        window_id = 0

        for start in range(0, n_samples - window_size + 1, step):
            end = start + window_size
            window = sensor_data.iloc[start:end].copy()
            window["window_id"] = f"{sensor_id}_{window_id}"
            windowed_list.append(window)
            window_id += 1

    windows_df = pd.concat(windowed_list, ignore_index=True)
    print(f"Windowing completed: {len(windows_df['window_id'].unique())} windows created.")
    return windows_df


## 3) Feature engineering

# acc_magnitude, gyro_magnitude

def compute_magnitude(df):
    df['acc_magnitude'] = np.sqrt(df['AccX']**2 + df['AccY']**2 + df['AccZ']**2)
    df['gyro_magnitude'] = np.sqrt(df['GyroX']**2 + df['GyroY']**2 + df['GyroZ']**2)
    return df


def compute_window_features_full(windows_df, fs=52):
    feature_list = []

    for window_id, df_win in windows_df.groupby("window_id"):
        features = {}
        features["window_id"] = window_id
        features["sensor_id"] = df_win["sensor_id"].iloc[0]

        for col in ["acc_magnitude", "gyro_magnitude"]:
            data = df_win[col].values

            # mean, std, variance, RMS, energy
            features[f"{col}_mean"] = data.mean()
            features[f"{col}_std"] = data.std()
            features[f"{col}_var"] = data.var()
            features[f"{col}_rms"] = np.sqrt(np.mean(data**2))
            features[f"{col}_energy"] = np.sum(data**2)

            # Jerk
            jerk = np.diff(data)
            features[f"{col}_jerk_mean"] = jerk.mean()
            features[f"{col}_jerk_std"] = jerk.std()

            # PSD i dominant frequency
            if np.std(data) > 0:
                f, Pxx = welch(data, fs=fs, nperseg=len(data))
                features[f"{col}_dominant_freq"] = f[np.argmax(Pxx)]

                Pxx_sum = np.sum(Pxx)
                if Pxx_sum > 0:
                    Pxx_norm = Pxx / Pxx_sum
                    features[f"{col}_spectral_entropy"] = entropy(Pxx_norm)
                else:
                    features[f"{col}_spectral_entropy"] = 0.0
            else:
                features[f"{col}_dominant_freq"] = 0.0
                features[f"{col}_spectral_entropy"] = 0.0

        # Zero-crossing rate on GyroY
        gyro_y = df_win["GyroY"].values
        zero_crossings = ((gyro_y[:-1] * gyro_y[1:]) < 0).sum()
        features["gyroY_zero_crossing_rate"] = zero_crossings / len(gyro_y)

        feature_list.append(features)

    features_df = pd.DataFrame(feature_list)
    print(f"Window features computed: {len(features_df)} windows processed.")
    return features_df


## 4) A1 - Heuristic labeling + supervised model

def create_proxy_labels(features_df):
    threshold = features_df["acc_magnitude_var"].median()
    
    features_df["activity"] = (
        features_df["acc_magnitude_var"] > threshold
    ).astype(int)
    
    print(f"Proxy labeling completed using threshold (median): {threshold:.3f}")
    print(features_df["activity"].value_counts())
    
    return features_df, threshold




def plot_window_example(windows_df, window_id, output_dir):
    df_win = windows_df[windows_df["window_id"] == window_id]
    if df_win.empty:
        print(f"Window {window_id} not found!")
        return
    
    plt.figure(figsize=(12,5))
    plt.plot(df_win["timestamp_ms"], df_win["acc_magnitude"], label="Acc Magnitude", color='blue')
    plt.plot(df_win["timestamp_ms"], df_win["gyro_magnitude"], label="Gyro Magnitude", color='orange')
    plt.xlabel("Timestamp (ms)")
    plt.ylabel("Magnitude")
    plt.title(f"Sensor {df_win['sensor_id'].iloc[0]} - Window {window_id}")
    plt.legend()
    plt.grid(True)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / f"window_{window_id}_example.png")
    plt.close()




# ---------------------
# Main
# ---------------------

if __name__ == "__main__":
    df = load_and_preprocess()
    df = normalize_per_sensor(df)
    windows_df = create_windows(df)
    windows_df = compute_magnitude(windows_df)
    features_df = compute_window_features_full(windows_df)
    features_df, threshold = create_proxy_labels(features_df)

    PLOT_DIR = PROJECT_ROOT / "outputs" / "data_quality_report" / "figures"

    example_window_id = windows_df["window_id"].iloc[0]  # first window
    plot_window_example(windows_df, example_window_id, PLOT_DIR)

    output_features_path = PROJECT_ROOT / "outputs" / "features.csv"
    features_df.to_csv(output_features_path, index=False)
    print(f"Features saved to: {output_features_path}")