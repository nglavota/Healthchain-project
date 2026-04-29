import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


### TASK 1: Data quality analysis + LaTeX report

# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "healthchain_sensor_data.parquet"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "data_quality_report"

TABLES_DIR = OUTPUT_DIR / "tables"
TABLES_CSV_DIR = TABLES_DIR / "csv"
TABLES_LATEX_DIR = TABLES_DIR / "latex"

FIGURES_DIR = OUTPUT_DIR / "figures"


## 1) Loading and basic statistics

def load_data():
    print("Loading data...")
    df = pd.read_parquet(DATA_PATH)
    print(f"Loaded {len(df)} rows and {df.shape[1]} columns.")
    return df


def basic_info(df):
    info = {
        "n_rows": len(df),
        "n_columns": df.shape[1],
        "n_sensors": df["sensor_id"].nunique(),
        "start_datetime": df["datetime"].min(),
        "end_datetime": df["datetime"].max(),
        "duration_days": (df["datetime"].max() - df["datetime"].min()).days
    }
    return pd.DataFrame([info])


def sensor_distribution(df):
    dist = df["sensor_id"].value_counts(normalize=True).reset_index()
    dist.columns = ["sensor_id", "share"]
    dist["share_pct"] = round(dist["share"] * 100, 2)
    return dist


def check_dtypes(df):
    # Checking column types 
    results = []

    for col in df.columns:
        results.append({
            "column": col,
            "dtype": df[col].dtype,
        })

    return pd.DataFrame(results)



## 2) Missing and "invalid" values

def check_missing_and_invalid(df):
    missing = df.isna().sum().reset_index()
    missing.columns = ["column", "n_missing"]

    expected_ranges = {
        "AccX": (-15.7, 14.2), "AccY": (-18.8, 12.3), "AccZ": (-14.6, 13.9),
        "GyroX": (-30.4, 31.9), "GyroY": (-29.1, 30.5), "GyroZ": (-27.7, 29.7),
        "MagnX": (-110.3, 112.8), "MagnY": (-176.9, 45.6), "MagnZ": (-162.3, 48.9)
    }

    invalids = []
    for col, (min_val, max_val) in expected_ranges.items():
        n_invalid = ((df[col] < min_val) | (df[col] > max_val)).sum()
        invalids.append({
            "column": col,
            "n_invalid": n_invalid,
            "pct_invalid": round(n_invalid / len(df) * 100, 2)
        })

    invalids_df = pd.DataFrame(invalids)
    return missing, invalids_df



## 3) Duplicates and uniqueness

def check_duplicates(df):
    key_cols = ["sensor_id", "datetime", "timestamp_ms"]

    total_rows = len(df)
    unique_rows = df.drop_duplicates(subset = key_cols).shape[0]
    n_duplicate_rows = total_rows - unique_rows
    duplicate_share_pct = round(n_duplicate_rows / total_rows * 100, 2)

    
    duplicates_per_sensor = (
        df[df.duplicated(subset = key_cols)]
        .groupby("sensor_id")
        .size()
        .reset_index(name = "n_duplicates")
        .sort_values("n_duplicates", ascending=False)
    )

    summary = {
        "total_rows": total_rows,
        "unique_rows": unique_rows,
        "duplicate_rows": n_duplicate_rows,
        "duplicate_share_pct": duplicate_share_pct
    }

    return summary, duplicates_per_sensor



## 4) Time order and integrity of time

def check_time_order(df):
    df_check = df.copy()

    df_check["delta_sec"] = df_check.groupby("sensor_id")["datetime"].diff().dt.total_seconds()
    n_out_of_order = (df_check["delta_sec"] < 0).sum()

    df_sorted = df_check.sort_values(['sensor_id', 'datetime', 'timestamp_ms']).reset_index(drop=True)

    df_sorted["delta_sec_sorted"] = df_sorted.groupby("sensor_id")["datetime"].diff().dt.total_seconds()
    n_out_of_order_sorted = (df_sorted["delta_sec_sorted"] < 0).sum()

    return n_out_of_order, n_out_of_order_sorted


def analyze_sampling(df):
    # Calculating delta_ms within each sensor
    df["delta_ms"] = df.groupby("sensor_id")["timestamp_ms"].diff()
    
    # Keeping only positive intervals 
    valid_intervals = df[df["delta_ms"] > 0]["delta_ms"]
    
    stats = valid_intervals.describe()
    mean_interval = valid_intervals.mean()
    std_interval = valid_intervals.std()
    
    # Statistics per sensor
    stats_per_sensor = (
        df[df["delta_ms"] > 0]
        .groupby("sensor_id")["delta_ms"]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )
    
    return valid_intervals, stats, stats_per_sensor, mean_interval, std_interval


def detect_gaps(df, threshold_ms=1000):
    gaps = df[df["delta_ms"] > threshold_ms]
    gaps_per_sensor = gaps.groupby("sensor_id").size().reset_index(name="n_gaps")
    return len(gaps), gaps_per_sensor



## 5) Specific qualitative notes

def sensor_distribution_analysis(dist):
    dominant = dist.loc[dist['share'].idxmax()]
    sensor_id = dominant['sensor_id']
    share = dominant['share_pct']
    
    return sensor_id, share


def check_magnetometer_anomalies(df):
    sensor_id = "14B05B22F4B4"
    geomagnetic_range = (20, 100)
    df_sensor = df[df["sensor_id"] == sensor_id]
    magn_magnitude = np.sqrt(
        df_sensor["MagnX"]**2 +
        df_sensor["MagnY"]**2 +
        df_sensor["MagnZ"]**2
    )
    stats = magn_magnitude.describe()

    f = 0
    if stats["max"] > geomagnetic_range[1] or stats["min"] < geomagnetic_range[0]:
        f = 1

    return sensor_id, stats, f
    

def check_gyroY_bias(df, acc_threshold_xz=0.5, acc_threshold_y=1.0):
    stationary = df[
        (df["AccX"].abs() < acc_threshold_xz) &
        ((df["AccY"] + 9.81).abs() < acc_threshold_y) &
        (df["AccZ"].abs() < acc_threshold_xz)
    ]

    if len(stationary) == 0:
        print("No stationary rows found.")
        return None
    
    gyroY_bias = stationary["GyroY"].mean()
    
    return gyroY_bias


### 6) Visualizations

def plot_signal(df, sensor_id, seconds=20):
    df_sensor = df[df["sensor_id"] == sensor_id].sort_values("datetime")
    start_time = df_sensor["datetime"].min()
    end_time = start_time + pd.Timedelta(seconds=seconds)
    df_window = df_sensor[
        (df_sensor["datetime"] >= start_time) & 
        (df_sensor["datetime"] <= end_time)
    ]

    acc_magnitude = np.sqrt(
        df_window["AccX"]**2 +
        df_window["AccY"]**2 +
        df_window["AccZ"]**2
    )
    gyro_magnitude = np.sqrt(
        df_window["GyroX"]**2 +
        df_window["GyroY"]**2 +
        df_window["GyroZ"]**2
    )

    plt.figure(figsize=(12, 5))
    plt.plot(df_window["datetime"], acc_magnitude, label="Acc Magnitude")
    plt.plot(df_window["datetime"], gyro_magnitude, label="Gyro Magnitude")
    plt.title(f"Acc & Gyro Magnitude - Sensor {sensor_id}")
    plt.xlabel("Datetime")
    plt.ylabel("Magnitude")
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGURES_DIR / f"signal_example_{sensor_id}.png")
    plt.close()


def plot_magnitude_hist_box(df):
    sensors = df["sensor_id"].unique()
    acc_data, gyro_data = [], []

    for sensor in sensors:
        df_sensor = df[df["sensor_id"] == sensor]
        acc_mag = np.sqrt(df_sensor["AccX"]**2 + df_sensor["AccY"]**2 + df_sensor["AccZ"]**2)
        gyro_mag = np.sqrt(df_sensor["GyroX"]**2 + df_sensor["GyroY"]**2 + df_sensor["GyroZ"]**2)
        acc_data.append(pd.DataFrame({"sensor_id": sensor, "magnitude": acc_mag, "type": "Acc"}))
        gyro_data.append(pd.DataFrame({"sensor_id": sensor, "magnitude": gyro_mag, "type": "Gyro"}))

    all_data = pd.concat(acc_data + gyro_data, ignore_index=True)

    plt.figure(figsize=(12, 6))
    sns.boxplot(x="sensor_id", y="magnitude", hue="type", data=all_data)
    plt.title("Acc & Gyro Magnitude per Sensor")
    plt.xticks(rotation=45)
    plt.ylim(0, 50)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "magnitude_boxplot_per_sensor.png")
    plt.close()

    plt.figure(figsize=(10, 5))
    sns.histplot(data=all_data[all_data["magnitude"] < 100],
             x="magnitude",
             hue="type",
             bins=50)
    plt.title("Magnitude Histogram (Acc vs Gyro)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "magnitude_histogram.png")
    plt.close()


def plot_sampling_hist(valid_intervals):
    plt.figure(figsize=(8, 5))
    valid_intervals[valid_intervals <= 200].hist(bins=50)
    plt.title("Sampling Interval Distribution (ms)")
    plt.xlabel("Interval (ms)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "sampling_interval_hist.png")
    plt.close()


## Saving tables

def save_tables(basic, dtypes, dist, missing, invalids,
                duplicate_summary, duplicates_per_sensor,
                sampling_stats):

    TABLES_CSV_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_LATEX_DIR.mkdir(parents=True, exist_ok=True)

    basic.to_csv(TABLES_CSV_DIR / "basic_info.csv", index=False)
    basic.to_latex(TABLES_LATEX_DIR / "basic_info.tex",index=False, float_format="%.2f", escape=True)
    dtypes.to_csv(TABLES_CSV_DIR / "dtypes.csv", index=False)
    dtypes.to_latex(TABLES_LATEX_DIR / "dtypes.tex", index=False, escape=True)
    dist.to_csv(TABLES_CSV_DIR / "sensor_distribution.csv", index=False)
    dist.to_latex(TABLES_LATEX_DIR / "sensor_distribution.tex", index=False, float_format="%.2f", escape=True)
    missing.to_csv(TABLES_CSV_DIR / "missing_values.csv", index=False)
    missing.to_latex(TABLES_LATEX_DIR / "missing_values.tex", index=False, escape=True)
    invalids.to_csv(TABLES_CSV_DIR / "invalid_values.csv", index=False)
    invalids.to_latex(TABLES_LATEX_DIR / "invalid_values.tex", index=False, float_format="%.2f", escape=True)
    dup_df = pd.DataFrame([duplicate_summary])
    dup_df.to_csv(TABLES_CSV_DIR / "duplicate_summary.csv", index=False)
    dup_df.to_latex(TABLES_LATEX_DIR / "duplicate_summary.tex", index=False, float_format="%.2f", escape=True)
    duplicates_per_sensor.to_csv(TABLES_CSV_DIR / "duplicates_per_sensor.csv", index=False)
    duplicates_per_sensor.to_latex(TABLES_LATEX_DIR / "duplicates_per_sensor.tex", index=False, escape=True)
    sampling_stats.to_csv(TABLES_CSV_DIR / "sampling_stats_per_sensor.csv", index=False)
    sampling_stats.to_latex(TABLES_LATEX_DIR / "sampling_stats_per_sensor.tex", index=False, float_format="%.2f", escape=True)




# ---------------------
# Main
# ---------------------

def main():
    df = load_data()

    print(df.head(n = 5))

    basic = basic_info(df)
    dtypes = check_dtypes(df)
    dist = sensor_distribution(df)

    missing, invalids = check_missing_and_invalid(df)

    duplicate_summary, duplicates = check_duplicates(df)

    n_out_of_order, n_out_of_order_sorted = check_time_order(df)
    valid_intervals, stats, stats_per_sensor, mean_interval, std_interval = analyze_sampling(df)
    n_gaps, gaps_per_sensor = detect_gaps(df)

    sensor_id, share = sensor_distribution_analysis(dist)
    sensor, stats_mag, f = check_magnetometer_anomalies(df)
    gyroY_bias = check_gyroY_bias(df)

    save_tables(basic, dtypes, dist, missing, invalids, duplicate_summary, duplicates, stats_per_sensor)

    plot_signal(df, df["sensor_id"].iloc[0])
    plot_sampling_hist(valid_intervals)
    plot_magnitude_hist_box(df)


    print("\nSUMMARY")
    print("Duplicate share (%):", duplicate_summary["duplicate_share_pct"])
    print(f"Out-of-order rows in original dataset: {n_out_of_order}\nOut-of-order rows in dataset after sorting: {n_out_of_order_sorted}")
    print("Mean sampling interval (ms):", round(mean_interval, 2))
    print("Sampling jitter (std ms):", round(std_interval, 2))
    print("Gaps > 1s:", n_gaps)
    print(f"Dominant sensor: {sensor_id}, share: {share:.2f}%")
    print(f"\nMagnetometer magnitude stats for {sensor}:")
    print(stats_mag)

    if f == 1:
        print("Magnitude outside expected geomagnetic range(20, 100).")
        
    print("GyroY bias:", round(gyroY_bias, 2))




if __name__ == "__main__":
    main()