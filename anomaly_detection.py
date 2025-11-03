import os
import glob
import json
import joblib
import numpy as np
import pandas as pd
import tflite_runtime.interpreter as tflite
import holidays
import logging
import time
from datetime import datetime

MODEL_PATH = "saved_model/mlp_anomaly_detector.tflite"
SCALER_PATH = "saved_model/scaler.pkl"
CONFIG_PATH = "/antenna-i/antenna-i_edge/config.json"
LIVE_CSV_PATTERN = "/antenna-i/*.csv"
SEQUENCE_LENGTH = 30

LOG_PATH = "/antenna-i/antenna-i_edge/logs/anomaly_detection.csv"
LOG_DIR = "/antenna-i/antenna-i_edge/logs"
LOG_FILE = os.path.join(LOG_DIR, "process.log")

os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

DEFAULT_CONFIG = {
    "antenna_type": "antenna-i",
    "timezone": "Europe/Prague",
    "threshold": 0.8,
    "retrain_interval": 7,
    "alert_enabled": True
}

def load_config():
    if not os.path.exists(CONFIG_PATH):
        logging.info(f"[Config] {CONFIG_PATH} not found. Creating default config...")
        save_config(DEFAULT_CONFIG)
        return DEFAULT_CONFIG

    try:
        with open(CONFIG_PATH, "r") as f:
            return json.load(f)
    except Exception as e:
        logging.error(f"[Config] Failed to read {CONFIG_PATH}: {e}. Falling back to defaults.")
        return DEFAULT_CONFIG

def save_config(config_dict):
    try:
        with open(CONFIG_PATH, "w") as f:
            json.dump(config_dict, f, indent=4)
        logging.info(f"[Config] Configuration saved to {CONFIG_PATH}")
    except Exception as e:
        logging.error(f"[Config] Failed to save config: {e}")


def load_latest_csv(live_csv_pattern, data_type):
    files = glob.glob(live_csv_pattern)
    if not files:
        raise ValueError("No CSV files found in the directory.")

    sensor_files = {}
    for f in files:
        fname = os.path.basename(f)
        if "_" not in fname:
            continue
        sensor_id = fname.split("_")[0]
        sensor_files.setdefault(sensor_id, []).append(f)

    # For each sensor, select the most recent file
    latest_files = {}
    for sensor_id, file_list in sensor_files.items():
        try:
            latest_file = max(file_list, key=os.path.getmtime)
            latest_files[sensor_id] = latest_file
        except Exception as e:
            logger.warning(f"Failed to get latest file for sensor {sensor_id}: {e}")

    dfs = []
    mtimes = {}

    for sensor_id, file_path in latest_files.items():
        try:
            df = pd.read_csv(file_path, usecols=[0, 14, 20, 21], header=None, on_bad_lines='skip')
            df.columns = ['sensorId', 'rssi', 'timestamp', 'data_type']
            df = df[df['data_type'].str.contains(data_type, na=False)].reset_index(drop=True)

            if df.empty:
                logger.warning(f"No valid 'antenna-i' data in {file_path}")
                continue

            df["source_file"] = os.path.basename(file_path)
            dfs.append(df)

            mtimes[sensor_id] = os.path.getmtime(file_path)

        except Exception as e:
            logger.error(f"Failed to load {file_path}: {e}")

    if not dfs:
        raise ValueError("No valid data files found.")

    combined_df = pd.concat(dfs, ignore_index=True)
    return combined_df, latest_files, mtimes


def load_and_prepare_live(df, latest_files, config):
    df['Time'] = pd.to_datetime(df['timestamp'], unit='us')
    df['Time'] = df['Time'].dt.tz_localize('UTC').dt.tz_convert('Europe/Prague')
    df['Time'] = df['Time'].dt.strftime('%Y-%m-%d %H:%M:%S')
    df = df.sort_values(['Time']).reset_index(drop=True)

    df["label"] = 0  # synthetic label

    df = df.groupby("timestamp").agg({
        "rssi": "mean",
        "data_type": "first",
        "label": "max"
    }).reset_index()

    df['timestamp'] = df['timestamp'].apply(pd.to_datetime)
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

    tz_holidays = set(holidays.country_holidays("CZ").keys())
    df["is_holiday"] = df["timestamp"].dt.date.isin(tz_holidays).astype(int)

    df = pd.get_dummies(df, columns=["data_type"], dtype=int)
    known_types = ["data_type_antenna-i_TP-LINK", "data_type_antenna-i_SOYEA","data_type_antenna-i_ESP"]
    for col in known_types:
        if col not in df.columns:
            df[col] = 0

    if df["rssi"].isnull().any():
        logger.warning("NaN in RSSI column — filling with mean.")
        df["rssi"].fillna(df["rssi"].mean(), inplace=True)

    scaler = joblib.load(SCALER_PATH)
    df["rssi_scaled"] = scaler.transform(df[["rssi"]]).squeeze()

    feature_cols = ["rssi_scaled"] + known_types + [
        "hour", "day_of_week", "is_weekend", "is_holiday"
    ]
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0

    if len(df) < SEQUENCE_LENGTH:
        #pad = df.iloc[[0] * (SEQUENCE_LENGTH - len(df))]
        #pad = df.iloc[[-1]].repeat(SEQUENCE_LENGTH - len(df), axis=0)
        pad = pd.concat([df.iloc[[-1]]] * (SEQUENCE_LENGTH - len(df)), ignore_index=True)
        df = pd.concat([pad, df]).reset_index(drop=True)
    else:
        df = df.tail(SEQUENCE_LENGTH)

    X_live = df[feature_cols].values.reshape(1, SEQUENCE_LENGTH, -1)#.astype(np.float32)
    logger.info(f"Loaded live data with shape {X_live.shape} from source(s): {latest_files.values()}")
    return X_live


def run_inference(interval_sec=5):
    last_mtimes = {}

    while True:
        try:
            config = load_config()

            data_type = config.get("antenna_type")

            df_live, latest_files, current_mtimes = load_latest_csv(LIVE_CSV_PATTERN, data_type)
            antenna = df_live['data_type'].unique().tolist()
            
            updated = False
            for sensor_id, mtime in current_mtimes.items():
                if last_mtimes.get(sensor_id) != mtime:
                    updated = True
                    break  # At least one updated, no need to keep checking

            if not updated:
                logger.info("No new data from any sensor, skipping inference")
                time.sleep(interval_sec)
                continue

            last_mtimes = current_mtimes.copy()

            X_live = load_and_prepare_live(df_live, latest_files, data_type)

            if not os.path.exists(MODEL_PATH):
                raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")


            # Load and run TFLite model
            interpreter = tflite.Interpreter(model_path=MODEL_PATH)
            interpreter.allocate_tensors()
            input_details = interpreter.get_input_details()
            output_details = interpreter.get_output_details()

            if X_live.shape != tuple(input_details[0]["shape"]):
                logger.warning(f"Shape mismatch: model expects {input_details[0]['shape']}, got {X_live.shape}")

            interpreter.set_tensor(input_details[0]['index'], X_live.astype(np.float32))
            interpreter.invoke()
            output_data = interpreter.get_tensor(output_details[0]['index'])

            if output_data.shape[-1] > 1:
                prob = output_data.squeeze()
                label = int(np.argmax(prob))
            else:
                prob = float(output_data.squeeze())
                label = int(prob >= 0.5)
            
            threshold = config.get("threshold", 0.8)

            if prob > threshold:
                label = 1
            else:
                label = 0

            log_data = {
                "antenna": antenna if antenna else "unknown",
                "sensor_id": ", ".join({s.split("_")[0] for s in latest_files}),
                "datetime": str(datetime.now()),
                "source_file": ", ".join(latest_files.values()),
                "probability": float(prob),
                "prediction": int(label),
                "label": None
            }

            results = pd.DataFrame([log_data])
            results.to_csv(LOG_PATH, mode="a", header=not os.path.exists(LOG_PATH), index=False)
            
            logger.info(f"Inference logged: {log_data}")

        except Exception as e:
            logger.exception(f"Error during inference: {e}")

        time.sleep(interval_sec)

if __name__ == "__main__":
    run_inference()
