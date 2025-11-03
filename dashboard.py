from fastapi import FastAPI, HTTPException, Request, Form, Body
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
import pandas as pd
import json
from datetime import datetime
import os
import logging
from logging.handlers import RotatingFileHandler
import subprocess
from dotenv import load_dotenv
from sklearn.metrics import classification_report

# ---------------------------------------------------------
# Environment and logging setup
# ---------------------------------------------------------
load_dotenv()

app = FastAPI()
templates = Jinja2Templates(directory="templates")

HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8002"))

LOG_DIR = os.getenv("LOG_DIR", "/antenna-i/antenna-i_edge/logs/")
LOG_FILE = os.path.join(LOG_DIR, "dashboard.log")
CONFIG_PATH = os.getenv("CONFIG_PATH", "/antenna-i/antenna-i_edge/config.json")
REMOTE_HOST = os.getenv("REMOTE_HOST", "clara@10.8.0.8") ### Change and add to config
REMOTE_TRAINING_COMMAND = os.getenv(                     ### Change and add to config
    "REMOTE_TRAINING_COMMAND",
    "python3 /home/clara/antenna-i_cloud/mlp_training.py"
)
REMOTE_TRAINING_TIMEOUT = int(os.getenv("REMOTE_TRAINING_TIMEOUT", "900"))

os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        RotatingFileHandler(LOG_FILE, maxBytes=5*1024*1024, backupCount=5),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("dashboard")

# ---------------------------------------------------------
# Root + Config
# ---------------------------------------------------------
@app.get("/", response_class=RedirectResponse)
def root():
    return RedirectResponse(url="/dashboard")


def load_config():
    if not os.path.exists(CONFIG_PATH):
        save_config({"antenna_type": "ESP", "timezone": "Europe/Prague", "threshold": 0.8, "retrain_interval": 7, "alert_enabled": true})
    with open(CONFIG_PATH, "r") as f:
        return json.load(f)


def save_config(cfg):
    with open(CONFIG_PATH, "w") as f:
        json.dump(cfg, f, indent=4)


@app.get("/config", response_class=HTMLResponse)
def get_config(request: Request):
    config = load_config()
    return templates.TemplateResponse("configuration.html", {"request": request, "config": config})


@app.post("/config")
async def update_config(request: Request):
    try:
        new_config = await request.json()   # read raw JSON from body
    except Exception:
        logger.exception("Invalid JSON body")
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    config = load_config()
    config.update(new_config)

    try:
        save_config(config)
        logger.info(f"Configuration updated: {config}")
        return {"status": "ok", "config": config}
    except Exception:
        logger.exception("Failed to save configuration")
        raise HTTPException(status_code=500, detail="Failed to update configuration")

# ---------------------------------------------------------
# Logs + Summary
# ---------------------------------------------------------
@app.get("/logs")
def get_logs(sensor_id: str = None, limit: int = 100):
    MAX_LIMIT = 1000
    if limit < 1 or limit > MAX_LIMIT:
        raise HTTPException(status_code=400, detail=f"Limit must be between 1 and {MAX_LIMIT}")

    if not os.path.exists(LOG_DIR):
        raise HTTPException(status_code=404, detail="Log directory not found")

    log_files = [f for f in os.listdir(LOG_DIR) if f.endswith(".csv")]
    if not log_files:
        raise HTTPException(status_code=404, detail="No log files found")

    data_frames = []
    for log_file in log_files:
        full_path = os.path.join(LOG_DIR, log_file)
        try:
            df = pd.read_csv(full_path)
            df["sensor_id"] = os.path.splitext(log_file)[0]
            data_frames.append(df)
        except Exception:
            continue

    if not data_frames:
        raise HTTPException(status_code=500, detail="No valid log data available")

    df_all = pd.concat(data_frames, ignore_index=True)

    if sensor_id:
        df_all = df_all[df_all["sensor_id"] == sensor_id]

    if "datetime" in df_all.columns:
        df_all = df_all.sort_values("datetime", ascending=False)

    return df_all.head(limit).to_dict(orient="records")


@app.get("/logs/summary")
def get_log_summary():
    if not os.path.exists(LOG_DIR):
        logger.error(f"Log directory not found: {LOG_DIR}")
        raise HTTPException(status_code=404, detail="Log directory not found")

    log_files = [f for f in os.listdir(LOG_DIR) if f.endswith(".csv")]
    if not log_files:
        logger.warning("No log files found")
        raise HTTPException(status_code=404, detail="No log files found")

    summary = {}
    all_labels, all_preds = [], []

    for log_file in log_files:
        full_path = os.path.join(LOG_DIR, log_file)
        try:
            df = pd.read_csv(full_path)
            if df.empty:
                continue

            latest = df.tail(1)

            online_sensors = str(latest['sensor_id'].iloc[0]) if "sensor_id" in latest.columns else ""
            prediction = int(latest["prediction"].iloc[0]) if "prediction" in latest.columns else 0
            probability = latest["probability"].iloc[0] if "probability" in latest.columns else "N/A"
            updated_on = latest["datetime"].iloc[0] if "datetime" in latest.columns else "N/A"
            antenna = latest["antenna"].iloc[0] if "antenna" in latest.columns else "unknown"

            summary = {
                "online_sensors": len(online_sensors.split(', ')) if online_sensors else 0,
                "current_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "prediction": "Normal" if prediction == 0 else "Abnormal",
                "probability": probability,
                "updated_on": updated_on,
                "antenna": str(antenna).strip("[]"),
            }

            if "label" in df.columns and "prediction" in df.columns:
                labels = df["label"].fillna(0).astype(int).tolist()
                preds = df["prediction"].fillna(0).astype(int).tolist()

                logger.info(f"File: {log_file}, labels sample: {labels[:10]}, preds sample: {preds[:10]}")

                all_labels.extend(labels)
                all_preds.extend(preds)

        except Exception as e:
            logger.error(f"Error processing {log_file}: {e}")
            continue

    global_eval = {}
    if all_labels and len(set(all_labels)) > 1:
        report = classification_report(all_labels, all_preds, output_dict=True, zero_division=0)
        global_eval = {
            "accuracy": round(report["accuracy"], 3),
            "precision": round(report["1"]["precision"], 3),
            "recall": round(report["1"]["recall"], 3),
            "f1_score": round(report["1"]["f1-score"], 3),
        }
    else:
        global_eval = {
            "accuracy": "N/A",
            "precision": "N/A",
            "recall": "N/A",
            "f1_score": "N/A",
        }

    logger.info(f"Total labels: {len(all_labels)}, Total preds: {len(all_preds)}")
    logger.info(f"Unique labels: {set(all_labels)}, Unique preds: {set(all_preds)}")

    return {"detection_summary": summary, "global_evaluation": global_eval}

# ---------------------------------------------------------
# Dashboard
# ---------------------------------------------------------
@app.get("/dashboard", response_class=HTMLResponse)
def render_dashboard(request: Request):
    try:
        full_summary = get_log_summary()
        summary = full_summary.get("detection_summary", {})
        global_eval = full_summary.get("global_evaluation", {})
    except HTTPException as e:
        logger.warning(f"Dashboard load issue: {e.detail}")
        summary, global_eval = {}, {}

    return templates.TemplateResponse(
        "dashboard.html",
        {"request": request, "summary": summary, "global_eval": global_eval}
    )

# ---------------------------------------------------------
# Update log + Timestamps
# ---------------------------------------------------------
@app.post("/update-log")
def update_log(
    start_time: str = Form(...),
    end_time: str = Form(...),
    label: int = Form(...)
):
    """
    POST: update/add a label for rows between start_time and end_time.
    Automatically swaps if start_time > end_time.
    """
    log_file = os.path.join(LOG_DIR, "anomaly_detection.csv")

    # Load CSV
    try:
        df = pd.read_csv(log_file)
    except Exception:
        logger.exception("Failed to read log file")
        raise HTTPException(status_code=500, detail="Failed to read log file")

    if df.empty:
        logger.warning("Log CSV is empty, nothing to update")
        return {"status": "no_data"}

    ts_col = "datetime"
    if ts_col not in df.columns:
        logger.error("No 'datetime' column found in log file")
        raise HTTPException(status_code=400, detail="No 'datetime' column found")

    # Ensure datetime
    try:
        df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce")
        start_dt = pd.to_datetime(start_time)
        end_dt = pd.to_datetime(end_time)
    except Exception:
        logger.exception("Failed to parse timestamps")
        raise HTTPException(status_code=400, detail="Invalid timestamp format")

    # Swap if start_dt > end_dt
    if start_dt > end_dt:
        logger.info(f"Swapping start_time and end_time: {start_dt} > {end_dt}")
        start_dt, end_dt = end_dt, start_dt

    # Select rows within the range
    mask = (df[ts_col] >= start_dt) & (df[ts_col] <= end_dt)
    if not mask.any():
        logger.info(f"No rows found between {start_time} and {end_time}")
        return {"status": "no_rows"}

    # Update labels
    df.loc[mask, "label"] = int(label)
    logger.info(f"Updated {mask.sum()} rows between {start_dt} and {end_dt} with label={label}")

    # Save back
    try:
        df.to_csv(log_file, index=False)
        return {"status": "updated", "rows_updated": int(mask.sum())}
    except Exception:
        logger.exception("Error saving updated log file")
        raise HTTPException(status_code=500, detail="Failed to save log file")


@app.get("/timestamps")
def get_timestamps():
    """
    Return a sorted list of timestamps from anomaly_detection.csv.
    Latest timestamps first.
    """
    log_file = os.path.join(LOG_DIR, "anomaly_detection.csv")

    if not os.path.exists(log_file):
        logger.warning("Timestamp request: log file not found")
        return {"timestamps": []}

    try:
        df = pd.read_csv(log_file)
    except Exception:
        logger.exception("Failed to read log file for timestamps")
        return {"timestamps": []}

    if df.empty or "datetime" not in df.columns:
        logger.info("Timestamp request: CSV empty or missing 'datetime' column")
        return {"timestamps": []}

    # Parse datetime safely and drop NaT
    try:
        df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
        df = df.dropna(subset=["datetime"])
        df = df.sort_values("datetime", ascending=False)  # latest first
        timestamps = df["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S").tolist()
        return {"timestamps": timestamps}
    except Exception:
        logger.exception("Failed to parse datetime column")
        return {"timestamps": []}


# ---------------------------------------------------------
# Retraining
# ---------------------------------------------------------
@app.get("/check-retrain")
def trigger_remote_retrain():
    try:
        full_summary = get_log_summary()
        accuracy = full_summary.get("global_evaluation", {}).get("accuracy", 1.0)
        logger.info(f"Current accuracy: {accuracy:.2f}")

        if accuracy < 0.90:
            ssh_cmd = f"ssh {REMOTE_HOST} '{REMOTE_TRAINING_COMMAND}'"
            logger.info(f"Running SSH command: {ssh_cmd}")

            result = subprocess.run(
                ssh_cmd, shell=True, capture_output=True, text=True, timeout=REMOTE_TRAINING_TIMEOUT
            )

            if result.returncode == 0:
                logger.info(f"Remote training succeeded on {REMOTE_HOST}")
                return {"status": f"Model retrained remotely on {REMOTE_HOST} due to accuracy {accuracy:.2f}"}
            else:
                logger.error(f"Remote training failed: {result.stderr.strip()}")
                return {"status": f"❌ Remote training failed: {result.stderr.strip()}"}
        else:
            return {"status": f"✅ Accuracy {accuracy:.2f} is above threshold"}

    except subprocess.TimeoutExpired:
        logger.error("SSH command timed out during retraining")
        return {"status": "❌ SSH command timed out"}
    except Exception as e:
        logger.error(f"Retrain check error: {e}")
        return {"status": f"❌ SSH error: {str(e)}"}
