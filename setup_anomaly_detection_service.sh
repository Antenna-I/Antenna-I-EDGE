#!/bin/bash

APP_DIR="/antenna-i/antenna-i_edge"
APP_FILE="anomaly_detection.py"
SERVICE_NAME="anomaly_detection_service"
PYTHON_BIN="/usr/bin/python3.9"
ENV_FILE="${APP_DIR}/.env"
TEMPLATE_DIR="${APP_DIR}/templates"
TEMPLATE_FILE="${TEMPLATE_DIR}/dashboard.html"

sudo apt update
sudo apt install -y python3.9 python3.9-venv python3.9-dev python3-pip build-essential libssl-dev libffi-dev

echo "Creating virtual environment..."
cd "$APP_DIR" || exit
$PYTHON_BIN -m venv venv
source "$APP_DIR"/venv/bin/activate

pip install --upgrade pip setuptools wheel
echo "Ensuring required dependencies in requirements.txt..."
REQUIRED_PACKAGES=(
  fastapi
  uvicorn
  pandas
  jinja2
  python-dotenv
  python-multipart
  scikit-learn
  numpy
  joblib
  holidays
)

touch requirements.txt
for pkg in "${REQUIRED_PACKAGES[@]}"; do
  if ! grep -qxF "$pkg" requirements.txt; then
    echo "$pkg" >> requirements.txt
  fi
done

echo "Installing dependencies from requirements.txt..."
pip install -r requirements.txt

WHEEL_URL="https://github.com/google-coral/pycoral/releases/download/release-frogfish/tflite_runtime-2.5.0-cp39-cp39-linux_x86_64.whl"
WHEEL_FILE="tflite_runtime-2.5.0-cp39-cp39-linux_x86_64.whl"
EXPECTED_HASH="b6e2b7b7b6e2b7b7b6e2b7b7b6e2b7b7b6e2b7b7b6e2b7b7b6e2b7b7b6e2b7b7" # Replace with actual hash

echo "Downloading tflite_runtime wheel..."
curl -L -o "$WHEEL_FILE" "$WHEEL_URL"

echo "Verifying wheel hash..."
DOWNLOADED_HASH=$(sha256sum "$WHEEL_FILE" | awk '{print $1}')
if [ "$DOWNLOADED_HASH" != "$EXPECTED_HASH" ]; then
  echo "Hash mismatch for $WHEEL_FILE"
  exit 1
fi

pip install "$WHEEL_FILE"

echo "Creating .env file..."
if [ ! -f "$ENV_FILE" ]; then
  echo "LOG_DIR=/mnt/nfs/logs/" > "$ENV_FILE"
  echo "HOST=0.0.0.0" >> "$ENV_FILE"
  echo "PORT=8002" >> "$ENV_FILE"
  echo "[OK] .env file created"
else
  echo "[OK] .env file already exists"
fi


echo "Creating systemd service file..."
SERVICE_FILE="/etc/systemd/system/${SERVICE_NAME}.service"
sudo tee "$SERVICE_FILE" > /dev/null <<EOF
[Unit]
Description=Antenna-i Anomaly Detection Service
After=network.target

[Service]
WorkingDirectory=${APP_DIR}
EnvironmentFile=${ENV_FILE}
ExecStart=${APP_DIR}/venv/bin/uvicorn ${APP_FILE%.*}:app --host ${HOST} --port ${PORT}
Restart=always
RestartSec=5
User=$(whoami)
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=multi-user.target
EOF

echo "Reloading and starting systemd service..."
#sudo systemctl daemon-reexec
sudo systemctl daemon-reload
sudo systemctl enable ${SERVICE_NAME}
sudo systemctl restart ${SERVICE_NAME}
sudo systemctl status ${SERVICE_NAME} --no-pager

echo "✅ Anomaly detection service is now running at http://localhost:8002/dashboard"
