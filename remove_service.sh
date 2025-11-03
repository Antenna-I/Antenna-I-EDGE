#!/bin/bash
set -e

echo "Stopping and disabling the systemd service..."
sudo systemctl stop anomaly_detection_service.service || true
sudo systemctl disable anomaly_detection_service.service || true

echo "Removing systemd service file..."
sudo rm -f /etc/systemd/system/anomaly_detection_service.service

echo "Reloading systemd..."
sudo systemctl daemon-reload

echo "Removing virtual environment..."
rm -rf /antenna-i/antenna-i_edge/venv

echo "✅ Service and environment removed."
