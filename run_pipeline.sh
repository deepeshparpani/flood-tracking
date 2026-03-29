#!/bin/bash
set -e

echo "Installing requirements..."
pip install -r requirements.txt

echo "Starting Presto Urban Floods Training Pipeline..."
python src/train.py

echo "Training complete!"
