#!/usr/bin/env bash

PORT=8000
APP="app:app"

echo "🔍 Checking for processes on port $PORT..."

# Kill anything using the port
fuser -k ${PORT}/tcp 2>/dev/null || true

echo "🧹 Killing leftover uvicorn processes..."
pkill -f "uvicorn $APP" 2>/dev/null || true

echo "🚀 Starting Uvicorn..."
uvicorn $APP --reload --port $PORT