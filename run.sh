#!/usr/bin/env bash
# Start the object tracker.   Usage:  bash run.sh [port]      (default port 8000)
# Stop it with Ctrl+C. Anything still listening on the port (e.g. an old server) is stopped first.
set -euo pipefail

PORT="${1:-8000}"
HOST="127.0.0.2"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # folder this script is in

if [ ! -f "$ROOT/.venv/bin/activate" ]; then
  echo "No virtual environment found at $ROOT/.venv"
  echo "Create it once with:"
  echo "  cd \"$ROOT\" && python3 -m venv .venv && source .venv/bin/activate"
  echo "  pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu"
  echo "  pip install -r requirements.txt"
  exit 1
fi

source "$ROOT/.venv/bin/activate"
cd "$ROOT/backend"

# ultralytics pulls in opencv-python, which overwrites the OpenCV build that has the CSRT tracker.
if ! python -c "import cv2, sys; sys.exit(0 if hasattr(cv2, 'TrackerCSRT_create') or hasattr(cv2, 'TrackerCSRT') else 1)" 2>/dev/null; then
  echo "OpenCV has no CSRT tracker (usually because opencv-python got installed with ultralytics). Fix it with:"
  echo "  pip uninstall -y opencv-python opencv-python-headless"
  echo "  pip install --force-reinstall --no-deps opencv-contrib-python-headless==5.0.0.93"
  exit 1
fi

if ls models/*.pt >/dev/null 2>&1 || [ -n "${TRACKER_YOLO_MODEL:-}" ]; then
  echo "YOLO model found: the 'Track all' tab will be available."
else
  echo "No YOLO .pt in backend/models/: the 'Track all' tab will be off (the other modes work)."
fi

# Stop whatever is still listening on this port (e.g. a server left running in another terminal).
port_pids() {   # PIDs listening on $PORT that this user can see; every available tool is asked
  {
    if command -v lsof >/dev/null 2>&1; then lsof -t -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null; fi
    if command -v fuser >/dev/null 2>&1; then fuser -n tcp "$PORT" 2>/dev/null; fi
    if command -v ss >/dev/null 2>&1; then ss -ltnpH "sport = :$PORT" 2>/dev/null | grep -o 'pid=[0-9]*' | cut -d= -f2; fi
  } | tr -s ' \t' '\n' | grep -E '^[0-9]+$' | sort -u | tr '\n' ' ' | sed 's/ *$//' || true
}
port_busy() {   # can the server bind HOST:PORT? Tested exactly like uvicorn does (SO_REUSEADDR)
  ! python - "$HOST" "$PORT" 2>/dev/null <<'PY'
import socket, sys
s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind((sys.argv[1], int(sys.argv[2])))
s.close()
PY
}

PIDS="$(port_pids)"
if [ -n "$PIDS" ]; then
  echo "Port $PORT is in use by process $PIDS ($(ps -o comm= -p ${PIDS// /,} | tr '\n' ' ')): stopping it ..."
  kill $PIDS 2>/dev/null || true
  for _ in 1 2 3 4 5 6 7 8 9 10; do   # up to 5 s for a clean shutdown
    [ -z "$(port_pids)" ] && break
    sleep 0.5
  done
  if [ -n "$(port_pids)" ]; then
    echo "Still running: forcing it to stop."
    kill -9 $(port_pids) 2>/dev/null || true
    sleep 0.5
  fi
fi
if port_busy; then
  echo "Port $PORT on $HOST is still in use, by a process this user cannot see or stop"
  echo "(another user, root, or a Docker container). To see what it is:"
  echo "  sudo ss -ltnp 'sport = :$PORT'"
  echo "To stop it:  sudo fuser -k $PORT/tcp      Or use another port:  bash run.sh $((PORT + 1))"
  exit 1
fi
[ -n "$PIDS" ] && echo "Port $PORT is free."

echo "Starting on http://$HOST:$PORT  (wait for 'Application startup complete.')"
exec uvicorn app.main:app --host "$HOST" --port "$PORT"
