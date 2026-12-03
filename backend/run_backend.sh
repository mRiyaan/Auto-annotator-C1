#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
LOG_DIR="${LOG_DIR:-$SCRIPT_DIR/storage/logs}"
LOG_FILE="$LOG_DIR/backend.log"
PID_FILE="$LOG_DIR/backend.pid"

if [[ -x "$SCRIPT_DIR/.venv/bin/python" ]]; then
  PY="$SCRIPT_DIR/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY="$(command -v python3)"
else
  echo "Error: Python not found. Create $SCRIPT_DIR/.venv first." >&2
  exit 1
fi

find_port_pids() {
  if command -v lsof >/dev/null 2>&1; then
    lsof -nP -t -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null | sort -u || true
  fi
}

read_live_pid_file() {
  if [[ -f "$PID_FILE" ]]; then
    local pid
    pid="$(tr -d '[:space:]' <"$PID_FILE" 2>/dev/null || true)"
    if [[ -n "$pid" && "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then
      echo "$pid"
      return 0
    fi
  fi
  return 1
}

collect_target_pids() {
  local raw=""
  local file_pid=""
  file_pid="$(read_live_pid_file || true)"
  if [[ -n "$file_pid" ]]; then
    raw+="$file_pid"$'\n'
  fi
  local port_pids=""
  port_pids="$(find_port_pids)"
  if [[ -n "$port_pids" ]]; then
    raw+="$port_pids"$'\n'
  fi
  printf '%s' "$raw" | awk 'NF && !seen[$0]++'
}

probe_health() {
  local url="http://$HOST:$PORT/api/v1/health"
  if command -v curl >/dev/null 2>&1; then
    curl -fsS --max-time 2 "$url" 2>/dev/null
    return $?
  fi
  "$PY" - "$url" <<'PY' 2>/dev/null
import sys, urllib.request
with urllib.request.urlopen(sys.argv[1], timeout=2) as resp:
    if resp.status != 200:
        raise SystemExit(1)
    sys.stdout.write(resp.read().decode("utf-8"))
PY
}

format_health_summary() {
  local raw_json="$1"
  "$PY" - "$raw_json" <<'PY' 2>/dev/null || true
import json, sys
data = json.loads(sys.argv[1])
print(
    f"status={data.get('status')} bootId={data.get('bootId', '')[:8]} "
    f"device={data.get('device')} loadedModel={data.get('loadedModelId') or 'none'} "
    f"queueDepth={data.get('queueDepth', 0)} ollama={data.get('ollamaReachable')}"
)
PY
}

tail_error_log() {
  if [[ -f "$LOG_FILE" ]]; then
    echo "--- Last 30 lines of $LOG_FILE ---" >&2
    tail -n 30 "$LOG_FILE" >&2 || true
  fi
}

cmd_fg() {
  local existing
  existing="$(find_port_pids)"
  if [[ -n "$existing" ]]; then
    echo "Error: Port $PORT is already in use (PID: $(echo "$existing" | tr '\n' ' ' | xargs))." >&2
    echo "Run '$0 restart' to cleanly unload & restart, or '$0 stop' first." >&2
    exit 1
  fi
  exec "$PY" -m uvicorn main:app --host "$HOST" --port "$PORT"
}

cmd_start() {
  local port_pids
  port_pids="$(find_port_pids)"
  if [[ -n "$port_pids" ]]; then
    local health_json=""
    if health_json="$(probe_health)"; then
      local summary
      summary="$(format_health_summary "$health_json")"
      echo "Backend is already running on http://$HOST:$PORT (PID: $(echo "$port_pids" | tr '\n' ' ' | xargs))"
      [[ -n "$summary" ]] && echo "  $summary"
      echo "  Log: $LOG_FILE"
      return 0
    else
      echo "Error: Process holding port $PORT (PID: $(echo "$port_pids" | tr '\n' ' ' | xargs)) is not healthy." >&2
      echo "Run '$0 restart' to cleanly stop it and start a fresh server." >&2
      return 1
    fi
  fi

  rm -f "$PID_FILE"
  mkdir -p "$LOG_DIR"

  # Detach stdin/stdout/stderr completely from the terminal PTY so closing the
  # launching terminal or IDE session never triggers macOS [Errno 5] EIO.
  nohup "$PY" -m uvicorn main:app --host "$HOST" --port "$PORT" </dev/null >>"$LOG_FILE" 2>&1 &
  local bg_pid=$!
  echo "$bg_pid" >"$PID_FILE"

  local i=0
  while (( i < 50 )); do
    if ! kill -0 "$bg_pid" 2>/dev/null; then
      echo "Error: Backend exited immediately during startup (PID $bg_pid)." >&2
      rm -f "$PID_FILE"
      tail_error_log
      return 1
    fi
    local health_json=""
    if health_json="$(probe_health)"; then
      local summary
      summary="$(format_health_summary "$health_json")"
      echo "Backend started on http://$HOST:$PORT (PID $bg_pid)"
      [[ -n "$summary" ]] && echo "  $summary"
      echo "  Log: $LOG_FILE"
      return 0
    fi
    sleep 0.5
    i=$((i + 1))
  done

  echo "Error: Backend (PID $bg_pid) did not become healthy within 25s." >&2
  tail_error_log
  return 1
}

cmd_stop() {
  local pids
  pids="$(collect_target_pids)"
  if [[ -z "$pids" ]]; then
    rm -f "$PID_FILE"
    echo "Backend is not running on port $PORT."
    return 0
  fi

  echo "Stopping backend PID(s): $(echo "$pids" | tr '\n' ' ' | xargs) (triggering graceful model unload)..."
  local pid
  while IFS= read -r pid; do
    [[ -n "$pid" ]] && kill -TERM "$pid" 2>/dev/null || true
  done <<<"$pids"

  local i=0
  while (( i < 24 )); do
    local alive=""
    while IFS= read -r pid; do
      if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
        alive+="$pid"$'\n'
      fi
    done <<<"$pids"
    if [[ -z "$alive" && -z "$(find_port_pids)" ]]; then
      rm -f "$PID_FILE"
      echo "Backend stopped cleanly and models unloaded."
      return 0
    fi
    sleep 0.5
    i=$((i + 1))
  done

  echo "Graceful shutdown timed out; forcing termination (SIGKILL)..." >&2
  while IFS= read -r pid; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill -KILL "$pid" 2>/dev/null || true
    fi
  done <<<"$pids"
  sleep 1
  local surviving
  surviving="$(collect_target_pids)"
  if [[ -n "$surviving" ]]; then
    echo "Error: Could not stop PID(s): $(echo "$surviving" | tr '\n' ' ' | xargs) (check permissions)." >&2
    return 1
  fi
  rm -f "$PID_FILE"
  echo "Backend stopped."
}

cmd_restart() {
  cmd_stop
  cmd_start
}

cmd_status() {
  local file_pid port_pids health_json summary
  file_pid="$(read_live_pid_file || true)"
  port_pids="$(find_port_pids)"

  if [[ -z "$port_pids" && -z "$file_pid" ]]; then
    echo "Backend status: STOPPED (nothing listening on $HOST:$PORT)"
    echo "  Log file: $LOG_FILE"
    return 1
  fi

  echo "Backend PID(s): port=$(echo "${port_pids:-none}" | tr '\n' ' ' | xargs) pidfile=${file_pid:-none}"
  if health_json="$(probe_health)"; then
    summary="$(format_health_summary "$health_json")"
    echo "Backend status: ONLINE (http://$HOST:$PORT)"
    [[ -n "$summary" ]] && echo "  $summary"
    echo "  Log file: $LOG_FILE"
    return 0
  else
    echo "Backend status: UNREACHABLE on http://$HOST:$PORT/api/v1/health"
    echo "  Log file: $LOG_FILE"
    return 1
  fi
}

cmd_logs() {
  local lines="${1:-80}"
  if [[ ! -f "$LOG_FILE" ]]; then
    echo "Log file does not exist yet: $LOG_FILE" >&2
    return 1
  fi
  tail -n "$lines" -f "$LOG_FILE"
}

cmd_help() {
  cat <<EOF
Usage: $0 <command>

Commands:
  fg         Run uvicorn in the foreground (default when no argument is passed)
  start      Start backend detached from TTY, write logs to file, wait for /api/v1/health
  stop       Gracefully SIGTERM backend (unloads PyTorch/SAM/OWLv2/YOLO, MLX, Florence-2)
  restart    Stop any running/orphaned backend cleanly, then start detached
  status     Show live PID, listening port, and /api/v1/health summary
  logs [N]   Follow backend log output (default last 80 lines)
  help       Show this help message

Environment variables:
  HOST       Bind host (default: 127.0.0.1)
  PORT       Bind port (default: 8000)
  LOG_DIR    Directory for backend.log and backend.pid (default: backend/storage/logs)

Examples:
  ./backend/run_backend.sh restart
  ./backend/run_backend.sh status
  PORT=8001 ./backend/run_backend.sh start
EOF
}

ACTION="${1:-fg}"
case "$ACTION" in
  fg|foreground)
    cmd_fg
    ;;
  start)
    cmd_start
    ;;
  stop)
    cmd_stop
    ;;
  restart)
    cmd_restart
    ;;
  status)
    cmd_status
    ;;
  logs)
    cmd_logs "${2:-80}"
    ;;
  help|-h|--help)
    cmd_help
    ;;
  *)
    echo "Unknown command: $ACTION" >&2
    cmd_help >&2
    exit 2
    ;;
esac
