#!/bin/bash
# ==========================================================
# Script Khởi chạy Hệ thống Giao tiếp VSL Connect AI
# Khởi chạy Backend Python FastAPI trước Frontend Vite React
# ==========================================================

cd "$(dirname "$0")" || exit 1

PYTHON_BIN=${VSL_PYTHON:-python3}
if [[ -z ${VSL_PYTHON:-} && -z ${VIRTUAL_ENV:-} && -x .venv-sstcn/bin/python ]]; then
    PYTHON_BIN=.venv-sstcn/bin/python
fi

if [[ ${1:-} == --production ]]; then
    if [[ ! -f dist/index.html ]]; then
        echo 'Chưa có bản build. Chạy npm run build trước.' >&2
        exit 1
    fi

    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
    export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$OMP_NUM_THREADS}"
    exec "$PYTHON_BIN" -m uvicorn backend.production:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
fi

echo "=========================================================="
echo "🤟 Đang khởi động VSL Connect AI (Hybrid PyTorch + Web)..."
echo "=========================================================="

# 1. Khởi chạy Backend FastAPI
"$PYTHON_BIN" -m uvicorn backend.app:app --host 127.0.0.1 --port 8000 &
BACKEND_PID=$!
FRONTEND_PID=

cleanup() {
    local pids=("$BACKEND_PID")
    if [[ -n $FRONTEND_PID ]]; then
        pids+=("$FRONTEND_PID")
    fi
    kill "${pids[@]}" 2>/dev/null
    wait "${pids[@]}" 2>/dev/null
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "[Backend] Đang chờ API sẵn sàng (PID: $BACKEND_PID)…"
deadline=$((SECONDS + 60))
while true; do
    if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
        wait "$BACKEND_PID"
        backend_status=$?
        echo '[Backend] Tiến trình đã thoát trước khi API sẵn sàng.' >&2
        if (( backend_status == 0 )); then exit 1; fi
        exit "$backend_status"
    fi
    if curl --fail --silent --max-time 1 http://127.0.0.1:8000/api/health >/dev/null; then
        break
    fi
    if (( SECONDS >= deadline )); then
        echo '[Backend] API chưa sẵn sàng sau 60 giây.' >&2
        exit 1
    fi
    sleep 0.25
done
echo '[Backend] API đã sẵn sàng tại http://127.0.0.1:8000'

# 2. Khởi chạy Frontend React (Vite)
node ./node_modules/vite/bin/vite.js --host 127.0.0.1 --port 5173 &
FRONTEND_PID=$!
echo "[Frontend] Đang chạy tại: http://127.0.0.1:5173 (PID: $FRONTEND_PID)"

echo "----------------------------------------------------------"
echo "👉 Mở trình duyệt tại: http://127.0.0.1:5173"
echo "👉 API Docs (Swagger): http://127.0.0.1:8000/docs"
echo "Nhấn [Ctrl + C] để dừng toàn bộ hệ thống."
echo "----------------------------------------------------------"

wait -n "$BACKEND_PID" "$FRONTEND_PID"
