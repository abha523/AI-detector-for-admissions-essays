#!/bin/bash
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
cd "$DIR"

# Activate environment
source venv/bin/activate

# Function to kill background jobs when exiting script (Ctrl+C)
cleanup() {
    echo -e "\nStopping backend and frontend servers..."
    kill $(jobs -p) 2>/dev/null
    exit
}
trap cleanup SIGINT SIGTERM

echo "Starting FastAPI Backend on port 8000..."
uvicorn main:app --port 8000 &

echo "Starting Frontend Server on port 3000..."
python -m http.server 3000 &

sleep 2
echo "----------------------------------------------------"
echo "AI Essay Inspector running at: http://localhost:3000"
echo "Press CTRL+C to stop both servers."
echo "----------------------------------------------------"

wait
