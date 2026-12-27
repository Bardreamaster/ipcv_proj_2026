#!/bin/bash
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1 AIRCRAFT_DATA_DIR=../assignment2/data AIRCRAFT_RESULTS_DIR=../assignment2/results AIRCRAFT_WORKERS=${WORKERS:-6}
exec "${PYTHON:-../.venv/bin/python}" run_queue.py "$@"
