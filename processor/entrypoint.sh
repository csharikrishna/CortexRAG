#!/bin/bash
mkdir -p /app/data /app/reports /app/reports/batches /app/documents /app/templates
touch /app/data/jobs.db
uvicorn api_server:app --host 0.0.0.0 --port 8000