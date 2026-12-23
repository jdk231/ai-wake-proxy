FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY config.yaml /app/defaults/config.yaml

ENV PYTHONUNBUFFERED=1 \
    CONFIG_PATH=/config/config.yaml \
    DATA_DIR=/data \
    DOCKER_HOST=unix:///var/run/docker.sock \
    DASHBOARD_HOST=0.0.0.0 \
    DASHBOARD_PORT=3083 \
    LOG_LEVEL=INFO

EXPOSE 3083 8004 8188

CMD ["python", "/app/app.py"]
