FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    DB_PATH=/app/instance/digitvision.db

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p /app/instance && chmod -R 777 /app/instance && \
    (test -f models/digit_model.joblib || python -m ml.train)

EXPOSE 7860

CMD ["sh", "-c", "gunicorn wsgi:app --workers 1 --threads 4 --bind 0.0.0.0:${PORT:-7860}"]
