
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY serving/requirements.txt /app/requirements.txt

RUN pip install --no-cache-dir --default-timeout=60 --retries=10 -r requirements.txt

COPY serving/ /app/

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
