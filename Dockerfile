FROM python:3.11-slim

RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg && \
    rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 1000 app

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY *.py ./
COPY templates ./templates
COPY static ./static
RUN mkdir -p /app/data && chown app /app/data

# Whisper models download into ~/.cache/huggingface on first use.
USER app

EXPOSE 5000

CMD ["python3", "app.py"]
