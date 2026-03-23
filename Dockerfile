FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# fix #6 — Prophet (cmdstanpy) needs a C++ compiler
RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc g++ && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p saved_models logs

# Respond to docker stop cleanly (fix #7 relies on this)
STOPSIGNAL SIGTERM

CMD ["python", "pipeline.py", "full"]