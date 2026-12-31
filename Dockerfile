FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN python3 -m pip install --no-cache-dir --upgrade pip \
    && python3 -m pip install --no-cache-dir -r requirements.txt pytest pytest-cov

COPY . .

RUN cc -O3 -std=c99 -shared -fPIC -o language/libfast_search.so language/fast_search.c -lm

CMD ["python3", "-B", "scripts/smoke.py"]
