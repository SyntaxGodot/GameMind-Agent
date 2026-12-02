# syntax=docker/dockerfile:1

# Local development image for GameMind-Agent.
# This is NOT used by the Kaggle inference server, which runs in Kaggle's own
# environment. This image provides a reproducible base for contributors and for
# running the sample games locally with Playwright.

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    GGA_HEADLESS=1

# System dependencies required by Playwright/Chromium (sample games) and common
# scientific Python packages.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    libglib2.0-0 \
    libnss3 \
    libnspr4 \
    libatk1.0-0 \
    libatk-bridge2.0-0 \
    libcups2 \
    libdrm2 \
    libxkbcommon0 \
    libxcomposite1 \
    libxdamage1 \
    libxfixes3 \
    libxrandr2 \
    libgbm1 \
    libpango-1.0-0 \
    libcairo2 \
    libasound2 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first for layer caching.
COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements-dev.txt \
    && pip install --no-cache-dir playwright==1.60.0

# Install Playwright and Chromium for local sample-game playback.
RUN playwright install chromium

# Copy the rest of the repository and install the package.
COPY . .
RUN pip install --no-cache-dir --no-deps -e .

# Run tests by default. Override with `docker run ... <command>`.
CMD ["pytest", "-q"]