# -------- Base --------
FROM python:3.11-slim

# System libs commonly needed by numpy / PyMuPDF / psycopg[binary] + curl for healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    libstdc++6 libgl1 libgomp1 libjpeg62-turbo zlib1g curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# Workdir inside the container (will contain your app files)
WORKDIR /app

# Install Python deps (requirements.txt is next to this Dockerfile)
COPY requirements.txt .
RUN pip install --upgrade pip && pip install --no-cache-dir -r requirements.txt

# Copy the backend code (everything from app/ on your host → /app in container)
COPY . .

# Expose FastAPI port
EXPOSE 8000

# Optional: healthcheck (uses your /health endpoint)
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/health || exit 1

# IMPORTANT: your FastAPI instance in main.py is "APP" (uppercase)
# Since main.py will live at /app/main.py inside the container, module path is "main:APP"
CMD ["uvicorn", "main:APP", "--host", "0.0.0.0", "--port", "8000"]
