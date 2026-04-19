FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (layer cached separately from code)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code and artifacts
COPY app.py .
COPY artifacts/ artifacts/

# Non-root user for security
RUN useradd -m appuser && chown -R appuser /app
USER appuser

EXPOSE 5050

# Production: gunicorn with 4 worker processes
CMD ["gunicorn", "--workers", "4", "--bind", "0.0.0.0:5050", \
     "--timeout", "120", "--access-logfile", "-", "app:app"]
