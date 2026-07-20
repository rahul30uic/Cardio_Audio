# Cardio Audio web app — build from repo root
FROM python:3.13-slim

WORKDIR /app
COPY webapp/requirements.txt webapp/requirements.txt
RUN pip install --no-cache-dir -r webapp/requirements.txt

COPY cardio_audio/ cardio_audio/
COPY webapp/ webapp/
# the trained risk model powers ML-aware song placement (optional but shipped)
COPY data/pace_model_balanced.pkl data/pace_model_balanced.pkl

ENV PORT=8080
EXPOSE 8080
# single worker on purpose: per-visitor tokens live in process memory
CMD ["sh", "-c", "gunicorn -w 1 -b 0.0.0.0:${PORT} --timeout 180 webapp.app:app"]
