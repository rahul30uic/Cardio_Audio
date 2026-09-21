FROM python:3.13-slim
WORKDIR /app
COPY webapp/requirements.txt webapp/requirements.txt
RUN pip install --no-cache-dir -r webapp/requirements.txt
COPY cardio_audio/ cardio_audio/
COPY webapp/ webapp/
COPY data/pace_model_balanced.pkl data/pace_model_balanced.pkl
ENV PORT=8080
EXPOSE 8080
# Single host and persistent SQLite. Threads allow other visitors to browse
# while a plan waits on providers. See docs/SETUP.md before provisioning.
CMD ["sh", "-c", "exec gunicorn --workers 1 --threads 4 --bind 0.0.0.0:${PORT} --timeout 300 'webapp.app:create_app()'"]
