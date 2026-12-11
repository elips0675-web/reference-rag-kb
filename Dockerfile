FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8

WORKDIR /app

COPY ragkb ./ragkb
COPY corpus ./corpus
COPY evals ./evals
COPY index.json ./index.json

# Индекс пересобирается на сборке: образ не может уехать с устаревшим корпусом.
RUN python -m ragkb index

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=2)"

CMD ["python", "-m", "ragkb", "serve", "--host", "0.0.0.0", "--port", "8080"]
