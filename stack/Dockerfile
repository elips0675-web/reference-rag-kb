# Один образ для api и worker: код общий, отличается только командой.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    PYTHONPATH=/app

WORKDIR /app

COPY stack/requirements.txt ./stack/requirements.txt
RUN pip install --no-cache-dir -r stack/requirements.txt

COPY ragkb ./ragkb
COPY corpus ./corpus
COPY stack ./stack

EXPOSE 8000

CMD ["uvicorn", "stack.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
