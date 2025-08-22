FROM python:3.11-slim

RUN pip install --no-cache-dir psycopg[binary]==3.1.19

WORKDIR /w
COPY seed_pgvector.py .

CMD ["python", "seed_pgvector.py"]
