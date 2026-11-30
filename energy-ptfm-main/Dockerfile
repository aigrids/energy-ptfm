# API de forecast do Foundational Model (E-Redes / CPES-INESCTec)
# Imagem só com dependências. O código, dados e checkpoints entram por volume
# (ver docker-compose.yml) para não inchar a imagem com ~9 GB de dados.
FROM python:3.12-slim

# curl para o healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# torch CPU (mais leve; não precisa de nvidia-container-toolkit no host)
RUN pip install --no-cache-dir torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# o pacote fm vive em src/ (montado por volume em runtime, por isso não há pip install -e)
ENV PYTHONPATH=/app/src

EXPOSE 8000
CMD ["uvicorn", "fm.api:app", "--host", "0.0.0.0", "--port", "8000"]
