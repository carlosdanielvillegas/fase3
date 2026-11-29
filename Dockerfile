# =====================================================================
# Dockerfile para Microservicio de Inferencia Clínica Cardiovascular
# Optimizado para MLOps, seguridad (non-root) y aprovechamiento de caché
# =====================================================================

FROM python:3.11-slim

# Evitar generación de bytecode y habilitar unbuffered logs
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH="/app/artifacts/modelo.pkl" \
    PORT=80

WORKDIR /app

# Crear usuario y grupo sin privilegios de root (Principio de Menor Privilegio)
RUN groupadd -r appgroup && useradd -r -g appgroup -d /app -s /sbin/nologin appuser

# Instalar curl para healthchecks y herramientas mínimas
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Instalar dependencias en capa separada para aprovechar caché de Docker
COPY pyproject.toml /app/
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
    fastapi==0.104.1 \
    uvicorn==0.24.0 \
    pydantic==2.5.0 \
    scikit-learn==1.3.2 \
    pandas==2.1.3 \
    scipy==1.11.4 \
    joblib==1.3.2 \
    mlflow==2.8.1

# Copiar código fuente respetando estructura src/
COPY src/ /app/src/

# Copiar base de datos SQLite de MLflow
COPY notebooks/mlflow.db /app/notebooks/mlflow.db

# Copiar el modelo descargado y verificado (desacoplado del repo)
COPY artifacts/ /app/artifacts/

# Asignar permisos al usuario no root
RUN chown -R appuser:appgroup /app

# Ejecutar como usuario no root
USER appuser

EXPOSE 80

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:80/health || exit 1

CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "80"]
