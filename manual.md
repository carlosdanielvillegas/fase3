# Manual Operativo y Guía de Despliegue en la Nube (AWS Fargate)

## 1. Introducción
Este manual describe el procedimiento para la ejecución local, ejecución de pruebas, contenedorización y despliegue del microservicio de inferencia clínica en **AWS ECS Fargate**.

---

## 2. Ejecución en Entorno Local

### 2.1. Requisitos Previos
- Python 3.9+ o Poetry
- Docker instalado (opcional para ejecución en contenedor)

### 2.2. Instalación de Dependencias
```bash
# Con pip y entorno virtual
python -m venv .venv
source .venv/bin/activate  # En Windows: .venv\Scripts\activate
pip install -r pyproject.toml # o pip install poetry && poetry install
```

### 2.3. Ejecución de Pruebas Automatizadas
```bash
# Pruebas unitarias de código y pruebas de integridad de datos
pytest tests/ -v --cov=src
```

### 2.4. Ejecución del Servidor de Inferencia
```bash
uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload
```
Acceder a la documentación Swagger interactiva en: `http://localhost:8000/docs`

---

## 3. Despliegue en AWS Fargate

### 3.1. Arquitectura de Despliegue
- **Amazon ECR**: Registro privado de contenedores.
- **AWS ECS (Fargate)**: Ejecución serverless sin aprovisionamiento de instancias EC2.
- **Application Load Balancer (ALB)**: Balanceo de carga y terminación SSL/TLS.
- **Amazon CloudWatch**: Centralización de logs y métricas de inferencia.

### 3.2. Paso 1: Autenticación y Push a Amazon ECR
```bash
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin <AWS_ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com

# Etiquetar y subir la imagen
docker tag heart-disease-api:latest <AWS_ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/heart-disease-api:latest
docker push <AWS_ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/heart-disease-api:latest
```

### 3.3. Paso 2: Registro de Task Definition
```bash
aws ecs register-task-definition --cli-input-json file://deploy/gitops/task-definition-fargate.json
```

### 3.4. Paso 3: Creación o Actualización del Servicio ECS
```bash
aws ecs update-service \
    --cluster mlops-production-cluster \
    --service heart-disease-service \
    --task-definition heart-disease-fargate-task \
    --force-new-deployment
```

---

## 4. Monitoreo y Simulación de Tráfico
Para simular el consumo de la API y validar el comportamiento ante outliers:
```bash
python src/simula_consumo.py
```
