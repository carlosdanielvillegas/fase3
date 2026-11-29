# Sistema de Inferencia Clínica Cardiovascular (MLOps Pipeline)
### Arquitectura y Ciclo de Vida de IA alineados al estándar internacional ISO/IEC 23053:2022

![CI/CD Pipeline](https://img.shields.io/badge/CI%2FCD-GitHub%20Actions-blue)
![Quality Gate](https://img.shields.io/badge/Lint-PEP8%20Flake8-brightgreen)
![Coverage](https://img.shields.io/badge/Coverage-93%25-green)
![Deployment](https://img.shields.io/badge/Deployment-AWS%20Fargate-orange)
![Standard](https://img.shields.io/badge/Standard-ISO%2FIEC%2023053%3A2022-purple)

---

## 1. Visión General
Este repositorio alberga la implementación de un sistema de aprendizaje automático de grado clínico diseñado para clasificar el riesgo de enfermedad cardiovascular en pacientes hospitalarios y ambulatorios, empleando el dataset consolidado (1,190 registros).

El desarrollo sigue rigurosamente el estándar **ISO/IEC 23053:2022** (*Framework for Artificial Intelligence (AI) Systems Using Machine Learning (ML)*), cubriendo:
- **Gobernanza y Adquisición de Datos**: Verificación de integridad, esquema y rangos clínicos biológicamente admisibles.
- **Diseño del Pipeline de ML**: Preprocesamiento con `StandardScaler` y ensamble `RandomForestClassifier` sin fuga de datos (*data leakage*).
- **Verificación y Validación Continua**: Pruebas automáticas de código y datos en CI/CD con GitHub Actions.
- **Monitoreo en Producción**: Detección de valores atípicos (*outliers*) e inspección de *Data Drift* mediante la prueba de **Kolmogorov-Smirnov (KS-test)**.
- **Operación y Despliegue Confiable**: Despliegue declarativo GitOps sobre **AWS ECS Fargate**.

---

## 2. Estructura del Repositorio
```
fase3/
├── .github/
│   └── workflows/
│       └── pipeline.yml                    # Lint (PEP 8), pytest (código y datos), build Docker y GitOps
├── deploy/
│   └── gitops/                             # Manifiestos declarativos (staging / prod / AWS Fargate)
├── docs/
│   └── decisions_and_evidence.md           # Justificación de decisiones técnicas y evidencias del pipeline
├── notebooks/
│   ├── 16495a37e1da4eff85d229bab450f6ce/
│   │   └── artifacts/
│   │       ├── confusion_matrix.png        # Gráfica de matriz de confusión del modelo
│   │       └── roc_curve.png               # Curva ROC y valor de AUC registrado
│   ├── Untitled-1.ipynb                    # Notebook de entrenamiento, GridSearchCV y tracking en MLflow
│   └── mlflow.db                           # Base de datos SQLite local para persistencia de MLflow
├── resources/
│   ├── archiv52e/
│   │   └── heart_statlog_cleveland_hungary_final.csv  # Dataset clínico consolidado (1,190 pacientes)
│   └── pkl/
│       └── modelo.pkl                      # Pipeline serializado (StandardScaler + RandomForestClassifier)
├── src/
│   ├── drift_analysis.py                   # Cálculo de Data Drift (KS-test) y evaluación de métricas
│   ├── main.py                             # API REST (FastAPI) con inferencia, detección de outliers y MLflow
│   └── simula_consumo.py                   # Script cliente para simular peticiones normales, outliers y errores
├── tests/
│   ├── test_code.py                        # Pruebas unitarias y de API/drift (pytest)
│   └── test_data.py                        # Pruebas de esquema, nulos y rangos del dataset clínico (pytest)
├── .gitignore                              # Archivos y directorios excluidos del control de versiones
├── Dockerfile                              # Definición de la imagen del contenedor (Python 3.9 + Uvicorn)
├── manual.md                               # Guía operativa y manual de despliegue en la nube (AWS Fargate)
├── poetry.lock                             # Versiones exactas resueltas por Poetry
├── pyproject.toml                          # Dependencias Poetry y configuración de pytest / lint PEP 8
└── README.md                               # Documentación técnica general alineada a ISO/IEC 23053:2022
```

---

## 3. Instrucciones Rápidas de Inicio

### Instalación Local
```bash
# Crear entorno virtual e instalar dependencias
python -m venv .venv
source .venv/bin/activate
pip install poetry
poetry install
```

### Ejecutar Pruebas Automatizadas
```bash
pytest -v
```

### Ejecutar la API
```bash
uvicorn src.main:app --reload --port 8000
```
Swagger UI disponible en: `http://localhost:8000/docs`

### Simular Tráfico
```bash
python src/simula_consumo.py
```
