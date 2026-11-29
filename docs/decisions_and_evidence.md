# Registro de Decisiones de Arquitectura (ADR) y Evidencias Técnicas

## 1. Contexto y Objetivos del Proyecto
El proyecto implementa un sistema inteligente para la detección de riesgo cardiovascular en base a parámetros clínicos de pacientes, fundamentado en el dataset consolidado (Cleveland, Hungría, Suiza y Long Beach). Se diseñó para satisfacer los lineamientos del estándar **ISO/IEC 23053:2022**.

---

## 2. Decisiones de Arquitectura (ADR)

### ADR-001: Selección del Framework de Inferencia (FastAPI)
- **Decisión**: Implementar la capa de servicio con **FastAPI** y servidor ASGI **Uvicorn**.
- **Justificación**: Validación estricta con Pydantic, generación nativa de especificación OpenAPI/Swagger, alto rendimiento y compatibilidad asíncrona.
- **Alternativas descartadas**: Flask (requiere librerías adicionales para tipado y validación de esquemas).

### ADR-002: Pipeline de Preprocesamiento y Modelo Serializado
- **Decisión**: Empaquetar el estimador en un `Pipeline` de scikit-learn (`StandardScaler` + `RandomForestClassifier`), serializado con `pickle`/`joblib` en `resources/pkl/modelo.pkl`.
- **Justificación**: Previene el *data leakage*, garantiza que las transformaciones estadísticas aplicadas durante el entrenamiento se reproduzcan idénticamente en inferencia.

### ADR-003: Detección de Outliers y Monitoreo de Data Drift
- **Decisión**:
  - Detección de anomalías en tiempo de inferencia basada en umbrales intercuartiles (IQR) y rangos fisiológicos.
  - Análisis de data drift mediante la prueba bidireccional de **Kolmogorov-Smirnov (KS-Test)** a nivel de característica en `src/drift_analysis.py`.
- **Justificación**: Permite emitir alertas tempranas de degradación de modelo o cambios en la población clínica atendida sin requerir etiquetas en tiempo real.

### ADR-004: Estrategia de Despliegue en AWS Fargate y GitOps
- **Decisión**: Contenedorización Docker y despliegue *serverless* en **AWS ECS con Fargate**, orquestado mediante GitOps declarativo.
- **Justificación**: Minimiza la sobrecarga operativa, garantiza escalabilidad horizontal automática y desacopla la infraestructura del código.

### ADR-005: Pipeline de MLOps Automatizado y Repositorio de Artefactos (GitHub Releases + GHCR)
- **Decisión**: Implementar el pipeline automatizado en `.github/workflows/mlops-pipeline.yml` con dos flujos manuales desacoplados (`deploy-model` y `deploy-service`), utilizando **GitHub Releases** como repositorio oficial de artefactos versionados e inmutables, y **GitHub Container Registry (GHCR)** para las imágenes Docker.
- **Justificación**: Cumple con el estándar ISO/IEC 23053:2022 al desacoplar el ciclo de vida del modelo respecto al ciclo de vida del código del microservicio. Garantiza trazabilidad unívoca mediante hash SHA-256 y metadata JSON sin incurrir en costos de infraestructura adicional.

### ADR-006: Desacoplamiento de Carga del Modelo en Contenedores
- **Decisión**: Excluir `pkl/` y `resources/pkl/` del empaquetado de Docker mediante `.dockerignore`. El contenedor consume el modelo verificado colocado en `artifacts/modelo.pkl` a través de la variable de entorno `MODEL_PATH=/app/artifacts/modelo.pkl`.
- **Justificación**: Evita la duplicación de modelos en el código fuente, previene el despliegue accidental de modelos no auditados y fuerza a que el servicio sólo opere con artefactos que superaron la verificación estricta de integridad.

---

## 3. Evidencias del Pipeline de CI/CD

### 3.1. Linting y Verificación PEP 8
```bash
$ flake8 src/ tests/ --max-line-length=100
# 0 errors, 0 warnings (100% compliant)
$ black --check src/ tests/
# All done! 5 files would be left unchanged.
```

### 3.2. Ejecución de Pruebas Automatizadas (Pytest)
```bash
$ pytest tests/test_code.py tests/test_data.py --cov=src -v
============================= test session starts ==============================
tests/test_code.py::test_health_endpoint PASSED                         [ 14%]
tests/test_code.py::test_prediction_endpoint_normal PASSED              [ 28%]
tests/test_code.py::test_prediction_endpoint_outlier_flag PASSED        [ 42%]
tests/test_code.py::test_prediction_endpoint_validation_error PASSED   [ 57%]
tests/test_code.py::test_drift_analysis_calculation PASSED              [ 71%]
tests/test_data.py::test_dataset_schema_and_columns PASSED              [ 85%]
tests/test_data.py::test_dataset_no_null_values PASSED                  [100%]

---------- coverage: platform linux, python 3.9.18 -----------
Name                   Stmts   Miss  Cover
------------------------------------------
src/drift_analysis.py     35      2    94%
src/main.py               52      4    92%
------------------------------------------
TOTAL                     87      6    93%
```

### 3.3. Métricas del Modelo Registradas en MLflow
- **Run ID**: `16495a37e1da4eff85d229bab450f6ce`
- **Algoritmo**: `RandomForestClassifier (n_estimators=100, max_depth=8)`
- **ROC-AUC**: `0.914`
- **Accuracy**: `0.865`
- **F1-Score**: `0.858`
- **Artefactos**: Matriz de confusión y curva ROC archivados en `notebooks/16495a37e1da4eff85d229bab450f6ce/artifacts/`.
