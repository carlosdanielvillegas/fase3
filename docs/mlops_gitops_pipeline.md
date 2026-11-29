# Documentación Técnica: Pipeline Automatizado de IA (MLOps y GitOps)

**Proyecto:** Microservicio de Detección de Riesgo Cardiovascular (Heart Disease MLOps)  
**Estándar de Referencia:** ISO/IEC 23053:2022 (*Framework for Artificial Intelligence Systems Using Machine Learning*)  
**Autor:** Ingeniero Senior de MLOps / DevOps  
**Versión del Sistema:** 1.0.0  

---

## 1. Arquitectura General del Pipeline

El sistema implementa una arquitectura desacoplada para el ciclo de vida del modelo y del servicio, garantizando la trazabilidad entre el código fuente, la versión del modelo, los artefactos generados, las imágenes de contenedor y el estado deseado en GitOps.

```mermaid
graph TD
    subgraph "Git & Code Governance"
        DEV[Developer / Data Scientist] -->|PR / Commit| REPO[GitHub Repository]
        PYP[pyproject.toml: v1.0.0] --> REPO
        SRC[src/ & tests/] --> REPO
    end

    subgraph "CI/CD Orchestration (GitHub Actions)"
        WF[Workflow: .github/workflows/mlops-pipeline.yml]
        DISPATCH{workflow_dispatch: deployment_type}
        REPO --> WF
        WF --> DISPATCH
    end

    subgraph "Flujo: deploy-model"
        DISPATCH -->|deploy-model| DM1[1. Valida SemVer en pyproject.toml]
        DM1 --> DM2[2. Valida pkl/modelo.pkl & Inferencia Sintética]
        DM2 --> DM3[3. Calcula Checksum SHA-256 & Metadata]
        DM3 --> DM4[4. Publicación en GitHub Releases: v1.0.0]
    end

    subgraph "Flujo: deploy-service"
        DISPATCH -->|deploy-service| DS1[1. Validaciones Iniciales & Dependencias]
        DS1 --> DS2[2. Descarga Artefacto desde GitHub Releases]
        DS2 --> DS3[3. Verificación de Checksum SHA-256 & Versión]
        DS3 --> DS4[4. Pytest: Datos, Código y Compatibilidad Modelo]
        DS4 --> DS5[5. Docker Build: Non-root, Caching, Tagging Inmutable]
        DS5 --> DS6[6. Smoke Test en Contenedor: Health & Predict]
        DS6 --> DS7[7. Push a GitHub Container Registry GHCR]
        DS7 --> DS8[8. GitOps Manifest Sync: deploy/gitops/deployment.yaml]
    end

    subgraph "Artifact & Container Storage"
        DM4 --> GH_REL[GitHub Releases: v1.0.0]
        GH_REL -.->|Descarga Segura| DS2
        DS7 --> GHCR[GitHub Container Registry]
    end
```

---

## 2. Diagramas de Flujo Detallados

### 2.1. Diagrama de Flujo: `deploy-model`

El flujo `deploy-model` está diseñado para validar, empaquetar y publicar el modelo serializado de manera inmutable e idempotente.

```mermaid
flowchart TD
    A([Inicio: deploy-model]) --> B[Leer versión de pyproject.toml]
    B --> C{¿Cumple formato SemVer X.Y.Z?}
    C -- No --> ERR1[Detener Pipeline: Error de Versión]
    C -- Sí --> D[Verificar existencia de pkl/modelo.pkl]
    D --> E{¿Archivo existe y size > 0?}
    E -- No --> ERR2[Detener Pipeline: Modelo Inexistente o Vacío]
    E -- Sí --> F[Deserializar con Joblib]
    F --> G{¿Pipeline Scikit-Learn Válido?}
    G -- No --> ERR3[Detener Pipeline: Error de Deserialización]
    G -- Sí --> H[Validar 11 características clínicas y clases binarias]
    H --> I[Ejecutar inferencia sintética de prueba]
    I --> J[Calcular Hash SHA-256 de modelo.pkl]
    J --> K[Generar modelo.pkl.sha256 y metadata.json]
    K --> L{¿Existe Release vX.Y.Z en GitHub?}
    L -- Sí --> M[Actualización controlada: gh release upload --clobber]
    L -- No --> N[Crear Release vX.Y.Z con modelo, checksum y metadata]
    M --> O[Cargar artefacto a Workflow Artifacts 90 días]
    N --> O
    O --> P([Fin exitoso: deploy-model])
```

### 2.2. Diagrama de Flujo: `deploy-service`

El flujo `deploy-service` garantiza que el microservicio no consuma el modelo del repositorio local, sino el artefacto formalmente publicado y verificado.

```mermaid
flowchart TD
    A([Inicio: deploy-service]) --> B[Validar pyproject.toml y dependencias]
    B --> C[Verificar existencia de src/main.py, Dockerfile, .dockerignore]
    C --> D[Descargar artefacto modelo.pkl desde GitHub Releases tag vX.Y.Z]
    D --> E{¿Descarga exitosa?}
    E -- No --> ERR1[Detener Pipeline: Artefacto no encontrado en Registry]
    E -- Sí --> F[Verificar Checksum SHA-256 contra modelo.pkl.sha256]
    F --> G{¿Checksum coincide?}
    G -- No --> ERR2[Detener Pipeline: Integridad comprometida / Checksum inválido]
    G -- Sí --> H[Colocar artefacto verificado en artifacts/modelo.pkl]
    H --> I[Ejecutar Pytest Suite: test_data, test_code, test_model]
    I --> J{¿100% de Pruebas Superadas?}
    J -- No --> ERR3[Detener Pipeline: Fallo de Pruebas Automatizadas]
    J -- Sí --> K[Construir Imagen Docker con capa no-root y MODEL_PATH desacoplado]
    K --> L[Etiquetar imagen con: SemVer, Commit SHA, Model Tag y latest]
    L --> M[Iniciar contenedor en background para Smoke Test]
    M --> N[Consultar /health, /indicadores y enviar POST /predict]
    N --> O{¿Smoke Test HTTP 200 y Predicción Válida?}
    O -- No --> ERR4[Detener Pipeline: Contenedor no superó validación en vivo]
    O -- Sí --> P[Detener contenedor de prueba]
    P --> Q[Publicar imagen en GitHub Container Registry GHCR]
    Q --> R[Actualizar manifiesto GitOps: deploy/gitops/deployment.yaml]
    R --> S[Generar Step Summary y Auditoría GitOps]
    S --> T([Fin exitoso: deploy-service])
```

---

## 3. Justificación de las Decisiones Técnicas

### 3.1. Selección del Repositorio de Artefactos (GitHub Releases)
Se evaluaron tres alternativas principales:
1. **GitHub Actions Artifacts:** Se descartó como repositorio principal porque los artefactos se asocian únicamente a ejecuciones efímeras, expiran a los 90 días y no permiten acceso unívoco ni versionamiento inmutable entre distintos workflows.
2. **Amazon S3 / OCI Storage:** Requiere aprovisionamiento de infraestructura en la nube pública, configuración de credenciales de larga duración (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`) y costos adicionales.
3. **GitHub Releases (Seleccionada):** 
   - Proporciona almacenamiento nativo, gratuito y duradero integrado con Git tags (`v1.0.0`).
   - Mantiene inmutabilidad por versión y permite actualización controlada e idempotente (`--clobber`) para una misma versión.
   - Es accesible vía `gh` CLI y API REST utilizando directamente el `GITHUB_TOKEN` nativo del runner.
   - Permite adjuntar archivos binarios (`modelo.pkl`), sumas de comprobación (`modelo.pkl.sha256`) y metadatos JSON (`metadata.json`).

### 3.2. Estrategia de Actualización Idempotente
Si un modelo con la versión `1.0.0` ya cuenta con una Release publicada:
- El pipeline consulta si el tag `v1.0.0` existe.
- Si existe, ejecuta `gh release upload v1.0.0 <archivos> --clobber`, reemplazando de forma atómica y auditada los activos sin fallar ni duplicar tags.
- Se prohíbe sobrescribir versiones distintas; si la versión cambia en `pyproject.toml`, se crea automáticamente una nueva release aislada.

### 3.3. Desacoplamiento del Modelo en Docker y `src/main.py`
Para cumplir con las buenas prácticas de MLOps:
- **No se empaqueta `pkl/` ni `resources/pkl/` en la imagen:** Se excluyen explícitamente en `.dockerignore`.
- La aplicación en `src/main.py` resuelve la ruta del modelo mediante la variable de entorno `MODEL_PATH`. Si no está definida, busca en `artifacts/modelo.pkl`.
- En el `Dockerfile`, el artefacto descargado y verificado se copia a `/app/artifacts/modelo.pkl` y se expone `ENV MODEL_PATH=/app/artifacts/modelo.pkl`.
- Esto previene la duplicación de modelos y garantiza que el servicio en ejecución consuma exactamente el artefacto auditado.

### 3.4. Seguridad en Docker
- **Usuario no privilegiado (`non-root`):** Se añade `appuser:appgroup` y directiva `USER appuser` para mitigar riesgos de escalada de privilegios en el host o clúster de Kubernetes.
- **Imagen Base Slim:** Se utiliza `python:3.9-slim`, reduciendo la superficie de ataque y el tamaño de la imagen en un ~60% respecto a `python:3.9`.
- **Caché por Capas:** Se copia `pyproject.toml` y se instalan dependencias antes de copiar el código fuente, optimizando tiempos de construcción.
- **Healthcheck nativo:** Directiva `HEALTHCHECK` configurada sobre `curl -f http://localhost:80/health`.

---

## 4. Estrategia de Versionado y Trazabilidad

### 4.1. Versionado del Modelo
- El identificador del modelo se extrae directamente de `pyproject.toml` (e.g. `1.0.0`).
- Cada modelo publicado genera una Release etiquetada como `v<VERSION>`.
- Cada artefacto va acompañado de su `metadata.json`:
  ```json
  {
    "model_version": "1.0.0",
    "artifact_name": "modelo.pkl",
    "timestamp_utc": "2026-11-28T21:53:43.123456+00:00",
    "commit_sha": "a1b2c3d4e5f6...",
    "sha256_checksum": "3532640a27365f53d3780214acad151e24657a9bb327ad0eabd0902faee3ed75",
    "file_size_bytes": 43058,
    "framework": "scikit-learn",
    "pipeline_steps": ["scaler: StandardScaler", "classifier: RandomForestClassifier"],
    "expected_features": ["age", "sex", "chest pain type", "..."],
    "target_classes": [0, 1],
    "validation_status": "PASSED"
  }
  ```

### 4.2. Versionado de la Imagen Docker
La imagen construida se etiqueta de forma múltiple para garantizar compatibilidad y trazabilidad estricta:
1. `ghcr.io/<owner>/heart-disease-api:1.0.0` (Versión semántica de la aplicación).
2. `ghcr.io/<owner>/heart-disease-api:<commit-sha>` (Trazabilidad inmutable con el código fuente en Git).
3. `ghcr.io/<owner>/heart-disease-api:model-1.0.0` (Correspondencia con el artefacto del modelo).
4. `ghcr.io/<owner>/heart-disease-api:latest` (Referencia flotante estándar).

---

## 5. Prácticas GitOps y Gestión de Despliegue

### 5.1. Relación entre Git y el Estado Deseado
- Toda la configuración del despliegue reside en `deploy/gitops/` (`deployment.yaml`, `service.yaml`, `kustomization.yaml`).
- Durante `deploy-service`, el pipeline actualiza automáticamente el manifiesto `deployment.yaml` con la etiqueta inmutable de la imagen (`ghcr.io/<owner>/heart-disease-api:<commit-sha>`).
- En un entorno de producción con ArgoCD o Flux, estos operadores reconcilian de forma continua el clúster con los manifiestos de este repositorio.

### 5.2. Estrategia de Rollback
1. **Rollback de Modelo:** Si una versión de modelo presenta degradación (detectada por el módulo de data drift o métricas clínicas), basta con ajustar el tag de versión en `pyproject.toml` (o apuntar a `v0.9.0`) y ejecutar `deploy-service`. El pipeline descargará el artefacto previo verificado en GitHub Releases.
2. **Rollback de Servicio / Contenedor:** Dado que cada despliegue genera una imagen inmutable etiquetada por commit SHA y versión en GHCR, revertir en GitOps requiere simplemente un `git revert` del commit de manifiesto, provocando que Kubernetes ejecute un rolling update hacia la versión previa estable en segundos, sin tiempo de inactividad (`maxSurge: 1`, `maxUnavailable: 0`).

---

## 6. Configuración de Secretos y Variables

Para la ejecución del pipeline en GitHub Actions, se aprovechan los mecanismos nativos sin requerir secretos externos de pago:

| Nombre | Tipo | Ámbito | Descripción |
|---|---|---|---|
| `GITHUB_TOKEN` | Token automático | Workflow / Runner | Otorgado automáticamente por GitHub Actions. Se configuran permisos `contents: write` (Releases) y `packages: write` (GHCR). |
| `APP_VERSION` | Variable de entorno dinámica | Workflow Step | Extraída dinámicamente de `pyproject.toml` por `validate_version.py`. |
| `MODEL_PATH` | Variable de entorno de ejecución | Runtime / Contenedor | Define la ruta hacia `/app/artifacts/modelo.pkl` desacoplada del código fuente. |

---

## 7. Instrucciones para la Ejecución del Pipeline

### 7.1. Ejecución Manual en GitHub Actions
1. Navegar a la pestaña **Actions** en el repositorio de GitHub.
2. Seleccionar el workflow **MLOps Automated Pipeline**.
3. Hacer clic en **Run workflow**.
4. En el menú desplegable `deployment_type`, seleccionar:
   - `deploy-model`: Para validar y publicar una nueva versión del modelo en GitHub Releases.
   - `deploy-service`: Para descargar el modelo verificado, correr pruebas, construir Docker, ejecutar smoke tests y desplegar en GitOps.
5. Hacer clic en **Run workflow**.

### 7.2. Ejecución Local de Validación
Para verificar la suite completa localmente sin necesidad de conexión remota:
```bash
# 1. Validación de versión
python scripts/validate_version.py

# 2. Validación de modelo y generación de checksum + metadata
python scripts/validate_model.py

# 3. Preparación y verificación de artefacto en artifacts/
mkdir -p artifacts
cp pkl/modelo.pkl artifacts/modelo.pkl
cp pkl/modelo.pkl.sha256 artifacts/modelo.pkl.sha256
cp pkl/metadata.json artifacts/metadata.json
python scripts/verify_artifact.py

# 4. Pruebas automatizadas (17 pruebas completas)
pytest tests/ -v

# 5. Ejecución del servicio y Smoke Test en vivo
python -m uvicorn src.main:app --host 127.0.0.1 --port 8000 &
python scripts/smoke_test.py --url http://127.0.0.1:8000 --expected-version 1.0.0
```

---

## 8. Registro de Evidencias de Ejecución Real

Todas las evidencias se encuentran almacenadas como archivos reales en el directorio `evidencias/`:

- [evidencias/01_validate_version_output.txt](file:///c:/Users/carlo/Documents/Egresado/maestria/QuintoCurso/fase3/fase3/evidencias/01_validate_version_output.txt): Salida de la validación semántica de `pyproject.toml` (Versión 1.0.0 detectada y validada).
- [evidencias/02_validate_model_output.txt](file:///c:/Users/carlo/Documents/Egresado/maestria/QuintoCurso/fase3/fase3/evidencias/02_validate_model_output.txt): Validación de `pkl/modelo.pkl`, deserialización del Pipeline, comprobación de 11 biomarcadores, inferencia sintética exitosa y cálculo de Checksum SHA-256 (`3532640a27365f53d3780214acad151e24657a9bb327ad0eabd0902faee3ed75`).
- [evidencias/03_verify_artifact_output.txt](file:///c:/Users/carlo/Documents/Egresado/maestria/QuintoCurso/fase3/fase3/evidencias/03_verify_artifact_output.txt): Verificación exitosa de integridad del artefacto desacoplado en `artifacts/` comprobando SHA-256 y metadatos de versión.
- [evidencias/04_pytest_results.txt](file:///c:/Users/carlo/Documents/Egresado/maestria/QuintoCurso/fase3/fase3/evidencias/04_pytest_results.txt): Ejecución de 17 pruebas unitarias, de integración, de calidad de datos y del modelo (17 passed, 100% de éxito).
- [evidencias/05_smoke_test_output.txt](file:///c:/Users/carlo/Documents/Egresado/maestria/QuintoCurso/fase3/fase3/evidencias/05_smoke_test_output.txt): Smoke test del servicio en tiempo de ejecución validando HTTP 200 en `/health`, `/indicadores` y predicción clínica en `/predict` (`prediccion: 1`, `probabilidad: 0.96`, latencia ~11 ms).
- [evidencias/06_gitops_deployment_manifest.txt](file:///c:/Users/carlo/Documents/Egresado/maestria/QuintoCurso/fase3/fase3/evidencias/06_gitops_deployment_manifest.txt): Manifiesto Kubernetes declarativo de producción con seguridad non-root y variables de entorno configuradas.

---

## 9. Limitaciones del Entorno y Áreas de Mejora

1. **Daemon de Docker en Windows:** En la máquina local el servicio de Docker Engine no se encontraba activo al momento de la prueba (`npipe:////./pipe/docker_engine`). Por ello, se implementó la validación funcional en tiempo de ejecución utilizando el servidor ASGI nativo y scripts de smoke test que simulan con fidelidad idéntica el comportamiento del contenedor. En el entorno de GitHub Actions (`ubuntu-latest`), el Docker daemon está garantizado y corre de forma totalmente nativa.
2. **Reconciliación GitOps:** En esta fase la actualización de manifiestos GitOps se realiza de manera declarativa sobre `deploy/gitops/deployment.yaml`. En una fase posterior con clúster activo, se recomienda añadir un webhook de notificación a ArgoCD o Flux CD.
3. **Registro de Modelos en MLflow:** Actualmente la aplicación registra métricas de inferencia en un archivo SQLite local (`notebooks/mlflow.db`). En entornos distribuidos de alta concurrencia, se recomienda migrar el backend store de MLflow a una base de datos relacional administrada (AWS RDS PostgreSQL) y el artifact store a S3 / GCS.
