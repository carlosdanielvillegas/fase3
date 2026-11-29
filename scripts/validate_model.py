#!/usr/bin/env python3
"""
Script de validación y empaquetado del modelo serializado (deploy-model).
Realiza comprobaciones de integridad, deserialización, estructura de pipeline,
cálculo de SHA-256 y generación de metadata.json para trazabilidad MLOps.
"""
import os
import sys
import json
import hashlib
import datetime
import subprocess
from pathlib import Path
import joblib
import pandas as pd
import numpy as np

EXPECTED_FEATURES = [
    "age", "sex", "chest pain type", "resting bp s", "cholesterol",
    "fasting blood sugar", "resting ecg", "max heart rate",
    "exercise angina", "oldpeak", "ST slope"
]

def calculate_sha256(filepath: Path) -> str:
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            sha256.update(chunk)
    return sha256.hexdigest()

def get_git_commit_sha() -> str:
    env_sha = os.getenv("GITHUB_SHA")
    if env_sha:
        return env_sha
    try:
        res = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return res.stdout.strip()
    except Exception:
        return "local-uncommitted"

def get_version() -> str:
    from validate_version import extract_version
    root_dir = Path(__file__).resolve().parent.parent
    return extract_version(root_dir / "pyproject.toml")

def validate_model_file(model_path: Path):
    print(f"[INFO] 1. Verificando existencia de archivo de modelo: {model_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"El archivo del modelo no existe en: {model_path}")

    file_size = model_path.stat().st_size
    print(f"[INFO] 2. Verificando tamaño del archivo: {file_size} bytes")
    if file_size == 0:
        raise ValueError(f"El archivo del modelo está vacío (0 bytes): {model_path}")

    print(f"[INFO] 3. Deserializando artefacto con joblib...")
    try:
        model = joblib.load(model_path)
    except Exception as e:
        raise ValueError(f"Fallo crítico al deserializar el modelo: {e}")

    print(f"[INFO]    Tipo de modelo detectado: {type(model).__name__}")

    # Validaciones estructurales del estimador/pipeline
    if not hasattr(model, "predict"):
        raise TypeError("El artefacto deserializado no implementa el método 'predict'")
    if not hasattr(model, "predict_proba"):
        raise TypeError("El artefacto deserializado no implementa el método 'predict_proba'")

    # Inspeccionar pasos si es Pipeline
    pipeline_steps = []
    if hasattr(model, "steps"):
        pipeline_steps = [f"{step_name}: {type(step_obj).__name__}" for step_name, step_obj in model.steps]
        print(f"[INFO]    Pasos del Pipeline: {pipeline_steps}")

    # Validar número de características
    n_features = getattr(model, "n_features_in_", None)
    print(f"[INFO] 4. Validando dimensionalidad de entrada: n_features_in_ = {n_features}")
    if n_features is not None and n_features != len(EXPECTED_FEATURES):
        raise ValueError(f"Dimensión inesperada: se esperaban {len(EXPECTED_FEATURES)} características, pero el modelo requiere {n_features}")

    # Validación funcional con inferencia sintética
    print("[INFO] 5. Ejecutando inferencia sintética de prueba...")
    sample_data = pd.DataFrame([[
        52.0, 1, 3, 130.0, 220.0, 0, 1, 155.0, 0, 0.5, 2
    ]], columns=EXPECTED_FEATURES)

    pred = model.predict(sample_data)
    proba = model.predict_proba(sample_data)

    print(f"[INFO]    Predicción obtenida: {pred[0]}")
    print(f"[INFO]    Probabilidades obtenidas: {proba[0]}")

    if pred[0] not in [0, 1]:
        raise ValueError(f"Salida de predicción inválida (se esperaba clase 0 o 1, se obtuvo {pred[0]})")
    if not np.isclose(np.sum(proba[0]), 1.0, atol=1e-5):
        raise ValueError(f"La suma de probabilidades no es 1.0: {proba[0]}")

    print("[SUCCESS] Todas las validaciones del modelo concluyeron satisfactoriamente.")
    return model, file_size, pipeline_steps

def main():
    root_dir = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(Path(__file__).resolve().parent))

    # Identificar ruta de modelo (priorizando pkl/modelo.pkl según especificación)
    model_path = root_dir / "pkl" / "modelo.pkl"
    if not model_path.exists():
        fallback = root_dir / "resources" / "pkl" / "modelo.pkl"
        if fallback.exists():
            model_path = fallback

    try:
        version = get_version()
        model, file_size, pipeline_steps = validate_model_file(model_path)

        # Generar Checksum SHA-256
        checksum = calculate_sha256(model_path)
        print(f"[INFO] Checksum SHA-256 del modelo: {checksum}")

        # Guardar archivo checksum junto al modelo
        sha256_file = model_path.with_name(f"{model_path.name}.sha256")
        with open(sha256_file, "w", encoding="utf-8") as f:
            f.write(f"{checksum}  {model_path.name}\n")
        print(f"[INFO] Archivo de checksum generado en: {sha256_file}")

        # Generar metadata.json para trazabilidad MLOps completa
        commit_sha = get_git_commit_sha()
        timestamp_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()

        metadata = {
            "model_version": version,
            "artifact_name": model_path.name,
            "timestamp_utc": timestamp_utc,
            "commit_sha": commit_sha,
            "sha256_checksum": checksum,
            "file_size_bytes": file_size,
            "framework": "scikit-learn",
            "pipeline_steps": pipeline_steps,
            "expected_features": EXPECTED_FEATURES,
            "target_classes": [0, 1],
            "validation_status": "PASSED"
        }

        metadata_file = model_path.with_name("metadata.json")
        with open(metadata_file, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        print(f"[INFO] Metadatos de artefacto guardados en: {metadata_file}")

        # Exportar a GitHub Actions si aplica
        github_output = os.getenv("GITHUB_OUTPUT")
        if github_output and os.path.exists(github_output):
            with open(github_output, "a", encoding="utf-8") as f:
                f.write(f"model_version={version}\n")
                f.write(f"model_checksum={checksum}\n")
                f.write(f"model_path={model_path}\n")

        print("[SUCCESS] deploy-model validación completada con éxito.")
        return 0
    except Exception as e:
        print(f"[ERROR] Error durante la validación del modelo: {e}", file=sys.stderr)
        return 1

if __name__ == "__main__":
    sys.exit(main())
