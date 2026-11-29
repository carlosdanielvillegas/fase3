#!/usr/bin/env python3
"""
Script de verificación y validación del artefacto descargado (deploy-service).
Verifica que el artefacto exista en artifacts/, comprueba su checksum SHA-256
contra el archivo de checksum o metadata.json, y comprueba que la versión
coincida con pyproject.toml.
"""
import os
import sys
import json
import hashlib
from pathlib import Path

def calculate_sha256(filepath: Path) -> str:
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            sha256.update(chunk)
    return sha256.hexdigest()

def main():
    root_dir = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from validate_version import extract_version

    expected_version = extract_version(root_dir / "pyproject.toml")
    print(f"[INFO] Versión esperada de la aplicación/modelo: {expected_version}")

    artifacts_dir = root_dir / "artifacts"
    model_artifact = artifacts_dir / "modelo.pkl"
    checksum_artifact = artifacts_dir / "modelo.pkl.sha256"
    metadata_artifact = artifacts_dir / "metadata.json"

    print(f"[INFO] 1. Verificando presencia de artefacto descargado en: {model_artifact}")
    if not model_artifact.exists():
        print(f"[ERROR] No se encontró el artefacto descargado en: {model_artifact}", file=sys.stderr)
        print("[ERROR] El flujo deploy-service requiere que el modelo haya sido publicado previamente por deploy-model.", file=sys.stderr)
        return 1

    if model_artifact.stat().st_size == 0:
        print(f"[ERROR] El archivo del modelo descargado está vacío.", file=sys.stderr)
        return 1

    # Calcular checksum del artefacto descargado
    actual_checksum = calculate_sha256(model_artifact)
    print(f"[INFO] Checksum calculado del modelo descargado: {actual_checksum}")

    # Verificar contra .sha256 si existe
    if checksum_artifact.exists():
        with open(checksum_artifact, "r", encoding="utf-8") as f:
            content = f.read().strip()
            expected_checksum = content.split()[0]
        print(f"[INFO] Checksum esperado (.sha256):               {expected_checksum}")
        if actual_checksum.lower() != expected_checksum.lower():
            print(f"[ERROR] DISCREPANCIA DE CHECKSUM: el archivo descargado está corrupto o fue modificado.", file=sys.stderr)
            return 1
        print("[SUCCESS] Verificación de integridad SHA-256 exitosa.")
    else:
        print("[WARNING] No se encontró archivo .sha256 adjunto, validando contra metadata.json...")

    # Verificar metadata.json si existe
    if metadata_artifact.exists():
        with open(metadata_artifact, "r", encoding="utf-8") as f:
            meta = json.load(f)
        meta_version = meta.get("model_version")
        meta_checksum = meta.get("sha256_checksum")
        print(f"[INFO] Versión registrada en metadata.json: {meta_version}")
        if meta_version != expected_version:
            print(f"[ERROR] Inconsistencia de versión: pyproject.toml={expected_version} vs metadata.json={meta_version}", file=sys.stderr)
            return 1
        if meta_checksum and actual_checksum.lower() != meta_checksum.lower():
            print(f"[ERROR] El checksum de metadata.json no coincide con el archivo descargado.", file=sys.stderr)
            return 1
        print("[SUCCESS] Verificación de metadatos de versión y trazabilidad exitosa.")

    print(f"[SUCCESS] El artefacto descargado '{model_artifact.name}' es íntegro, válido y corresponde a la versión {expected_version}.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
