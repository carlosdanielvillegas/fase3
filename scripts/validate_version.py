#!/usr/bin/env python3
"""
Script de validación y extracción de versión desde pyproject.toml.
Verifica que la versión exista y cumpla con el estándar semántico (SemVer).
Exporta la versión a variables de entorno de GitHub Actions si aplica.
"""
import os
import re
import sys
from pathlib import Path

try:
    import tomllib  # Python 3.11+
except ImportError:
    try:
        import tomli as tomllib  # Python <3.11
    except ImportError:
        import toml as tomllib  # Fallback

SEMVER_REGEX = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-((?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*)(?:\.(?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*))*))?(?:\+([0-9a-zA-Z-]+(?:\.[0-9a-zA-Z-]+)*))?$"
)

def extract_version(pyproject_path: Path) -> str:
    if not pyproject_path.exists():
        raise FileNotFoundError(f"No se encontró pyproject.toml en: {pyproject_path}")

    with open(pyproject_path, "rb") as f:
        data = tomllib.load(f)

    # Buscar versión en [tool.poetry.version] o [project.version]
    version = None
    if "tool" in data and "poetry" in data["tool"]:
        version = data["tool"]["poetry"].get("version")
    elif "project" in data:
        version = data["project"].get("version")

    if not version:
        raise ValueError("No se encontró el campo 'version' en pyproject.toml")

    version = str(version).strip()
    if not SEMVER_REGEX.match(version):
        raise ValueError(
            f"La versión '{version}' no cumple con el estándar de versionado semántico (SemVer: X.Y.Z)"
        )

    return version

def main():
    root_dir = Path(__file__).resolve().parent.parent
    pyproject_path = root_dir / "pyproject.toml"

    try:
        version = extract_version(pyproject_path)
        print(f"[SUCCESS] Versión validada exitosamente: {version}")

        # Exportar a GitHub Actions si está presente
        github_output = os.getenv("GITHUB_OUTPUT")
        if github_output and os.path.exists(github_output):
            with open(github_output, "a", encoding="utf-8") as f:
                f.write(f"version={version}\n")

        github_env = os.getenv("GITHUB_ENV")
        if github_env and os.path.exists(github_env):
            with open(github_env, "a", encoding="utf-8") as f:
                f.write(f"APP_VERSION={version}\n")
                f.write(f"MODEL_VERSION={version}\n")

        # Salida estándar para consumo por pipelines o scripts bash
        print(f"VERSION={version}")
        return 0
    except Exception as e:
        print(f"[ERROR] Error validando pyproject.toml: {e}", file=sys.stderr)
        return 1

if __name__ == "__main__":
    sys.exit(main())
