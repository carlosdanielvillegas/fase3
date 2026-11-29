
#!/usr/bin/env python3
"""
Script de validación y extracción de versión desde pyproject.toml.

Busca la versión en este orden:
1. [project].version       (PEP 621)
2. [tool.poetry].version   (Poetry)
3. version                 (raíz; compatibilidad con archivos existentes)

Verifica que la versión cumpla con SemVer y exporta variables
de entorno para GitHub Actions.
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
        import toml

        class TomlCompat:
            @staticmethod
            def load(file):
                return toml.load(file)

        tomllib = TomlCompat()


SEMVER_REGEX = re.compile(
    r"^(0|[1-9]\d*)\."
    r"(0|[1-9]\d*)\."
    r"(0|[1-9]\d*)"
    r"(?:-((?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*)"
    r"(?:\.(?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*))*))?"
    r"(?:\+([0-9a-zA-Z-]+(?:\.[0-9a-zA-Z-]+)*))?$"
)


def extract_version(pyproject_path: Path) -> str:
    """Extrae y valida la versión del proyecto."""

    if not pyproject_path.is_file():
        raise FileNotFoundError(
            f"No se encontró pyproject.toml en: {pyproject_path}"
        )

    with pyproject_path.open("rb") as file:
        data = tomllib.load(file)

    # Buscar en las ubicaciones soportadas.
    candidates = [
        ("[project].version", data.get("project", {}).get("version")),
        (
            "[tool.poetry].version",
            data.get("tool", {}).get("poetry", {}).get("version"),
        ),
        ("raíz del archivo (version)", data.get("version")),
    ]

    version = None
    version_source = None

    for source, value in candidates:
        if isinstance(value, str) and value.strip():
            version = value.strip()
            version_source = source
            break

    if version is None:
        raise ValueError(
            "No se encontró una versión válida. "
            "Se buscaron los campos [project].version, "
            "[tool.poetry].version y version en la raíz."
        )

    # Validación SemVer.
    if not SEMVER_REGEX.fullmatch(version):
        raise ValueError(
            f"La versión '{version}' encontrada en {version_source} "
            "no cumple con SemVer (formato esperado: X.Y.Z)."
        )

    print(f"[INFO] Fuente de versión: {version_source}")

    return version


def export_github_variables(version: str) -> None:
    """Exporta variables para los siguientes pasos de GitHub Actions."""

    github_output = os.getenv("GITHUB_OUTPUT")
    if github_output:
        with open(github_output, "a", encoding="utf-8") as file:
            file.write(f"version={version}\n")

    github_env = os.getenv("GITHUB_ENV")
    if github_env:
        with open(github_env, "a", encoding="utf-8") as file:
            file.write(f"APP_VERSION={version}\n")
            file.write(f"MODEL_VERSION={version}\n")


def main() -> int:
    # Estructura esperada:
    # proyecto/
    # ├── pyproject.toml
    # └── scripts/
    #     └── validate_version.py

    root_dir = Path(__file__).resolve().parent.parent
    pyproject_path = root_dir / "pyproject.toml"

    try:
        print("=== VALIDACIONES INICIALES DEL SERVICIO ===")

        version = extract_version(pyproject_path)

        export_github_variables(version)

        print(f"[SUCCESS] Versión validada exitosamente: {version}")
        print(f"VERSION={version}")

        return 0

    except Exception as error:
        print(
            f"[ERROR] Error validando pyproject.toml: {error}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
