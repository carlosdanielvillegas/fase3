
import os
import sys
import tomllib
from pathlib import Path


def get_project_version(config):
    """
    Obtiene la versión desde pyproject.toml.
    Soporta Poetry clásico y PEP 621.
    """

    # Formato PEP 621
    version = config.get("project", {}).get("version")

    # Formato Poetry
    if not version:
        version = (
            config.get("tool", {})
            .get("poetry", {})
            .get("version")
        )

    if not version:
        raise ValueError(
            "No se encontró version en [project] "
            "ni en [tool.poetry] de pyproject.toml"
        )

    return str(version)


def main():
    try:
        pyproject_path = Path("pyproject.toml")

        if not pyproject_path.exists():
            raise FileNotFoundError("No existe pyproject.toml")

        with pyproject_path.open("rb") as file:
            config = tomllib.load(file)

        version = get_project_version(config)

        print(f"[SUCCESS] Versión detectada: {version}")

        # Exportar variables para GitHub Actions
        github_env = os.getenv("GITHUB_ENV")

        if github_env:
            with open(github_env, "a", encoding="utf-8") as file:
                file.write(f"APP_VERSION={version}\n")
                file.write(f"MODEL_VERSION={version}\n")

        github_output = os.getenv("GITHUB_OUTPUT")

        if github_output:
            with open(github_output, "a", encoding="utf-8") as file:
                file.write(f"version={version}\n")

        return 0

    except Exception as error:
        print(
            f"[ERROR] Error validando pyproject.toml: {error}",
            file=sys.stderr
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
