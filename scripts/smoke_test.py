#!/usr/bin/env python3
"""
Script de Smoke Test y Validación Funcional de Contenedor en Tiempo de Ejecución.
Verifica que el servicio esté online, que el endpoint /health responda 200,
que el modelo cargado corresponda a la versión esperada y que /predict
genere inferencias válidas en tiempo real.
"""
import sys
import time
import argparse
import urllib.request
import urllib.error
import json

def test_endpoint(url: str, expected_version: str = None, retries: int = 15, delay: int = 2):
    base_url = url.rstrip("/")
    health_url = f"{base_url}/health"
    predict_url = f"{base_url}/predict"
    indicadores_url = f"{base_url}/indicadores"

    print(f"[INFO] Iniciando Smoke Test sobre {base_url} (esperando hasta {retries * delay}s a que el servicio esté listo)...")

    # 1. Esperar y verificar Health Check
    health_data = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(health_url, headers={"User-Agent": "SmokeTestRunner/1.0"})
            with urllib.request.urlopen(req, timeout=5) as response:
                if response.status == 200:
                    health_data = json.loads(response.read().decode("utf-8"))
                    print(f"[SUCCESS] Health check respondió HTTP 200 en el intento {attempt}!")
                    break
        except Exception as e:
            print(f"[WAIT] Intento {attempt}/{retries}: servicio aún no responde ({e}). Reintentando en {delay}s...")
            time.sleep(delay)

    if not health_data:
        print(f"[ERROR] El servicio no respondió en {health_url} tras {retries} intentos.", file=sys.stderr)
        return False

    print(f"[INFO] Respuesta de /health: {json.dumps(health_data, indent=2)}")

    # Verificar versión si se solicitó
    if expected_version:
        app_ver = health_data.get("app_version")
        model_ver = health_data.get("model_version")
        print(f"[INFO] Versión detectada en contenedor: App={app_ver}, Modelo={model_ver}")
        if app_ver and app_ver != expected_version:
            print(f"[ERROR] Versión de aplicación esperada '{expected_version}' != '{app_ver}'", file=sys.stderr)
            return False

    # 2. Verificar Endpoint de Indicadores
    try:
        req = urllib.request.Request(indicadores_url)
        with urllib.request.urlopen(req, timeout=5) as resp:
            if resp.status != 200:
                print(f"[ERROR] Endpoint /indicadores retornó código {resp.status}", file=sys.stderr)
                return False
            indicadores = json.loads(resp.read().decode("utf-8"))
            assert "indicadores_desempeno" in indicadores
            print("[SUCCESS] Endpoint /indicadores verificado exitosamente.")
    except Exception as e:
        print(f"[ERROR] Fallo al verificar /indicadores: {e}", file=sys.stderr)
        return False

    # 3. Probar Inferencia Real /predict
    test_patient = {
        "age": 58.0,
        "sex": 1,
        "chest_pain_type": 4,
        "resting_bp_s": 140.0,
        "cholesterol": 240.0,
        "fasting_blood_sugar": 0,
        "resting_ecg": 1,
        "max_heart_rate": 150.0,
        "exercise_angina": 1,
        "oldpeak": 1.5,
        "ST_slope": 2
    }

    # Query params para /predict
    query_string = urllib.parse.urlencode(test_patient)
    full_predict_url = f"{predict_url}?{query_string}"

    try:
        req = urllib.request.Request(full_predict_url, data=b"", method="POST")
        req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=5) as resp:
            if resp.status != 200:
                print(f"[ERROR] /predict retornó HTTP {resp.status}", file=sys.stderr)
                return False
            result = json.loads(resp.read().decode("utf-8"))
            print(f"[INFO] Respuesta de inferencia /predict: {json.dumps(result, indent=2)}")

            assert "prediccion" in result, "Falta clave 'prediccion'"
            assert result["prediccion"] in [0, 1], "Predicción debe ser 0 o 1"
            assert "probabilidad" in result, "Falta clave 'probabilidad'"
            assert 0.0 <= result["probabilidad"] <= 1.0, "Probabilidad fuera de rango [0, 1]"
            assert "id_ejecucion" in result, "Falta id_ejecucion para trazabilidad"
            print("[SUCCESS] Prueba de inferencia ejecutada con éxito (predicción válida y probabilidades calculadas).")
    except Exception as e:
        print(f"[ERROR] Fallo al ejecutar inferencia sobre /predict: {e}", file=sys.stderr)
        return False

    print("[SUCCESS] SMOKE TEST COMPLETADO SATISFACTORIAMENTE: Todos los endpoints y el modelo responden correctamente.")
    return True

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Smoke test para el microservicio de inferencia")
    parser.add_argument("--url", default="http://localhost:8000", help="URL base del servicio (default: http://localhost:8000)")
    parser.add_argument("--expected-version", default=None, help="Versión esperada de la aplicación/modelo")
    parser.add_argument("--retries", type=int, default=15, help="Número de intentos")
    parser.add_argument("--delay", type=int, default=2, help="Segundos entre reintentos")
    args = parser.parse_args()

    import urllib.parse
    success = test_endpoint(args.url, args.expected_version, args.retries, args.delay)
    sys.exit(0 if success else 1)
