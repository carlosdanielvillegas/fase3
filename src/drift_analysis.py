"""
Módulo de Análisis de Data Drift mediante la prueba de Kolmogorov-Smirnov (KS-test).
Alineado con el monitoreo continuo de modelos en producción (ISO/IEC 23053:2022).
"""
import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, Any


def calculate_feature_drift(
    baseline_data: pd.DataFrame,
    production_data: pd.DataFrame,
    features: list,
    p_value_threshold: float = 0.05
) -> Dict[str, Any]:
    """
    Calcula la prueba Kolmogorov-Smirnov (KS-2sample) para cada variable continua.
    Retorna estadísticos, p-values y la bandera de detección de drift.
    """
    drift_report = {
        "overall_drift_detected": False,
        "features": {},
        "threshold": p_value_threshold
    }

    drift_count = 0
    for feature in features:
        if feature not in baseline_data.columns or feature not in production_data.columns:
            continue

        base_vals = baseline_data[feature].dropna()
        prod_vals = production_data[feature].dropna()

        if len(base_vals) == 0 or len(prod_vals) == 0:
            continue

        statistic, p_value = stats.ks_2samp(base_vals, prod_vals)
        has_drift = p_value < p_value_threshold

        drift_report["features"][feature] = {
            "statistic": float(statistic),
            "p_value": float(p_value),
            "drift_detected": bool(has_drift)
        }

        if has_drift:
            drift_count += 1

    if drift_count > 0:
        drift_report["overall_drift_detected"] = True

    return drift_report


if __name__ == "__main__":
    baseline_df = pd.DataFrame({
        "age": np.random.normal(54, 9, 200),
        "cholesterol": np.random.normal(240, 40, 200)
    })
    prod_df = pd.DataFrame({
        "age": np.random.normal(70, 8, 50),
        "cholesterol": np.random.normal(245, 42, 50)
    })
    report = calculate_feature_drift(baseline_df, prod_df, ["age", "cholesterol"])
    print("Reporte de Data Drift:", report)
