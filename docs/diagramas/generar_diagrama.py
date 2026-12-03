"""
Genera el diagrama general del pipeline MLOps v2 (docs/img/pipeline_v2_general.png).

Diagrama como código: cualquier cambio en la arquitectura se hace aquí y se
versiona en Git junto con el README, igual que el resto de la propuesta.

Uso (desde la raíz del repositorio):
    pip install matplotlib
    python docs/diagramas/generar_diagrama.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

SALIDA = Path(__file__).resolve().parents[1] / "img" / "pipeline_v2_general.png"

# Paleta por carril (relleno, borde)
CARRIL = {
    "datos": ("#dbe9f6", "#1f4e79"),
    "modelo": ("#e2f0d9", "#38761d"),
    "cicd": ("#fff2cc", "#9c6500"),
    "operacion": ("#fde9d9", "#b45f06"),
}
LAZO = "#674ea7"

fig, ax = plt.subplots(figsize=(21, 15), dpi=170)
ax.set_xlim(0, 21)
ax.set_ylim(0, 15)
ax.axis("off")
fig.patch.set_facecolor("white")

W, H = 3.2, 1.75
XS = [2.05 + i * 3.8 for i in range(5)]          # columnas 0..4
YS = {"datos": 11.35, "modelo": 8.25, "cicd": 5.15, "operacion": 2.05}
X_DER = XS[4] + W + 0.3                          # margen derecho para el lazo


def caja(col, carril, n, titulo, tecnologias):
    x, y = XS[col], YS[carril]
    relleno, borde = CARRIL[carril]
    ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.02,rounding_size=0.14",
                                fc=relleno, ec=borde, lw=1.8, zorder=2))
    ax.add_patch(plt.Circle((x + 0.02, y + H - 0.02), 0.21, color=borde, zorder=5))
    ax.text(x + 0.02, y + H - 0.02, str(n), ha="center", va="center", color="white",
            fontsize=8.5, weight="bold", zorder=6)
    ax.text(x + W / 2 + 0.1, y + H - 0.32, titulo, ha="center", va="center", fontsize=10.2,
            weight="bold", color=borde, zorder=3)
    ax.text(x + W / 2, y + 0.68, tecnologias, ha="center", va="center", fontsize=7.9,
            color="#2b2b2b", linespacing=1.38, zorder=3)


def flecha(p, q, color="#444444", estilo="-", curva="arc3", ancho=1.7):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=15, lw=ancho,
                                 color=color, linestyle=estilo, connectionstyle=curva,
                                 shrinkA=0, shrinkB=0, zorder=4))


def centro_izq(col, carril):
    return XS[col], YS[carril] + H / 2


def centro_der(col, carril):
    return XS[col] + W, YS[carril] + H / 2


def arriba(col, carril, dx=0.0):
    return XS[col] + W / 2 + dx, YS[carril] + H


def abajo(col, carril, dx=0.0):
    return XS[col] + W / 2 + dx, YS[carril]


# ---------------------------------------------------------------- carriles
etiquetas = {"datos": "1. DATOS", "modelo": "2. MODELADO", "cicd": "3. CI/CD Y\nDESPLIEGUE",
             "operacion": "4. OPERACIÓN"}
for carril, texto in etiquetas.items():
    relleno, borde = CARRIL[carril]
    y = YS[carril] - 0.3
    ax.add_patch(FancyBboxPatch((0.25, y), 20.45, H + 0.6, boxstyle="round,pad=0.0,rounding_size=0.12",
                                fc=relleno, ec="none", alpha=0.28, zorder=0))
    ax.add_patch(FancyBboxPatch((0.25, y), 1.45, H + 0.6, boxstyle="round,pad=0.0,rounding_size=0.12",
                                fc=borde, ec="none", zorder=1))
    ax.text(0.975, y + (H + 0.6) / 2, texto, ha="center", va="center", color="white",
            fontsize=9.8, weight="bold", rotation=90, linespacing=1.1)

# ---------------------------------------------------------------- 1. Datos (izq -> der)
caja(0, "datos", 1, "Fuentes de datos", "HCE de IPS vía HL7 FHIR\nRegistro de enf. huérfanas\nOrphanet + HPO (conocimiento)")
caja(1, "datos", 2, "Ingesta y anonimización", "Airflow (DAG por fuente)\nSeudonimización SHA-256 + sal\nPresidio para texto libre")
caja(2, "datos", 3, "Validación de datos", "Pandera (contratos/esquemas)\nReglas clínicas de rango\nCuarentena de lotes inválidos")
caja(3, "datos", 4, "Procesamiento y features", "pandas / Polars\nMapeo síntomas → HPO, CIE-10\nsklearn Pipeline (reutilizable)")
caja(4, "datos", 5, "Almacenamiento versionado", "S3 / MinIO (Parquet)\nDVC (versión de datasets)\nPostgreSQL (metadatos)")
for c in range(4):
    flecha(centro_der(c, "datos"), centro_izq(c + 1, "datos"))

# Datos -> Modelado (ruta por el espacio entre carriles)
y_gap12 = (YS["datos"] - 0.3 + YS["modelo"] + H + 0.3) / 2 + 0.12
x5 = XS[4] + W / 2
x6 = XS[0] + W / 2
ax.plot([x5, x5], [YS["datos"], y_gap12], color="#444444", lw=1.7, zorder=4)
ax.plot([x5, x6], [y_gap12, y_gap12], color="#444444", lw=1.7, zorder=4)
flecha((x6, y_gap12), arriba(0, "modelo"))
ax.text((x5 + x6) / 2, y_gap12 + 0.08, "dataset versionado (hash DVC) + features",
        ha="center", fontsize=8.3, color="#444444", style="italic")

# ---------------------------------------------------------------- 2. Modelado (izq -> der)
caja(0, "modelo", 6, "Experimentación", "Airflow DAG de entrenamiento\nMLflow Tracking\nOptuna (hiperparámetros)")
caja(1, "modelo", 7, "Modelado dual", "Común: LightGBM/XGBoost\nHuérfanas: similitud HPO\n+ few-shot (PyTorch)")
caja(2, "modelo", 8, "Evaluación y validación", "CV agrupada por paciente\nValidación externa por IPS\nSHAP · Fairlearn · calibración")
caja(3, "modelo", 9, "Registro del modelo", "MLflow Model Registry\nalias champion / challenger\nModel card + aprobación clínica")
caja(4, "modelo", 10, "Empaquetado", "MLflow pyfunc (modelo +\npreprocesamiento) dentro de\nimagen Docker (FastAPI)")
for c in range(4):
    flecha(centro_der(c, "modelo"), centro_izq(c + 1, "modelo"))
# Quality gate: si no aprueba, vuelve a experimentar
flecha(abajo(2, "modelo", -0.55), abajo(1, "modelo", 0.55), color="#38761d", estilo="--",
       curva="arc3,rad=-0.45")
ax.text((XS[1] + XS[2] + W) / 2, YS["modelo"] - 0.92, "no supera quality gate",
        ha="center", fontsize=8, color="#38761d")

# Modelado -> CI/CD
flecha(abajo(4, "modelo"), arriba(4, "cicd"))

# ---------------------------------------------------------------- 3. CI/CD (der -> izq)
caja(4, "cicd", 11, "CI (integración continua)", "GitHub + GitHub Actions\nruff · pytest · pruebas de datos\nTrivy (vulnerabilidades)")
caja(3, "cicd", 12, "Registro de imágenes", "GHCR (ghcr.io)\nEtiqueta = versión SemVer\nFirma con cosign")
caja(2, "cicd", 13, "Staging y aprobación", "Pruebas de humo + carga\nModo sombra (shadow)\nAprobación manual (environment)")
caja(1, "cicd", 14, "Modo servidor / nube", "AWS ECS Fargate + ALB · TLS\nKeycloak (OIDC)\nCanary 10 % → 100 %")
caja(0, "cicd", 15, "Modo local (médico)", "Docker · imagen < 500 MB\nSolo CPU, 8 GB RAM, sin internet\nActualización al reconectar")
for c in (4, 3):
    flecha(centro_izq(c, "cicd"), centro_der(c - 1, "cicd"))
flecha(centro_izq(2, "cicd"), centro_der(1, "cicd"))
flecha(centro_izq(1, "cicd"), centro_der(0, "cicd"))
ax.text((XS[0] + W + XS[1]) / 2, YS["cicd"] + H / 2 + 0.12, "misma\nimagen", ha="center",
        va="bottom", fontsize=7.2, color="#9c6500", linespacing=1.0)

# CI/CD -> Operación
flecha(abajo(0, "cicd"), arriba(0, "operacion"))
flecha(abajo(1, "cicd"), arriba(0, "operacion", 0.9))

# ---------------------------------------------------------------- 4. Operación (izq -> der)
caja(0, "operacion", 16, "Predicción y UI médica", "POST /v2/predecir (JSON)\nUI web + FHIR RiskAssessment\nExplicación + advertencia")
caja(1, "operacion", 17, "Registro de predicciones", "PostgreSQL (sin datos personales)\nversión de modelo + entrada\nRetroalimentación del médico")
caja(2, "operacion", 18, "Monitoreo", "Prometheus + Grafana (servicio)\nEvidently (data/pred. drift)\nDesempeño con etiquetas tardías")
caja(3, "operacion", 19, "Alertas y decisión", "Grafana Alerting → Teams/correo\nUmbrales: PSI > 0,2, ↓ recall\nRevisión del comité clínico")
caja(4, "operacion", 20, "Reentrenamiento", "Disparo: calendario, drift,\ncaída de desempeño o nuevos\ncasos huérfanos confirmados")
for c in range(4):
    flecha(centro_der(c, "operacion"), centro_izq(c + 1, "operacion"))

# Lazo de reentrenamiento: Operación -> Modelado (por el margen derecho)
y_ini = YS["operacion"] + H / 2
y_lazo = y_gap12 - 0.27
ax.plot([XS[4] + W, X_DER], [y_ini, y_ini], color=LAZO, lw=2.1, ls="--", zorder=4)
ax.plot([X_DER, X_DER], [y_ini, y_lazo], color=LAZO, lw=2.1, ls="--", zorder=4)
ax.plot([X_DER, x6 + 0.35], [y_lazo, y_lazo], color=LAZO, lw=2.1, ls="--", zorder=4)
flecha((x6 + 0.35, y_lazo), arriba(0, "modelo", 0.35), color=LAZO, estilo="--", ancho=2.1)
ax.text((x5 + x6) / 2, y_lazo - 0.2, "CT: entrenamiento continuo con datos nuevos etiquetados",
        ha="center", fontsize=8.3, color=LAZO, weight="bold", style="italic")

# ---------------------------------------------------------------- gobernanza
ax.add_patch(FancyBboxPatch((0.25, 0.35), 20.45, 1.05, boxstyle="round,pad=0.02,rounding_size=0.12",
                            fc="#f3f3f3", ec="#7f7f7f", lw=1.3))
ax.text(10.475, 1.07, "GOBERNANZA TRANSVERSAL", ha="center", va="center", fontsize=10.5,
        weight="bold", color="#333333")
ax.text(10.475, 0.7, "Ley 1581 de 2012 · Ley 2015 de 2020 · Git (todo versionado: código, datos, modelos, "
        "infraestructura con Terraform)  ·  Secrets Manager · Auditoría · Supervisión humana: "
        "la decisión final es del médico", ha="center", va="center", fontsize=8.9, color="#333333")

ax.text(10.475, 14.65, "Pipeline MLOps v2 — Predicción de enfermedades comunes y huérfanas a partir de síntomas",
        ha="center", va="center", fontsize=16, weight="bold", color="#1f2d3d")
ax.text(10.475, 14.2, "Flujo principal en serpentina (1 → 20)  ·  líneas punteadas = ciclos de retroalimentación",
        ha="center", va="center", fontsize=9.5, color="#555555", style="italic")

SALIDA.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(SALIDA, bbox_inches="tight", facecolor="white", pad_inches=0.15)
print(f"Diagrama generado: {SALIDA}")
