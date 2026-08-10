"""
Script maestro para generar todas las imágenes de los módulos del curso.
Ejecutar desde la raíz del proyecto: python gen_assets.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import statsmodels.api as sm
from pathlib import Path
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import OLSInfluence, variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson

# ─── Paleta de colores coherente con el tema oscuro del sitio ──────────────
DARK = "#0f0f11"
BG_ALT = "#17171b"
BORDER = "#2a2a30"
ACCENT = "#6c7fea"
RED = "#ea6c6c"
TEXT = "#e2e2e8"
TEXT2 = "#8a8a9a"
TEXT3 = "#525260"

plt.rcParams.update({
    "figure.facecolor": DARK,
    "axes.facecolor":   DARK,
    "axes.edgecolor":   BORDER,
    "axes.labelcolor":  TEXT2,
    "xtick.color":      TEXT2,
    "ytick.color":      TEXT2,
    "text.color":       TEXT,
    "grid.color":       BORDER,
    "grid.linestyle":   "--",
    "grid.alpha":       0.5,
    "legend.facecolor": BG_ALT,
    "legend.edgecolor": BORDER,
})

SAVEFIG_KW = dict(dpi=150, bbox_inches="tight", facecolor=DARK)

def save(path):
    plt.savefig(path, **SAVEFIG_KW)
    print(f"  ✓ {path}")
    plt.close()


# ──────────────────────────────────────────────────────────────────────────────
# MÓDULO: visualizacion
# ──────────────────────────────────────────────────────────────────────────────
def gen_visualizacion():
    D = Path("docs/assets/visualizacion")
    D.mkdir(parents=True, exist_ok=True)

    x = np.linspace(-10, 10, 50)
    y1 = 3 * x**3 + x**2 + 10
    y2 = np.sin(x) * 1000

    # --- lineas.png ---
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(x, y1, color=ACCENT, label="y₁ = 3x³ + x² + 10", linestyle="--", marker="o", markersize=3)
    ax.plot(x, y2, color=RED,    label="y₂ = sin(x) × 1000",  linestyle="--", marker="^", markersize=3)
    ax.set_title("Dos funciones graficadas en el mismo eje", fontsize=12)
    ax.set_xlabel("Eje x")
    ax.set_ylabel("Eje y")
    ax.legend()
    ax.grid(True)
    save(D / "lineas.png")

    # --- subplots.png ---
    fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(10, 7))
    fig.suptitle("Subplots: múltiples gráficas en una figura", fontsize=12)

    axes[0, 0].plot(x, y1, color=ACCENT)
    axes[0, 0].set_title("y₁ = 3x³ + x² + 10")
    axes[0, 0].set_xlabel("x")

    axes[0, 1].plot(x, y2, color=RED)
    axes[0, 1].set_title("y₂ = sin(x) × 1000")
    axes[0, 1].set_xlabel("x")

    axes[1, 0].scatter(x, y1, color=ACCENT, s=18)
    axes[1, 0].set_title("y₁ como scatter")

    axes[1, 1].bar(np.arange(10), np.abs(y2[:10]), color=ACCENT, edgecolor=BORDER)
    axes[1, 1].set_title("Primeros 10 valores de |y₂|")

    plt.tight_layout()
    save(D / "subplots.png")

    print("→ visualizacion: OK")


# ──────────────────────────────────────────────────────────────────────────────
# MÓDULO: gradiente
# ──────────────────────────────────────────────────────────────────────────────
def gen_gradiente():
    D = Path("docs/assets/gradiente")
    D.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv("data/csvs/examenes.csv").sample(n=100, random_state=42)
    x = np.array(df["study_hours"])
    y = np.array(df["exam_score"])

    # --- scatter-datos.png ---
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(x, y, color=ACCENT, alpha=0.7, s=30, edgecolors=BORDER, linewidths=0.5)
    ax.set_title("Horas de estudio vs calificación del examen", fontsize=12)
    ax.set_xlabel("Horas de estudio")
    ax.set_ylabel("Calificación")
    ax.grid(True)
    save(D / "scatter-datos.png")

    # --- ecm-pendiente.png ---
    def ecm(m, b, x, y):
        return ((y - (m * x + b)) ** 2).mean()

    b_fijo = 40.0
    pendientes = np.linspace(-5, 15, 200)
    errores = [ecm(m, b_fijo, x, y) for m in pendientes]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(pendientes, errores, color=ACCENT, linewidth=2)
    ax.set_title("ECM según el valor de la pendiente (b = 40 fijo)", fontsize=12)
    ax.set_xlabel("Pendiente m")
    ax.set_ylabel("Error Cuadrático Medio")
    ax.grid(True)
    save(D / "ecm-pendiente.png")

    # --- convergencia.png ---
    def gradiente_paso_m(m, alpha, b, x, y):
        return m - alpha * (2 * (x * (m * x + b - y)).mean())

    def gradiente_paso_b(b, alpha, m, x, y):
        return b - alpha * (2 * (m * x + b - y).mean())

    alpha = 0.01
    m_act, b_act = 0.0, 0.0
    hist_ecm = []
    for _ in range(300):
        hist_ecm.append(ecm(m_act, b_act, x, y))
        m_nuevo = gradiente_paso_m(m_act, alpha, b_act, x, y)
        b_nuevo = gradiente_paso_b(b_act, alpha, m_act, x, y)
        m_act, b_act = m_nuevo, b_nuevo

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Gradiente descendente: convergencia del ECM", fontsize=12)

    axes[0].plot(hist_ecm, color=ACCENT, linewidth=1.5)
    axes[0].set_title("ECM por iteración")
    axes[0].set_xlabel("Iteración")
    axes[0].set_ylabel("ECM")
    axes[0].grid(True)

    x_line = np.linspace(x.min(), x.max(), 100)
    y_line = m_act * x_line + b_act
    axes[1].scatter(x, y, color=TEXT2, alpha=0.5, s=20)
    axes[1].plot(x_line, y_line, color=ACCENT, linewidth=2,
                 label=f"ŷ = {m_act:.2f}x + {b_act:.2f}")
    axes[1].set_title("Recta ajustada por gradiente descendente")
    axes[1].set_xlabel("Horas de estudio")
    axes[1].set_ylabel("Calificación")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    save(D / "convergencia.png")

    print("→ gradiente: OK")


# ──────────────────────────────────────────────────────────────────────────────
# MÓDULO: regresion-simple
# ──────────────────────────────────────────────────────────────────────────────
def gen_regresion_simple():
    D = Path("docs/assets/regresion-simple")
    D.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv("data/csvs/examenes.csv").sample(n=100, random_state=42)
    x = np.array(df["study_hours"])
    y = np.array(df["exam_score"])

    n = len(x)
    m = (n * (x * y).sum() - x.sum() * y.sum()) / (n * (x**2).sum() - x.sum()**2)
    b = (y.sum() - m * x.sum()) / n

    # --- scatter-regresion.png ---
    x_line = np.linspace(x.min(), x.max(), 100)
    y_line = m * x_line + b

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(x, y, color=ACCENT, alpha=0.6, s=28, edgecolors=BORDER, linewidths=0.5, label="Datos reales")
    ax.plot(x_line, y_line, color=RED, linewidth=2, label=f"ŷ = {m:.2f}x + {b:.2f}")
    ax.set_title("Regresión lineal simple: horas de estudio → calificación", fontsize=11)
    ax.set_xlabel("Horas de estudio")
    ax.set_ylabel("Calificación")
    ax.legend()
    ax.grid(True)
    save(D / "scatter-regresion.png")

    # --- ecm-pendiente.png ---
    pendientes = np.linspace(-5, 15, 200)
    errores = [((y - (mi * x + b)) ** 2).mean() for mi in pendientes]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(pendientes, errores, color=ACCENT, linewidth=2)
    ax.axvline(m, color=RED, linestyle="--", linewidth=1.5, label=f"m óptima = {m:.2f}")
    ax.set_title("Función de costo ECM en función de la pendiente", fontsize=11)
    ax.set_xlabel("Pendiente m")
    ax.set_ylabel("ECM")
    ax.legend()
    ax.grid(True)
    save(D / "ecm-pendiente.png")

    print("→ regresion-simple: OK")


# ──────────────────────────────────────────────────────────────────────────────
# MÓDULO: regresion-statsmodels
# ──────────────────────────────────────────────────────────────────────────────
def gen_regresion_statsmodels():
    D = Path("docs/assets/regresion-statsmodels")
    D.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv("data/csvs/examenes.csv").sample(n=100, random_state=42)
    X = np.array(df[["study_hours"]])
    y = np.array(df["exam_score"])

    X_const = sm.add_constant(X)
    model = sm.OLS(y, X_const).fit()
    x_line = np.linspace(X.min(), X.max(), 100)
    y_pred = model.predict(sm.add_constant(x_line))

    # --- scatter-ols.png ---
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(X, y, color=ACCENT, alpha=0.6, s=28, edgecolors=BORDER, linewidths=0.5, label="Datos reales")
    ax.plot(x_line, y_pred, color=RED, linewidth=2, label="Regresión OLS")
    b0, b1 = model.params
    ax.set_title(f"Regresión OLS — ŷ = {b0:.2f} + {b1:.2f}·x   R² = {model.rsquared:.3f}", fontsize=11)
    ax.set_xlabel("Horas de estudio")
    ax.set_ylabel("Calificación")
    ax.legend()
    ax.grid(True)
    save(D / "scatter-ols.png")

    # --- residuos.png ---
    residuos = y - model.predict(X_const)
    y_fitted = model.predict(X_const)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Análisis de residuos del modelo OLS", fontsize=12)

    axes[0].scatter(y_fitted, residuos, color=ACCENT, alpha=0.6, s=24)
    axes[0].axhline(0, color=RED, linestyle="--", linewidth=1.5)
    axes[0].set_xlabel("Valores ajustados ŷ")
    axes[0].set_ylabel("Residuos")
    axes[0].set_title("Residuos vs Valores ajustados")
    axes[0].grid(True)

    axes[1].hist(residuos, bins=20, color=ACCENT, edgecolor=BORDER, linewidth=0.4)
    axes[1].set_xlabel("Residuo")
    axes[1].set_ylabel("Frecuencia")
    axes[1].set_title("Distribución de residuos")
    axes[1].grid(True)

    plt.tight_layout()
    save(D / "residuos.png")

    print("→ regresion-statsmodels: OK")


# ──────────────────────────────────────────────────────────────────────────────
# MÓDULO: regresion-avanzada
# ──────────────────────────────────────────────────────────────────────────────
def gen_regresion_avanzada():
    D = Path("docs/assets/regresion-avanzada")
    D.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv("data/csvs/examenes.csv")
    df_enc = pd.get_dummies(df, columns=["study_method"], dtype=int, drop_first=True)

    var_obj = "exam_score"
    vars_pred = ["study_hours",
                 "study_method_group study",
                 "study_method_mixed",
                 "study_method_online videos",
                 "study_method_self-study"]
    X = np.array(df_enc[vars_pred])
    y = np.array(df_enc[var_obj])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1)
    model = sm.OLS(y_train, X_train).fit()

    # --- predicciones-vs-reales.png ---
    y_pred_test = model.predict(X_test)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Regresión avanzada: predicciones vs valores reales", fontsize=12)

    sample_idx = np.random.RandomState(0).choice(len(y_test), 80, replace=False)
    axes[0].scatter(y_test[sample_idx], y_pred_test[sample_idx],
                    color=ACCENT, alpha=0.5, s=22, edgecolors=BORDER, linewidths=0.3)
    lims = [min(y_test.min(), y_pred_test.min()), max(y_test.max(), y_pred_test.max())]
    axes[0].plot(lims, lims, color=RED, linestyle="--", linewidth=1.5, label="Predicción perfecta")
    axes[0].set_xlabel("Valores reales")
    axes[0].set_ylabel("Predicciones")
    axes[0].set_title("Predicciones vs reales (conjunto test)")
    axes[0].legend()
    axes[0].grid(True)

    residuos = y_test - y_pred_test
    axes[1].hist(residuos, bins=30, color=ACCENT, edgecolor=BORDER, linewidth=0.3)
    axes[1].axvline(0, color=RED, linestyle="--", linewidth=1.5)
    axes[1].set_xlabel("Residuo")
    axes[1].set_ylabel("Frecuencia")
    axes[1].set_title("Distribución de residuos en test")
    axes[1].grid(True)

    plt.tight_layout()
    save(D / "predicciones-vs-reales.png")

    # --- rmse-folds.png ---
    kf = KFold(n_splits=10, shuffle=True, random_state=42)
    rmse_train_list, rmse_test_list = [], []

    for train_idx, test_idx in kf.split(X):
        Xtr, Xte = X[train_idx], X[test_idx]
        ytr, yte = y[train_idx], y[test_idx]
        res = sm.OLS(ytr, Xtr).fit()
        rmse_train_list.append(mean_squared_error(ytr, res.predict(Xtr)) ** 0.5)
        rmse_test_list.append(mean_squared_error(yte, res.predict(Xte)) ** 0.5)

    folds = np.arange(1, 11)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(folds, rmse_train_list, color=ACCENT, marker="o", markersize=5, label="RMSE Train")
    ax.plot(folds, rmse_test_list,  color=RED,   marker="s", markersize=5, label="RMSE Test")
    ax.set_title("RMSE por fold — K-Fold Cross Validation (k=10)", fontsize=11)
    ax.set_xlabel("Fold")
    ax.set_ylabel("RMSE")
    ax.set_xticks(folds)
    ax.legend()
    ax.grid(True)
    save(D / "rmse-folds.png")

    print("→ regresion-avanzada: OK")


# ──────────────────────────────────────────────────────────────────────────────
# MÓDULO: eda
# ──────────────────────────────────────────────────────────────────────────────
def gen_eda():
    D = Path("docs/assets/eda")
    D.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv("data/csvs/examenes.csv")

    # --- scatter-horas-calificacion.png ---
    muestra = df.sample(500, random_state=42)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(muestra["study_hours"], muestra["exam_score"],
               color=ACCENT, alpha=0.45, s=20, edgecolors="none")
    ax.set_title("Horas de estudio vs calificación del examen", fontsize=12)
    ax.set_xlabel("Horas de estudio")
    ax.set_ylabel("Calificación")
    ax.grid(True)
    save(D / "scatter-horas-calificacion.png")

    # --- boxplot-genero.png ---
    generos = ["male", "female", "other"]
    datos_por_genero = [df[df["gender"] == g]["exam_score"].values for g in generos]

    fig, ax = plt.subplots(figsize=(8, 5))
    bp = ax.boxplot(datos_por_genero, patch_artist=True,
                    medianprops=dict(color=RED, linewidth=2),
                    whiskerprops=dict(color=TEXT2),
                    capprops=dict(color=TEXT2),
                    flierprops=dict(marker="o", markersize=3, color=TEXT3, alpha=0.5))
    for patch, color in zip(bp["boxes"], [ACCENT, "#5ecf8a", "#e0a84c"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.set_xticklabels(["Masculino", "Femenino", "Otro"])
    ax.set_title("Distribución de calificaciones por género", fontsize=12)
    ax.set_ylabel("Calificación del examen")
    ax.grid(True, axis="y")
    save(D / "boxplot-genero.png")

    # --- histograma-calificaciones.png ---
    fig, ax = plt.subplots(figsize=(8, 4))
    for g, color, label in [("male", ACCENT, "Masculino"),
                              ("female", RED, "Femenino"),
                              ("other", "#5ecf8a", "Otro")]:
        ax.hist(df[df["gender"] == g]["exam_score"], bins=35,
                alpha=0.5, color=color, label=label, edgecolor="none")
    ax.set_title("Distribución de calificaciones por género", fontsize=12)
    ax.set_xlabel("Calificación")
    ax.set_ylabel("Frecuencia")
    ax.legend()
    ax.grid(True, axis="y")
    save(D / "histograma-calificaciones.png")

    # --- barras-genero.png ---
    conteo = df["gender"].value_counts().reindex(["male", "female", "other"])
    colores = [ACCENT, RED, "#5ecf8a"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(["Masculino", "Femenino", "Otro"], conteo.values,
           color=colores, edgecolor=BORDER, linewidth=0.5)
    ax.set_title("Cantidad de estudiantes por género", fontsize=12)
    ax.set_ylabel("Cantidad")
    ax.grid(True, axis="y")
    save(D / "barras-genero.png")

    # --- heatmap-correlacion.png ---
    categoricas = ["gender", "course", "internet_access", "sleep_quality",
                   "study_method", "facility_rating", "exam_difficulty"]
    df_num = df.drop(columns=categoricas + ["student_id"])
    matriz = df_num.corr()

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(matriz, annot=True, fmt=".2f", cmap="Blues",
                ax=ax, linewidths=0.4, linecolor=BORDER,
                annot_kws={"size": 9},
                cbar_kws={"shrink": 0.8})
    ax.set_title("Matriz de correlación de variables numéricas", fontsize=11)
    plt.tight_layout()
    save(D / "heatmap-correlacion.png")

    print("→ eda: OK")


# ──────────────────────────────────────────────────────────────────────────────
# MÓDULO: pruebas-hipotesis
# ──────────────────────────────────────────────────────────────────────────────
def gen_pruebas_hipotesis():
    D = Path("docs/assets/pruebas-hipotesis")
    D.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv("data/csvs/examenes.csv")

    # --- boxplot-metodos.png ---
    metodos = df["study_method"].unique()
    datos_metodos = [df[df["study_method"] == m]["exam_score"].values for m in metodos]
    labels_metodos = [m.replace(" ", "\n") for m in metodos]

    colores_metodos = [ACCENT, RED, "#5ecf8a", "#e0a84c", "#c07de0"]
    fig, ax = plt.subplots(figsize=(10, 5))
    bp = ax.boxplot(datos_metodos, patch_artist=True,
                    medianprops=dict(color=TEXT, linewidth=2),
                    whiskerprops=dict(color=TEXT2),
                    capprops=dict(color=TEXT2),
                    flierprops=dict(marker="o", markersize=2, color=TEXT3, alpha=0.3))
    for patch, color in zip(bp["boxes"], colores_metodos):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.set_xticklabels(labels_metodos, fontsize=9)
    ax.set_title("Distribución de calificaciones por método de estudio\n(Prueba ANOVA)", fontsize=11)
    ax.set_ylabel("Calificación del examen")
    ax.grid(True, axis="y")
    save(D / "boxplot-metodos.png")

    # --- tabla-contingencias.png ---
    tabla = pd.crosstab(df["gender"], df["study_method"])
    tabla.index = ["Femenino", "Masculino", "Otro"]

    fig, ax = plt.subplots(figsize=(9, 4))
    sns.heatmap(tabla, annot=True, fmt="d", cmap="Blues",
                ax=ax, linewidths=0.4, linecolor=BORDER,
                annot_kws={"size": 10},
                cbar_kws={"shrink": 0.8})
    ax.set_title("Tabla de contingencias: género × método de estudio\n(Prueba Chi cuadrada)", fontsize=11)
    ax.set_xlabel("Método de estudio")
    ax.set_ylabel("Género")
    plt.tight_layout()
    save(D / "tabla-contingencias.png")

    print("→ pruebas-hipotesis: OK")


# ──────────────────────────────────────────────────────────────────────────────
# MÓDULO: problemas-regresion
# ──────────────────────────────────────────────────────────────────────────────
def gen_problemas_regresion():
    D = Path("docs/assets/problemas-regresion")
    D.mkdir(parents=True, exist_ok=True)

    rng = np.random.RandomState(42)
    n = 200

    # --- residuos-nolinealidad.png ---
    # Datos sintéticos con relación cuadrática
    x_nl = np.linspace(0, 10, n)
    y_nl = 2 * x_nl + 0.5 * x_nl**2 + rng.normal(0, 4, n)

    X_lin = sm.add_constant(x_nl)
    m_lin = sm.OLS(y_nl, X_lin).fit()

    X_poly = sm.add_constant(np.column_stack([x_nl, x_nl**2]))
    m_poly = sm.OLS(y_nl, X_poly).fit()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("No-linealidad: residuos vs valores ajustados", fontsize=12)

    axes[0].scatter(m_lin.fittedvalues, m_lin.resid,
                    color=ACCENT, alpha=0.5, s=18, edgecolors="none")
    axes[0].axhline(0, color=RED, linestyle="--", linewidth=1.5)
    axes[0].set_title("Modelo lineal — patrón en arco")
    axes[0].set_xlabel("Valores ajustados ŷ")
    axes[0].set_ylabel("Residuos")
    axes[0].grid(True)

    axes[1].scatter(m_poly.fittedvalues, m_poly.resid,
                    color=ACCENT, alpha=0.5, s=18, edgecolors="none")
    axes[1].axhline(0, color=RED, linestyle="--", linewidth=1.5)
    axes[1].set_title("Modelo cuadrático — scatter sin patrón")
    axes[1].set_xlabel("Valores ajustados ŷ")
    axes[1].set_ylabel("Residuos")
    axes[1].grid(True)

    plt.tight_layout()
    save(D / "residuos-nolinealidad.png")

    # --- correlacion-errores.png ---
    # Panel izquierdo: residuos autocorrelacionados (caminata aleatoria)
    # Panel derecho: residuos independientes (ruido blanco)
    resid_corr = np.cumsum(rng.normal(0, 1, n)) * 0.3
    resid_indep = rng.normal(0, 1, n)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Correlación de errores: residuos en orden de observación", fontsize=12)

    dw_corr = durbin_watson(resid_corr)
    axes[0].plot(np.arange(n), resid_corr, color=ACCENT, linewidth=0.8, alpha=0.8)
    axes[0].axhline(0, color=RED, linestyle="--", linewidth=1.5)
    axes[0].set_title(f"Residuos autocorrelacionados  (DW = {dw_corr:.2f})")
    axes[0].set_xlabel("Índice de observación")
    axes[0].set_ylabel("Residuo")
    axes[0].grid(True)

    dw_indep = durbin_watson(resid_indep)
    axes[1].plot(np.arange(n), resid_indep, color=ACCENT, linewidth=0.8, alpha=0.8)
    axes[1].axhline(0, color=RED, linestyle="--", linewidth=1.5)
    axes[1].set_title(f"Residuos independientes  (DW = {dw_indep:.2f})")
    axes[1].set_xlabel("Índice de observación")
    axes[1].set_ylabel("Residuo")
    axes[1].grid(True)

    plt.tight_layout()
    save(D / "correlacion-errores.png")

    # --- heterocedasticidad.png ---
    # Datos sintéticos: varianza crece con x
    x_h = np.linspace(1, 10, n)
    y_h = 3 * x_h + rng.normal(0, 1, n) * x_h   # heterocedasticidad: σ ∝ x

    X_h = sm.add_constant(x_h)
    m_h = sm.OLS(y_h, X_h).fit()

    y_log = np.log(y_h - y_h.min() + 1)
    m_hlog = sm.OLS(y_log, X_h).fit()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Heterocedasticidad: varianza no constante de residuos", fontsize=12)

    axes[0].scatter(m_h.fittedvalues, m_h.resid,
                    color=ACCENT, alpha=0.5, s=18, edgecolors="none")
    axes[0].axhline(0, color=RED, linestyle="--", linewidth=1.5)
    axes[0].set_title("Escala original — patrón de embudo")
    axes[0].set_xlabel("Valores ajustados ŷ")
    axes[0].set_ylabel("Residuos")
    axes[0].grid(True)

    axes[1].scatter(m_hlog.fittedvalues, m_hlog.resid,
                    color=ACCENT, alpha=0.5, s=18, edgecolors="none")
    axes[1].axhline(0, color=RED, linestyle="--", linewidth=1.5)
    axes[1].set_title("Tras transformación log — varianza estable")
    axes[1].set_xlabel("Valores ajustados ŷ")
    axes[1].set_ylabel("Residuos")
    axes[1].grid(True)

    plt.tight_layout()
    save(D / "heterocedasticidad.png")

    # --- outliers.png ---
    df = pd.read_csv("data/csvs/examenes.csv").sample(n=100, random_state=42)
    X_o = sm.add_constant(np.array(df["study_hours"]))
    y_o = np.array(df["exam_score"])

    # Modelo sin outliers
    m_clean = sm.OLS(y_o, X_o).fit()

    # Inyectar dos outliers
    y_out = y_o.copy()
    y_out[0]  = y_o.mean() + 4 * y_o.std()
    y_out[10] = y_o.mean() - 4 * y_o.std()
    m_out = sm.OLS(y_out, X_o).fit()

    # Residuos estudentizados del modelo con outliers
    infl = OLSInfluence(m_out)
    r_stud = infl.resid_studentized_external

    x_vals = df["study_hours"].values
    x_line = np.linspace(x_vals.min(), x_vals.max(), 100)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Outliers: impacto en la recta de regresión", fontsize=12)

    axes[0].scatter(x_vals, y_o, color=TEXT2, alpha=0.5, s=20, edgecolors="none", label="Datos normales")
    axes[0].scatter(x_vals[[0, 10]], y_out[[0, 10]],
                    color=RED, s=80, marker="*", zorder=5, label="Outliers")
    axes[0].plot(x_line, m_clean.params[0] + m_clean.params[1] * x_line,
                 color=ACCENT, linewidth=2, label="Sin outliers")
    axes[0].plot(x_line, m_out.params[0] + m_out.params[1] * x_line,
                 color=RED, linewidth=2, linestyle="--", label="Con outliers")
    axes[0].set_title("Efecto de dos outliers en la recta")
    axes[0].set_xlabel("Horas de estudio")
    axes[0].set_ylabel("Calificación")
    axes[0].legend(fontsize=8)
    axes[0].grid(True)

    axes[1].scatter(np.arange(len(r_stud)), r_stud,
                    color=ACCENT, alpha=0.6, s=20, edgecolors="none")
    axes[1].axhline( 3, color=RED, linestyle="--", linewidth=1.5, label="|r| = 3")
    axes[1].axhline(-3, color=RED, linestyle="--", linewidth=1.5)
    outlier_idx = np.where(np.abs(r_stud) > 3)[0]
    axes[1].scatter(outlier_idx, r_stud[outlier_idx],
                    color=RED, s=60, zorder=5)
    axes[1].set_title("Residuos estudentizados")
    axes[1].set_xlabel("Índice de observación")
    axes[1].set_ylabel("Residuo estudentizado")
    axes[1].legend(fontsize=8)
    axes[1].grid(True)

    plt.tight_layout()
    save(D / "outliers.png")

    # --- leverage.png ---
    X_lev = sm.add_constant(np.array(df["study_hours"]))
    y_lev = np.array(df["exam_score"])
    m_lev = sm.OLS(y_lev, X_lev).fit()
    infl_lev = OLSInfluence(m_lev)
    h_vals = infl_lev.hat_matrix_diag

    p = 1   # un predictor
    n_lev = len(y_lev)
    umbral = 2 * (p + 1) / n_lev
    alto = h_vals > umbral

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Alto leverage: puntos con posición inusual en X", fontsize=12)

    axes[0].scatter(x_vals[~alto], y_lev[~alto],
                    color=ACCENT, alpha=0.6, s=22, edgecolors="none", label="Normal")
    axes[0].scatter(x_vals[alto], y_lev[alto],
                    color=RED, s=50, zorder=5, label=f"Alto leverage (h > {umbral:.2f})")
    axes[0].set_title("Puntos de alto leverage resaltados")
    axes[0].set_xlabel("Horas de estudio")
    axes[0].set_ylabel("Calificación")
    axes[0].legend(fontsize=8)
    axes[0].grid(True)

    axes[1].scatter(np.arange(n_lev), h_vals,
                    color=ACCENT, alpha=0.6, s=18, edgecolors="none")
    axes[1].axhline(umbral, color=RED, linestyle="--", linewidth=1.5,
                    label=f"Umbral 2(p+1)/n = {umbral:.2f}")
    axes[1].scatter(np.where(alto)[0], h_vals[alto],
                    color=RED, s=50, zorder=5)
    axes[1].set_title("Estadístico h_ii por observación")
    axes[1].set_xlabel("Índice de observación")
    axes[1].set_ylabel("h_ii (leverage)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True)

    plt.tight_layout()
    save(D / "leverage.png")

    # --- colinealidad.png ---
    df_full = pd.read_csv("data/csvs/examenes.csv").sample(n=500, random_state=7)
    x_sh = df_full["study_hours"].values
    x_ca = df_full["class_attendance"].values
    x_sl = df_full["sleep_hours"].values
    y_c  = df_full["exam_score"].values

    r = np.corrcoef(x_sh, x_ca)[0, 1]

    vars_multi = ["study_hours", "class_attendance", "sleep_hours"]
    X_vif = sm.add_constant(np.column_stack([x_sh, x_ca, x_sl]))
    vif_vals = [
        variance_inflation_factor(X_vif, i + 1)
        for i in range(len(vars_multi))
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Colinealidad: predictores correlacionados", fontsize=12)

    axes[0].scatter(x_sh, x_ca, color=ACCENT, alpha=0.3, s=15, edgecolors="none")
    axes[0].set_title(f"Horas de estudio vs Asistencia  (r = {r:.2f})")
    axes[0].set_xlabel("Horas de estudio")
    axes[0].set_ylabel("Asistencia a clase (%)")
    axes[0].grid(True)
    axes[0].text(0.05, 0.92, f"r = {r:.2f}", transform=axes[0].transAxes,
                 fontsize=12, color=RED, fontweight="bold")

    labels_short = ["study_hours", "class_attend.", "sleep_hours"]
    colors_vif = [RED if v > 10 else ACCENT for v in vif_vals]
    bars = axes[1].barh(labels_short, vif_vals, color=colors_vif,
                        edgecolor=BORDER, linewidth=0.5)
    axes[1].axvline(10, color=RED, linestyle="--", linewidth=1.5, label="VIF = 10")
    axes[1].axvline(5,  color=TEXT2, linestyle=":", linewidth=1.2, label="VIF = 5")
    for bar, v in zip(bars, vif_vals):
        axes[1].text(v + 0.1, bar.get_y() + bar.get_height() / 2,
                     f"{v:.1f}", va="center", fontsize=10)
    axes[1].set_title("Factor de Inflación de Varianza (VIF)")
    axes[1].set_xlabel("VIF")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, axis="x")

    plt.tight_layout()
    save(D / "colinealidad.png")

    print("→ problemas-regresion: OK")


# ──────────────────────────────────────────────────────────────────────────────
# MÓDULO: regresion-logistica
# ──────────────────────────────────────────────────────────────────────────────
def gen_regresion_logistica():
    D = Path("docs/assets/regresion-logistica")
    D.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv("data/csvs/examenes.csv")
    df["aprueba"] = (df["exam_score"] >= 60).astype(int)
    x = df["study_hours"].values
    y = df["aprueba"].values

    def sigmoide(z):
        return 1 / (1 + np.exp(-z))

    def logistic_loss(y_real, y_pred):
        y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
        return -np.mean(y_real * np.log(y_pred) + (1 - y_real) * np.log(1 - y_pred))

    # --- sigmoide.png ---
    z = np.linspace(-10, 10, 200)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(z, sigmoide(z), color=ACCENT, linewidth=2.5)
    ax.axhline(0.5, color=TEXT3, linestyle=":", linewidth=1)
    ax.axvline(0, color=TEXT3, linestyle=":", linewidth=1)
    ax.scatter([0], [0.5], color=RED, zorder=5, s=40)
    ax.set_title("Función sigmoide  f(z) = 1 / (1 + e⁻ᶻ)", fontsize=12)
    ax.set_xlabel("z = mx + b")
    ax.set_ylabel("f(z)")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True)
    save(D / "sigmoide.png")

    # --- costo-ramas.png ---
    f = np.linspace(1e-4, 1 - 1e-4, 400)
    costo_y1 = -np.log(f)
    costo_y0 = -np.log(1 - f)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(f, costo_y1, color="#5ecf8a", linewidth=2.2, label="y = 1   →   −log(f(x))")
    ax.plot(f, costo_y0, color=ACCENT, linewidth=2.2, label="y = 0   →   −log(1 − f(x))")
    ax.set_ylim(0, 6)
    ax.set_xlabel("f(x) → ŷ  (predicción)")
    ax.set_ylabel("Costo")
    ax.set_title("Costo de cada observación según su clase real", fontsize=12)
    ax.legend()
    ax.grid(True)
    save(D / "costo-ramas.png")

    # --- costo-busqueda-b.png (réplica de la celda vista en clase) ---
    m_fijo = 4
    busqueda_b = np.linspace(-50, 50, 500)
    costos = [logistic_loss(y, sigmoide(m_fijo * x + b)) for b in busqueda_b]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(busqueda_b, costos, color=ACCENT, linewidth=2)
    ax.set_title(f"Log Loss en función de b  (m = {m_fijo} fijo)", fontsize=12)
    ax.set_xlabel("b")
    ax.set_ylabel("Costo (logistic loss)")
    ax.grid(True)
    save(D / "costo-busqueda-b.png")

    # --- comparacion-logistic-ecm.png ---
    costos_ecm = [((y - sigmoide(m_fijo * x + b)) ** 2).mean() for b in busqueda_b]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("¿Por qué no usar el ECM sobre la sigmoide?", fontsize=12)

    axes[0].plot(busqueda_b, costos, color=ACCENT, linewidth=2)
    axes[0].set_title("Log Loss")
    axes[0].set_xlabel("b")
    axes[0].set_ylabel("Costo")
    axes[0].grid(True)

    axes[1].plot(busqueda_b, costos_ecm, color=RED, linewidth=2)
    axes[1].set_title("ECM")
    axes[1].set_xlabel("b")
    axes[1].set_ylabel("Costo")
    axes[1].grid(True)

    plt.tight_layout()
    save(D / "comparacion-logistic-ecm.png")

    # --- convergencia-gradiente.png ---
    def grad_m(m, b, alpha):
        y_pred = sigmoide(m * x + b)
        return m - alpha * (-(1 / len(x)) * ((y - y_pred) * x).sum())

    def grad_b(m, b, alpha):
        y_pred = sigmoide(m * x + b)
        return b - alpha * (-(1 / len(x)) * (y - y_pred).sum())

    m_act, b_act, alpha = 0.0, 0.0, 0.1
    historial = []
    for _ in range(2000):
        y_pred = sigmoide(m_act * x + b_act)
        historial.append(logistic_loss(y, y_pred))
        m_nuevo = grad_m(m_act, b_act, alpha)
        b_nuevo = grad_b(m_act, b_act, alpha)
        m_act, b_act = m_nuevo, b_nuevo

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Gradiente descendente: regresión logística", fontsize=12)

    axes[0].plot(historial, color=ACCENT, linewidth=1.5)
    axes[0].set_title("Log Loss por iteración")
    axes[0].set_xlabel("Iteración")
    axes[0].set_ylabel("Log Loss")
    axes[0].grid(True)

    x_line = np.linspace(x.min(), x.max(), 200)
    axes[1].scatter(x, y, color=TEXT2, alpha=0.25, s=14, label="Datos (aprueba)")
    axes[1].plot(x_line, sigmoide(m_act * x_line + b_act), color=RED, linewidth=2.2,
                 label=f"ŷ = σ({m_act:.2f}x + {b_act:.2f})")
    axes[1].axhline(0.5, color=TEXT3, linestyle=":", linewidth=1)
    axes[1].set_title("Sigmoide ajustada")
    axes[1].set_xlabel("Horas de estudio")
    axes[1].set_ylabel("Probabilidad de aprobar")
    axes[1].legend(fontsize=8)
    axes[1].grid(True)

    plt.tight_layout()
    save(D / "convergencia-gradiente.png")

    # --- trayectoria-b.png (descenso sobre la curva de costo, m fijo) ---
    m_fijo = 4
    busqueda_b2 = np.linspace(-100, 100, 500)
    costos_b2 = [logistic_loss(y, sigmoide(m_fijo * x + b)) for b in busqueda_b2]

    b_act, alpha = 100.0, 0.25
    costos_iter, historial_b = [], []
    for _ in range(5000):
        y_pred = sigmoide(m_fijo * x + b_act)
        costos_iter.append(logistic_loss(y, y_pred))
        historial_b.append(b_act)
        b_act = b_act - alpha * np.mean(y_pred - y)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.suptitle("Trayectoria del descenso de gradiente (m = 4 fijo, b₀ = 100)", fontsize=12)

    axes[0].plot(busqueda_b2, costos_b2, color=TEXT2, linewidth=1.5, label="Curva de costo")
    axes[0].scatter(historial_b, costos_iter, color=RED, s=8, alpha=0.6, label="Pasos del descenso")
    axes[0].set_xlabel("b")
    axes[0].set_ylabel("Costo")
    axes[0].legend(fontsize=8)
    axes[0].grid(True)

    axes[1].plot(range(len(costos_iter)), costos_iter, color=ACCENT, linewidth=1.5)
    axes[1].set_xlabel("Iteración")
    axes[1].set_ylabel("Costo")
    axes[1].set_title("Convergencia", fontsize=11)
    axes[1].grid(True)

    plt.tight_layout()
    save(D / "trayectoria-b.png")

    # --- efecto-learning-rate.png (m y b actualizándose juntos, mismo punto de partida) ---
    escenarios = [
        ("Muy pequeño (α=0.01) — casi no avanza", 0.01, 300, ACCENT),
        ("Adecuado (α=0.25) — converge", 0.25, 3000, ACCENT),
        ("Muy grande (α=2) — oscila, no converge", 2.0, 200, RED),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle("Efecto del learning rate sobre la convergencia (m₀=4, b₀=100)", fontsize=12)

    for ax, (titulo, alpha_i, iters_i, color_i) in zip(axes, escenarios):
        m_i, b_i = 4.0, 100.0
        costos_i = []
        for _ in range(iters_i):
            y_pred = sigmoide(m_i * x + b_i)
            costos_i.append(logistic_loss(y, y_pred))
            grad_m = np.mean((y_pred - y) * x)
            grad_b = np.mean(y_pred - y)
            m_i = m_i - alpha_i * grad_m
            b_i = b_i - alpha_i * grad_b
        ax.plot(range(iters_i), costos_i, color=color_i, linewidth=1.3)
        ax.set_title(titulo, fontsize=10)
        ax.set_xlabel("Iteración")
        ax.set_ylabel("Costo")
        ax.grid(True)

    plt.tight_layout()
    save(D / "efecto-learning-rate.png")

    # --- contorno-superficie.png (m y b optimizándose juntos) ---
    espacio_m = np.linspace(-15, 10, 120)
    espacio_b = np.linspace(-100, 100, 120)
    MM, BB = np.meshgrid(espacio_m, espacio_b)
    Z = np.zeros_like(MM)
    for i in range(MM.shape[0]):
        for j in range(MM.shape[1]):
            Z[i, j] = logistic_loss(y, sigmoide(MM[i, j] * x + BB[i, j]))

    m_act, b_act, alpha = 4.0, 100.0, 1.0
    hist_m, hist_b, hist_costo = [], [], []
    for _ in range(5000):
        y_pred = sigmoide(m_act * x + b_act)
        hist_costo.append(logistic_loss(y, y_pred))
        hist_m.append(m_act)
        hist_b.append(b_act)
        grad_m = np.mean((y_pred - y) * x)
        grad_b = np.mean(y_pred - y)
        m_act = m_act - alpha * grad_m
        b_act = b_act - alpha * grad_b

    fig = plt.figure(figsize=(13, 5.5))
    fig.suptitle("Costo J(m, b): curvas de nivel alargadas por falta de normalización", fontsize=12)

    ax1 = fig.add_subplot(1, 2, 1)
    cont = ax1.contourf(MM, BB, Z, levels=30, cmap="viridis")
    ax1.contour(MM, BB, Z, levels=30, colors="white", linewidths=0.3, alpha=0.4)
    ax1.plot(hist_m, hist_b, color=RED, linewidth=1, marker="o", markersize=1.5)
    ax1.scatter([hist_m[0]], [hist_b[0]], color="white", s=70, edgecolors="black", zorder=5, label="Inicio")
    ax1.scatter([hist_m[-1]], [hist_b[-1]], color=RED, s=140, marker="*", edgecolors="black", zorder=5, label="Convergencia")
    ax1.set_xlabel("m")
    ax1.set_ylabel("b")
    ax1.legend(fontsize=8)

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    ax2.plot_surface(MM, BB, Z, cmap="viridis", alpha=0.6, linewidth=0, antialiased=True)
    ax2.plot(hist_m, hist_b, hist_costo, color=RED, linewidth=1.3, marker="o", markersize=1.5)
    ax2.set_xlabel("m")
    ax2.set_ylabel("b")
    ax2.set_zlabel("Costo")

    plt.tight_layout()
    save(D / "contorno-superficie.png")

    # --- logistic-vs-ecm-completo.png (optimizando m y b con ambas funciones de costo) ---
    def ecm_loss(y_real, y_pred):
        return np.mean((y_real - y_pred) ** 2)

    def entrena(costo_fn, m0, b0, alpha, iters):
        m_i, b_i = m0, b0
        historial = []
        for _ in range(iters):
            y_pred = sigmoide(m_i * x + b_i)
            historial.append(costo_fn(y, y_pred))
            grad_m = np.mean((y_pred - y) * x)
            grad_b = np.mean(y_pred - y)
            m_i = m_i - alpha * grad_m
            b_i = b_i - alpha * grad_b
        return historial, m_i, b_i

    hist_ll, m_ll, b_ll = entrena(logistic_loss, 4.0, 100.0, 0.25, 2000)
    hist_ecm, m_ecm, b_ecm = entrena(ecm_loss, 4.0, 100.0, 0.25, 2000)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.suptitle("Log Loss vs ECM optimizando m y b en conjunto", fontsize=12)

    axes[0].plot(hist_ll, color=ACCENT, linewidth=1.5)
    axes[0].set_title(f"Log Loss  →  m={m_ll:.2f}, b={b_ll:.2f}", fontsize=10)
    axes[0].set_xlabel("Iteración")
    axes[0].set_ylabel("Costo")
    axes[0].grid(True)

    axes[1].plot(hist_ecm, color=RED, linewidth=1.5)
    axes[1].set_title(f"ECM  →  m={m_ecm:.2f}, b={b_ecm:.2f}", fontsize=10)
    axes[1].set_xlabel("Iteración")
    axes[1].set_ylabel("Costo")
    axes[1].grid(True)

    plt.tight_layout()
    save(D / "logistic-vs-ecm-completo.png")

    print("→ regresion-logistica: OK")


# ──────────────────────────────────────────────────────────────────────────────
# MÓDULO: interpretacion-logistica
# ──────────────────────────────────────────────────────────────────────────────
def gen_interpretacion_logistica():
    D = Path("docs/assets/interpretacion-logistica")
    D.mkdir(parents=True, exist_ok=True)

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import MinMaxScaler

    VERDE = "#5ecf8a"
    NARANJA = "#e0a458"

    df = pd.read_csv("data/csvs/examenes.csv")
    df["aprueba"] = (df["exam_score"] >= 60).astype(int)
    X = df[["study_hours"]].values
    y = df["aprueba"].values

    modelo = LogisticRegression().fit(X, y)
    m = modelo.coef_[0][0]
    b = modelo.intercept_[0]

    horas = np.linspace(0, 8, 400)
    logit = m * horas + b
    odds = np.exp(logit)
    proba = 1 / (1 + np.exp(-logit))
    frontera = -b / m

    # --- tres-escalas.png ---
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4))
    fig.suptitle("El mismo modelo visto en tres escalas", fontsize=12)

    axes[0].plot(horas, logit, color=ACCENT, linewidth=2.2)
    axes[0].axhline(0, color=TEXT3, linestyle=":", linewidth=1)
    axes[0].set_title("log-odds (logit) — se SUMA", fontsize=10.5)
    axes[0].set_ylabel("ln(odds) = mx + b")
    axes[0].annotate(f"cada hora  +{m:.2f}", xy=(5.2, m * 5.2 + b),
                     xytext=(0.6, 2.1), color=TEXT2, fontsize=9,
                     arrowprops=dict(arrowstyle="->", color=TEXT3, lw=1))

    axes[1].plot(horas, odds, color=NARANJA, linewidth=2.2)
    axes[1].axhline(1, color=TEXT3, linestyle=":", linewidth=1)
    axes[1].set_title("odds — se MULTIPLICA", fontsize=10.5)
    axes[1].set_ylabel("odds = e^(mx+b)")
    axes[1].annotate(f"cada hora  ×{np.exp(m):.2f}", xy=(6.2, np.exp(m * 6.2 + b)),
                     xytext=(0.4, 20), color=TEXT2, fontsize=9,
                     arrowprops=dict(arrowstyle="->", color=TEXT3, lw=1))

    axes[2].plot(horas, proba, color=VERDE, linewidth=2.2)
    axes[2].axhline(0.5, color=TEXT3, linestyle=":", linewidth=1)
    axes[2].axvline(frontera, color=RED, linestyle="--", linewidth=1.2)
    axes[2].set_title("probabilidad — ni suma ni multiplica", fontsize=10.5)
    axes[2].set_ylabel("P(aprueba | horas)")
    axes[2].set_ylim(-0.03, 1.03)
    axes[2].annotate(f"x* = {frontera:.2f} h", xy=(frontera, 0.5),
                     xytext=(4.3, 0.22), color=TEXT2, fontsize=9,
                     arrowprops=dict(arrowstyle="->", color=TEXT3, lw=1))

    for ax in axes:
        ax.set_xlabel("Horas de estudio")
        ax.grid(True)

    plt.tight_layout()
    save(D / "tres-escalas.png")

    # --- odds-probabilidad.png ---
    p_grid = np.linspace(0.001, 0.97, 400)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    fig.suptitle("Odds y probabilidad: dos formas de decir lo mismo", fontsize=12)

    axes[0].plot(p_grid, p_grid / (1 - p_grid), color=NARANJA, linewidth=2.2)
    axes[0].axhline(1, color=TEXT3, linestyle=":", linewidth=1)
    for pv, txt in [(0.5, "p = 0.50\nodds = 1  (1 a 1)"),
                    (0.75, "p = 0.75\nodds = 3  (3 a 1)"),
                    (0.90, "p = 0.90\nodds = 9  (9 a 1)")]:
        axes[0].scatter([pv], [pv / (1 - pv)], color=RED, s=38, zorder=5)
        axes[0].annotate(txt, xy=(pv, pv / (1 - pv)), xytext=(pv - 0.42, pv / (1 - pv) + 2.2),
                         color=TEXT2, fontsize=8.5,
                         arrowprops=dict(arrowstyle="->", color=TEXT3, lw=1))
    axes[0].set_xlabel("Probabilidad  p")
    axes[0].set_ylabel("odds = p / (1 − p)")
    axes[0].set_title("De probabilidad a odds", fontsize=10.5)
    axes[0].set_ylim(0, 16)
    axes[0].grid(True)

    o_grid = np.linspace(0.001, 16, 400)
    axes[1].plot(o_grid, o_grid / (1 + o_grid), color=VERDE, linewidth=2.2)
    axes[1].axhline(0.5, color=TEXT3, linestyle=":", linewidth=1)
    o0 = np.exp(b)
    axes[1].scatter([o0], [o0 / (1 + o0)], color=RED, s=38, zorder=5)
    axes[1].annotate(f"odds = {o0:.3f}  →  p = {o0/(1+o0)*100:.2f}%\n(0 horas de estudio)",
                     xy=(o0, o0 / (1 + o0)), xytext=(2.0, 0.16),
                     color=TEXT2, fontsize=8.5,
                     arrowprops=dict(arrowstyle="->", color=TEXT3, lw=1))
    axes[1].set_xlabel("odds")
    axes[1].set_ylabel("p = odds / (1 + odds)")
    axes[1].set_title("De odds a probabilidad", fontsize=10.5)
    axes[1].set_ylim(0, 1.03)
    axes[1].grid(True)

    plt.tight_layout()
    save(D / "odds-probabilidad.png")

    # --- odds-multiplicativo.png ---
    h_int = np.arange(0, 8)
    odds_int = np.exp(m * h_int + b)

    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.bar(h_int, odds_int, color=NARANJA, edgecolor=BORDER, width=0.6, zorder=3)
    ax.set_yscale("log")
    ax.axhline(1, color=TEXT3, linestyle=":", linewidth=1.2)
    ax.text(-0.42, 1.12, "odds = 1  (p = 50 %)", color=TEXT3, fontsize=8, ha="left")
    for i in range(len(h_int) - 1):
        ax.annotate("", xy=(h_int[i + 1], odds_int[i + 1]), xytext=(h_int[i], odds_int[i]),
                    arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1.2))
    ax.set_ylim(odds_int[0] * 0.45, odds_int[-1] * 3.4)
    ax.text(0.03, 0.94, f"cada paso de 1 hora multiplica los odds por  e^{m:.4f} = {np.exp(m):.2f}",
            transform=ax.transAxes, color=TEXT, fontsize=9.5)
    for xi, oi in zip(h_int, odds_int):
        ax.text(xi, oi * 1.25, f"{oi:.2f}", ha="center", color=TEXT2, fontsize=8)
    ax.set_xlabel("Horas de estudio")
    ax.set_ylabel("odds de aprobar (escala log)")
    ax.set_title("En escala de odds el efecto es multiplicativo, no aditivo", fontsize=12)
    ax.grid(True, axis="y", zorder=0)
    save(D / "odds-multiplicativo.png")

    # --- efecto-marginal.png ---
    p_int = 1 / (1 + np.exp(-(m * h_int + b)))
    deltas = np.diff(p_int) * 100
    centros = h_int[:-1] + 0.5

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3))
    fig.suptitle("El efecto de una hora extra NO es constante", fontsize=12)

    axes[0].plot(horas, proba, color=VERDE, linewidth=2.2)
    axes[0].scatter(h_int, p_int, color=RED, s=30, zorder=5)
    for xi, pi in zip(h_int, p_int):
        axes[0].text(xi + 0.08, pi - 0.055, f"{pi*100:.1f}%", color=TEXT2, fontsize=8)
    axes[0].axhline(0.5, color=TEXT3, linestyle=":", linewidth=1)
    axes[0].axvline(frontera, color=RED, linestyle="--", linewidth=1)
    axes[0].set_xlabel("Horas de estudio")
    axes[0].set_ylabel("P(aprueba)")
    axes[0].set_title("Probabilidad estimada por hora", fontsize=10.5)
    axes[0].set_ylim(-0.03, 1.03)
    axes[0].grid(True)

    axes[1].bar(centros, deltas, color=ACCENT, edgecolor=BORDER, width=0.72, zorder=3)
    axes[1].axhline(m / 4 * 100, color=RED, linestyle="--", linewidth=1.4,
                    label=f"cota máxima  m/4 = {m/4*100:.2f} pp")
    for c, d in zip(centros, deltas):
        axes[1].text(c, d + 0.5, f"{d:.1f}", ha="center", color=TEXT2, fontsize=8)
    axes[1].set_xlabel("Tramo de una hora  (de x a x+1)")
    axes[1].set_ylabel("Δ probabilidad (puntos porcentuales)")
    axes[1].set_title("Ganancia de cada hora adicional", fontsize=10.5)
    axes[1].set_ylim(0, m / 4 * 100 + 4)
    axes[1].legend(fontsize=8)
    axes[1].grid(True, axis="y", zorder=0)

    plt.tight_layout()
    save(D / "efecto-marginal.png")

    # --- coeficientes-escalado.png ---
    sc_z = StandardScaler().fit(X)
    mod_z = LogisticRegression().fit(sc_z.transform(X), y)
    m_z, b_z = mod_z.coef_[0][0], mod_z.intercept_[0]
    mu, sd = sc_z.mean_[0], sc_z.scale_[0]

    sc_mm = MinMaxScaler().fit(X)
    mod_mm = LogisticRegression().fit(sc_mm.transform(X), y)
    m_mm, b_mm = mod_mm.coef_[0][0], mod_mm.intercept_[0]
    lo, hi = X.min(), X.max()

    etiquetas = ["Sin escalar", "Z-score", "Min-Max"]
    entrenados = [m, m_z, m_mm]
    revertidos = [m, m_z / sd, m_mm / (hi - lo)]
    pos = np.arange(3)

    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.bar(pos - 0.19, entrenados, width=0.36, color=RED, edgecolor=BORDER,
           label="m tal como sale del entrenamiento", zorder=3)
    ax.bar(pos + 0.19, revertidos, width=0.36, color=VERDE, edgecolor=BORDER,
           label="m devuelto a la escala original", zorder=3)
    for i in range(3):
        ax.text(pos[i] - 0.19, entrenados[i] + 0.12, f"{entrenados[i]:.3f}",
                ha="center", color=TEXT2, fontsize=8.5)
        ax.text(pos[i] + 0.19, revertidos[i] + 0.12, f"{revertidos[i]:.3f}",
                ha="center", color=TEXT2, fontsize=8.5)
    ax.axhline(m, color=TEXT3, linestyle=":", linewidth=1.2)
    ax.text(-0.52, m_mm * 1.12, f"línea punteada: m sin escalar = {m:.3f}", color=TEXT3, fontsize=8, ha="left")
    ax.set_ylim(0, max(entrenados) * 1.22)
    ax.set_xticks(pos)
    ax.set_xticklabels(etiquetas)
    ax.set_ylabel("Coeficiente m")
    ax.set_title("Escalar cambia el coeficiente — revertirlo lo devuelve a horas de estudio", fontsize=11.5)
    ax.legend(fontsize=8.5)
    ax.grid(True, axis="y", zorder=0)
    save(D / "coeficientes-escalado.png")

    print("→ interpretacion-logistica: OK")


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Generando imágenes para todos los módulos...\n")
    gen_visualizacion()
    gen_gradiente()
    gen_regresion_simple()
    gen_regresion_statsmodels()
    gen_regresion_avanzada()
    gen_eda()
    gen_pruebas_hipotesis()
    gen_problemas_regresion()
    gen_regresion_logistica()
    gen_interpretacion_logistica()
    print("\nListo. Todas las imágenes generadas.")
