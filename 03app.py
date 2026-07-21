"""
============================================================
  app.py  —  Despliegue del modelo Random Forest (Regresión)
  Modelo  : modelo_regresion_rf.joblib  (Pipeline completo:
            ColumnTransformer + RandomForestRegressor)
  Target  : Rings (número de anillos del abulón → edad)
============================================================
 
Ejecutar en terminal:
    streamlit run app.py
"""
 
import numpy as np
import pandas as pd
import streamlit as st
import joblib
 
# ── Constantes de rutas ──────────────────────────────────────────────────────
MODEL_PATH = "modelo_regresion_rf.joblib"  # Pipeline completo de Random Forest
 
# ── Rangos de referencia del dataset Abalone (UCI) ───────────────────────────
RANGES = {
    "Length":         (0.075, 0.815),
    "Diameter":       (0.055, 0.650),
    "Height":         (0.000, 1.130),
    "Whole_weight":   (0.002, 2.826),
    "Shucked_weight": (0.001, 1.488),
    "Viscera_weight": (0.001, 0.760),
    "Shell_weight":   (0.002, 1.005),
}
 
 
# ── Carga única (cacheada) del pipeline completo ─────────────────────────────
@st.cache_resource(show_spinner="Cargando modelo...")
def load_model():
    # El Pipeline guardado en el notebook 01 ya incluye el preprocesamiento
    # (StandardScaler + OneHotEncoder) dentro del propio objeto, así que
    # basta con cargarlo una sola vez. No existe un pickle de preprocesamiento
    # separado para este proyecto.
    return joblib.load(MODEL_PATH)
 
 
# ════════════════════════════════════════════════════════════════════════════
#  INTERFAZ STREAMLIT
# ════════════════════════════════════════════════════════════════════════════
def main():
    st.set_page_config(
        page_title="Predicción de Edad — Abulón",
        layout="centered",
    )
 
    # ── Encabezado ────────────────────────────────────────────────────────────
    st.title("🐚 Predicción de Edad del Abulón")
    st.markdown(
        "Este modelo Random Forest estima el **número de anillos** del abulón "
        "a partir de sus medidas físicas. "
        "La edad en años se obtiene como **Anillos + 1.5**. "
        "Elaborado por Orlando Advíncula Zeballos"
    )
    st.divider()
 
    # ── Carga del modelo ──────────────────────────────────────────────────────
    try:
        model = load_model()
    except (FileNotFoundError, OSError) as e:
        st.error(
            f"❌ No se encontró el archivo: **{getattr(e, 'filename', str(e))}**\n\n"
            f"Asegúrate de que `{MODEL_PATH}` está en la misma carpeta que este script."
        )
        st.stop()
 
    # ── Formulario de entrada ─────────────────────────────────────────────────
    st.subheader("📋 Ingresa las medidas del abulón")
 
    col1, col2 = st.columns(2)
 
    with col1:
        sex = st.selectbox(
            "Sexo",
            options=["F", "M", "I"],
            format_func=lambda x: {"F": "F — Hembra", "M": "M — Macho", "I": "I — Infante"}[x],
            help="F = Hembra, M = Macho, I = Infante (juvenil)"
        )
 
        length = st.number_input(
            "Length (mm)",
            min_value=0.0, max_value=1.0, value=0.52, step=0.001, format="%.3f",
            help=f"Rango típico: {RANGES['Length'][0]} – {RANGES['Length'][1]}"
        )
        diameter = st.number_input(
            "Diameter (mm)",
            min_value=0.0, max_value=1.0, value=0.41, step=0.001, format="%.3f",
            help=f"Rango típico: {RANGES['Diameter'][0]} – {RANGES['Diameter'][1]}"
        )
        height = st.number_input(
            "Height (mm)",
            min_value=0.0, max_value=1.5, value=0.14, step=0.001, format="%.3f",
            help=f"Rango típico: {RANGES['Height'][0]} – {RANGES['Height'][1]}"
        )
        whole_weight = st.number_input(
            "Whole Weight (g)",
            min_value=0.0, max_value=3.0, value=0.80, step=0.001, format="%.4f",
            help=f"Rango típico: {RANGES['Whole_weight'][0]} – {RANGES['Whole_weight'][1]}"
        )
 
    with col2:
        shucked_weight = st.number_input(
            "Shucked Weight (g)",
            min_value=0.0, max_value=2.0, value=0.35, step=0.001, format="%.4f",
            help=f"Rango típico: {RANGES['Shucked_weight'][0]} – {RANGES['Shucked_weight'][1]}"
        )
        viscera_weight = st.number_input(
            "Viscera Weight (g)",
            min_value=0.0, max_value=1.0, value=0.18, step=0.001, format="%.4f",
            help=f"Rango típico: {RANGES['Viscera_weight'][0]} – {RANGES['Viscera_weight'][1]}"
        )
        shell_weight = st.number_input(
            "Shell Weight (g)",
            min_value=0.0, max_value=1.5, value=0.23, step=0.001, format="%.4f",
            help=f"Rango típico: {RANGES['Shell_weight'][0]} – {RANGES['Shell_weight'][1]}"
        )
 
    # ── Botón de predicción ───────────────────────────────────────────────────
    st.divider()
    predict_btn = st.button("🔮 Predecir Edad", use_container_width=True, type="primary")
 
    if predict_btn:
        # Construir el DataFrame con EXACTAMENTE los mismos nombres de columna
        # y el mismo orden usados en el entrenamiento (notebook 01, sección
        # X = df.drop(columns=["Rings"])). El Pipeline se encarga del
        # OneHotEncoder + StandardScaler internamente, igual que en el
        # notebook 02.
        df_input = pd.DataFrame({
            "Sex":            [sex],
            "Length":         [length],
            "Diameter":       [diameter],
            "Height":         [height],
            "Whole_weight":   [whole_weight],
            "Shucked_weight": [shucked_weight],
            "Viscera_weight": [viscera_weight],
            "Shell_weight":   [shell_weight],
        })
 
        with st.spinner("Calculando predicción..."):
            rings_raw  = float(model.predict(df_input)[0])
            rings_pred = int(np.round(rings_raw))  # Redondear anillos a entero
            age_pred   = rings_pred + 1.5           # Sumar 1.5 a la edad
 
        # ── Resultado principal ───────────────────────────────────────────────
        st.success("✅ Predicción completada")
 
        res_col1, res_col2 = st.columns(2)
        with res_col1:
            st.metric(
                label="🔢 Anillos predichos",
                value=f"{rings_pred}",
                help="Salida directa del Random Forest (redondeada)"
            )
        with res_col2:
            st.metric(
                label="📅 Edad estimada (años)",
                value=f"{age_pred:.1f}",
                help="Anillos + 1.5  (fórmula estándar del dataset Abalone)"
            )
 
        # ── Interpretación ────────────────────────────────────────────────────
        st.info(
            f"El modelo estima **{rings_pred} anillos**, "
            f"lo que equivale a aproximadamente **{age_pred:.1f} años** de edad."
        )
 
    # ── Pie de página ─────────────────────────────────────────────────────────
    st.divider()
    st.caption(
        "Modelo: Random Forest Regressor · "
        "Dataset: Abalone UCI · "
        "Pipeline: ColumnTransformer (StandardScaler + OneHotEncoder) + RandomForestRegressor"
    )
 
 
if __name__ == "__main__":
    main()
 


# Pasar a python 3.11 en la web de Streamlit: Ir a Settings y configurar.
#   streamlit run 03app.py
