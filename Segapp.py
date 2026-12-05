%%writefile app_segmentacion.py
import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Exploración y Clasificación de Clústeres — Andes Retail",
    layout="wide",
)

st.title("Segmentación de Clientes — Andes Retail")
st.caption(
    "Exploración visual interactiva de segmentos y clasificación de nuevos clientes."
)

# Nombres exactos de variables según el proyecto
FEATURE_COLS = [
    "Antiguedad_Meses",
    "Recencia_Dias",
    "Frecuencia_Compras",
    "Gasto_Total_USD",
    "Articulos_Por_Orden",
    "Descuento_Promedio_Pct",
]

# Descripciones y ofertas por defecto (se enriquecen si existe cluster_info.pkl)
DEFAULT_CLUSTER_PROFILES = {
    0: {
        "nombre": "Clúster 0",
        "descripcion": "Perfil identificado por el modelo según su comportamiento de compra, recencia, frecuencia y gasto.",
        "oferta": "Campaña de fidelización personalizada, beneficios por recurrencia y recomendaciones curadas.",
    },
    1: {
        "nombre": "Clúster 1",
        "descripcion": "Perfil identificado por el modelo según su comportamiento de compra, recencia, frecuencia y gasto.",
        "oferta": "Promoción escalonada por volumen o artículos por orden para impulsar el ticket promedio.",
    },
    2: {
        "nombre": "Clúster 2",
        "descripcion": "Perfil identificado por el modelo según su comportamiento de compra, recencia, frecuencia y gasto.",
        "oferta": "Incentivo de reactivación con cupón de tiempo limitado o envío prioritario en su próxima compra.",
    },
    3: {
        "nombre": "Clúster 3",
        "descripcion": "Perfil identificado por el modelo según su comportamiento de compra, recencia, frecuencia y gasto.",
        "oferta": "Acceso anticipado a lanzamientos, beneficios VIP y ofertas exclusivas sin depender de descuentos altos.",
    },
}


@st.cache_data
def load_segmented_data():
    candidates = [
        "andes_retail_segmentado.csv",
        "andes_retail_listo_clustering.csv",
        "andes_retail_limpio.csv",
    ]
    for path in candidates:
        if os.path.exists(path):
            df = pd.read_csv(path)
            return df, path
    return None, None


@st.cache_resource
def load_model_and_scaler():
    model = None
    model_file = None
    for path in ["kmeans_model.pkl", "modelo.joblib", "modelo_cluster.joblib"]:
        if os.path.exists(path):
            model = joblib.load(path)
            model_file = path
            break

    scaler = None
    scaler_file = None
    for path in [
        "scaler_model.joblib",
        "scaler_model.pkl",
        "scaler.joblib",
        "scaler.pkl",
    ]:
        if os.path.exists(path):
            scaler = joblib.load(path)
            scaler_file = path
            break

    cluster_info = None
    if os.path.exists("cluster_info.pkl"):
        try:
            cluster_info = joblib.load("cluster_info.pkl")
        except Exception:
            cluster_info = None

    return model, model_file, scaler, scaler_file, cluster_info


def get_cluster_details(cluster_id, cluster_info):
    cid_int = int(cluster_id)
    base = DEFAULT_CLUSTER_PROFILES.get(
        cid_int,
        {
            "nombre": f"Clúster {cid_int}",
            "descripcion": "Segmento asignado por el modelo de clustering.",
            "oferta": "Oferta comercial segmentada según el comportamiento del cliente.",
        },
    ).copy()

    if isinstance(cluster_info, dict):
        info_item = cluster_info.get(cid_int, cluster_info.get(str(cid_int)))
        if isinstance(info_item, dict):
            base["nombre"] = info_item.get(
                "nombre", info_item.get("name", base["nombre"])
            )
            base["descripcion"] = info_item.get(
                "descripcion", info_item.get("description", base["descripcion"])
            )
            base["oferta"] = info_item.get(
                "oferta", info_item.get("offer", base["oferta"])
            )
        elif isinstance(info_item, str):
            base["descripcion"] = info_item

    return base


df_seg, data_source = load_segmented_data()
model, model_file, scaler, scaler_file, cluster_info = load_model_and_scaler()

# ==============================================================================
# SECCIÓN 1: EXPLORACIÓN VISUAL DE LOS CLÚSTERES
# ==============================================================================
st.header("1. Exploración Visual de los Clústeres")

if df_seg is not None and not df_seg.empty:
    st.caption(f"Fuente de datos cargada: `{data_source}` ({len(df_seg):,} registros)")

    # Detectar columna de clúster
    cluster_col_candidates = [
        c
        for c in df_seg.columns
        if "cluster" in c.lower()
        or "clúster" in c.lower()
        or "segmento" in c.lower()
    ]
    cluster_col = cluster_col_candidates[0] if cluster_col_candidates else None

    if cluster_col is None and model is not None:
        available_for_pred = [c for c in FEATURE_COLS if c in df_seg.columns]
        if len(available_for_pred) == len(FEATURE_COLS):
            X_tmp = df_seg[FEATURE_COLS].dropna()
            if scaler is not None:
                X_tmp_scaled = scaler.transform(X_tmp)
            else:
                X_tmp_scaled = X_tmp
            df_seg = df_seg.loc[X_tmp.index].copy()
            df_seg["Cluster"] = model.predict(X_tmp_scaled)
            cluster_col = "Cluster"

    numeric_cols = [
        c
        for c in df_seg.select_dtypes(include=[np.number]).columns
        if c != cluster_col
    ]

    if len(numeric_cols) >= 2 and cluster_col is not None:
        ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4 = st.columns([1.2, 1.5, 1.5, 1.5])

        with ctrl_col1:
            dim_mode = st.radio("Tipo de gráfico:", ["2D", "3D"], horizontal=True)

        default_x = (
            numeric_cols.index("Gasto_Total_USD")
            if "Gasto_Total_USD" in numeric_cols
            else 0
        )
        default_y = (
            numeric_cols.index("Frecuencia_Compras")
            if "Frecuencia_Compras" in numeric_cols
            else min(1, len(numeric_cols) - 1)
        )
        default_z = (
            numeric_cols.index("Recencia_Dias")
            if "Recencia_Dias" in numeric_cols
            else min(2, len(numeric_cols) - 1)
        )

        with ctrl_col2:
            x_axis = st.selectbox("Eje X:", numeric_cols, index=default_x)
        with ctrl_col3:
            y_axis = st.selectbox("Eje Y:", numeric_cols, index=default_y)
        with ctrl_col4:
            if dim_mode == "3D":
                z_axis = st.selectbox("Eje Z:", numeric_cols, index=default_z)
            else:
                z_axis = None

        plot_df = df_seg.copy()
        plot_df[cluster_col] = plot_df[cluster_col].astype(str)

        hover_cols = [
            c
            for c in FEATURE_COLS + list(plot_df.columns[:4])
            if c in plot_df.columns and c not in [x_axis, y_axis, z_axis, cluster_col]
        ]

        if dim_mode == "2D":
            fig = px.scatter(
                plot_df,
                x=x_axis,
                y=y_axis,
                color=cluster_col,
                hover_data=hover_cols[:5],
                title=f"Dispersión 2D: {x_axis} vs {y_axis} por {cluster_col}",
                template="plotly_white",
            )
        else:
            fig = px.scatter_3d(
                plot_df,
                x=x_axis,
                y=y_axis,
                z=z_axis,
                color=cluster_col,
                hover_data=hover_cols[:5],
                title=f"Dispersión 3D: {x_axis}, {y_axis} y {z_axis} por {cluster_col}",
                template="plotly_white",
            )

        fig.update_layout(height=540, legend_title_text="Clúster")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info(
            "El archivo de datos no tiene suficientes columnas numéricas o una columna de clúster "
            "para generar el gráfico interactivo."
        )
else:
    st.warning(
        "No se encontró un CSV segmentado (`andes_retail_segmentado.csv` o `andes_retail_listo_clustering.csv`) "
        "en el directorio actual. Súbelo al repositorio junto con este script para visualizar el gráfico."
    )

st.divider()

# ==============================================================================
# SECCIÓN 2: CLASIFICACIÓN DE NUEVOS CLIENTES
# ==============================================================================
st.header("2. Clasificación de Nuevos Clientes")

with st.form("form_nuevo_cliente"):
    f_col1, f_col2 = st.columns(2)

    with f_col1:
        antiguedad = st.number_input(
            "Antigüedad (Meses)", min_value=0, max_value=120, value=12, step=1
        )
        frecuencia = st.number_input(
            "Frecuencia Compras", min_value=0, max_value=500, value=6, step=1
        )
        articulos_orden = st.number_input(
            "Artículos/Orden",
            min_value=0.1,
            max_value=100.0,
            value=2.5,
            step=0.1,
            format="%.2f",
        )

    with f_col2:
        recencia = st.number_input(
            "Recencia (Días)", min_value=0, max_value=1000, value=25, step=1
        )
        gasto_total = st.number_input(
            "Gasto Total (USD)",
            min_value=0.0,
            max_value=100000.0,
            value=450.0,
            step=10.0,
            format="%.2f",
        )
        descuento_prom = st.number_input(
            "% Descuento Prom",
            min_value=0.0,
            max_value=100.0,
            value=10.0,
            step=0.5,
            format="%.2f",
        )

    submitted = st.form_submit_button("Clasificar Cliente", type="primary")

if submitted:
    nuevo_cliente = pd.DataFrame(
        [
            [
                antiguedad,
                recencia,
                frecuencia,
                gasto_total,
                articulos_orden,
                descuento_prom,
            ]
        ],
        columns=FEATURE_COLS,
    )

    if model is not None:
        X_in = nuevo_cliente.copy()

        # Respetar nombres de columnas si el scaler los guarda
        if scaler is not None:
            if hasattr(scaler, "feature_names_in_"):
                X_in = X_in[list(scaler.feature_names_in_)]
            X_transformed = scaler.transform(X_in)
        else:
            X_transformed = X_in

        if hasattr(model, "feature_names_in_"):
            try:
                X_df_model = pd.DataFrame(
                    X_transformed, columns=list(model.feature_names_in_)
                )
                pred_cluster = model.predict(X_df_model)[0]
            except Exception:
                pred_cluster = model.predict(X_transformed)[0]
        else:
            pred_cluster = model.predict(X_transformed)[0]

        detalles = get_cluster_details(pred_cluster, cluster_info)

        st.success(f"Segmento asignado: **{detalles['nombre']}** (Clúster {pred_cluster})")

        res_col1, res_col2 = st.columns(2)
        with res_col1:
            st.markdown("### Descripción del perfil")
            st.write(detalles["descripcion"])
        with res_col2:
            st.markdown("### Oferta comercial recomendada")
            st.info(detalles["oferta"])

        with st.expander("Ver datos ingresados"):
            st.dataframe(nuevo_cliente, use_container_width=True)
    else:
        st.error(
            "No se encontró un modelo serializado (`kmeans_model.pkl` o `modelo.joblib`). "
            "Asegúrate de incluir el modelo y su escalador en el mismo directorio al subir a GitHub."
        )
