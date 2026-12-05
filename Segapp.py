%%writefile app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

# Configuración de página
st.set_page_config(page_title="Exploración y Clasificación de Clústeres", layout="wide")

# Carga de datos y artefactos de negocio
@st.cache_data
def load_data():
    return pd.read_csv("andes_retail_segmentado.csv")

@st.cache_resource
def load_artifacts():
    model = joblib.load("modelo.joblib")
    scaler = joblib.load("scaler_model.joblib")
    cluster_info = joblib.load("cluster_info.pkl")
    return model, scaler, cluster_info

try:
    df = load_data()
    kmeans, scaler, cluster_info = load_artifacts()
except Exception as e:
    st.error(f"Error al cargar los archivos necesarios: {e}")
    st.stop()

# Agregar nombres descriptivos de clústeres si no existen
if 'Clúster Nombre' not in df.columns:
    df['Clúster Nombre'] = df['Cluster'].map(lambda x: f"C{x}: {cluster_info[x]['nombre']}")

st.title("🎯 Andes Retail - Exploración y Simulación")

# =========================================================================
# SECCIÓN 1: EXPLORACIÓN VISUAL DE CLÚSTERES CON SELECCIÓN DINÁMICA DE EJES
# =========================================================================
st.header("🌌 Exploración Visual de los Clústeres")
st.write("Elige las variables que deseas proyectar en el gráfico interactivo:")

features_clustering = [
    "Antiguedad_Meses",
    "Recencia_Dias",
    "Frecuencia_Compras",
    "Gasto_Total_USD",
    "Articulos_Por_Orden",
    "Descuento_Promedio_Pct"
]

col_dim1, col_dim2, col_dim3 = st.columns(3)
with col_dim1:
    eje_x = st.selectbox("Variable Eje X:", options=features_clustering, index=3) # Gasto por defecto
with col_dim2:
    eje_y = st.selectbox("Variable Eje Y:", options=features_clustering, index=1) # Recencia por defecto
with col_dim3:
    eje_z = st.selectbox("Variable Eje Z (deja en blanco para 2D):", options=["Ninguno"] + features_clustering, index=3) # Frecuencia por defecto (index 3 de la lista extendida)

if eje_z == "Ninguno":
    # Gráfico 2D
    fig = px.scatter(
        df, x=eje_x, y=eje_y, color='Clúster Nombre',
        hover_data=['CustomerID', 'Pais', 'Puntaje_Satisfaccion'],
        title=f"Dispersión 2D: {eje_x} vs {eje_y}",
        color_discrete_sequence=px.colors.qualitative.D3
    )
else:
    # Gráfico 3D
    fig = px.scatter_3d(
        df, x=eje_x, y=eje_y, z=eje_z, color='Clúster Nombre',
        hover_data=['CustomerID', 'Pais', 'Puntaje_Satisfaccion'],
        title=f"Dispersión 3D: {eje_x} vs {eje_y} vs {eje_z}",
        opacity=0.8, color_discrete_sequence=px.colors.qualitative.D3
    )
    fig.update_layout(margin=dict(l=0, r=0, b=0, t=40))

st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# =========================================================================
# SECCIÓN 2: FORMULARIO DE CLASIFICACIÓN DE NUEVOS CLIENTES
# =========================================================================
st.header("🔬 Clasificación de Nuevos Clientes")
st.write("Ingresa el perfil transaccional del nuevo cliente para determinar su segmento:")

with st.form("formulario_nuevo_cliente"):
    col_form1, col_form2 = st.columns(2)
    
    with col_form1:
        antiguedad = st.slider("Antigüedad (Meses)", 1, 60, 12)
        recencia = st.slider("Recencia (Días)", 1, 365, 30)
        frecuencia = st.slider("Frecuencia (Al año)", 1, 50, 6)
        
    with col_form2:
        gasto = st.number_input("Gasto Total (USD)", min_value=10.0, max_value=25000.0, value=350.0, step=50.0)
        articulos = st.number_input("Artículos por Orden", min_value=1.0, max_value=20.0, value=2.5, step=0.1)
        descuento = st.slider("Descuento Promedio (%)", 0.0, 50.0, 10.0, step=0.5)
        
    submitted = st.form_submit_button("🔮 Predecir Segmento Comercial")
    
    if submitted:
        # Preparar los datos en el mismo orden del entrenamiento
        input_data = np.array([[antiguedad, recencia, frecuencia, gasto, articulos, descuento]])
        # Escalamiento con el scaler cargado
        input_scaled = scaler.transform(input_data)
        # Predicción de clúster
        cluster_pred = kmeans.predict(input_scaled)[0]
        info_pred = cluster_info[cluster_pred]
        
        st.success(f"### Cliente clasificado en: **Clúster {cluster_pred}**")
        st.markdown(f"""
        <div style='background-color: #f7f9fc; padding: 20px; border-radius: 10px; border-left: 6px solid #1f77b4;'>
            <h4 style='color: #1f77b4; margin-top: 0;'><b>{info_pred['nombre']}</b></h4>
            <p><b>Descripción:</b> {info_pred['descripcion']}</p>
            <p style='background-color: #e1f5fe; padding: 12px; border-radius: 6px; font-weight: bold; color: #01579b;'>
                🎯 Estrategia Recomendada: {info_pred['estrategia']}
            </p>
        </div>
        """, unsafe_allow_html=True)
