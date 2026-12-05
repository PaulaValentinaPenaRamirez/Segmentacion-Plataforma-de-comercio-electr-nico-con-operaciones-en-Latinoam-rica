import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

# Configuración de página
st.set_page_config(page_title="Andes Retail Dashboard", layout="wide")

# 1. Carga de datos y artefactos de negocio
@st.cache_data
def load_data():
    df = pd.read_csv("andes_retail_segmentado.csv")
    return df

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
    st.info("Asegúrate de tener los archivos 'andes_retail_segmentado.csv', 'modelo.joblib', 'scaler_model.joblib' y 'cluster_info.pkl' en el mismo directorio.")
    st.stop()

# Agregar nombres descriptivos de clústeres si no existen
if 'Clúster Nombre' not in df.columns:
    df['Clúster Nombre'] = df['Cluster'].map(lambda x: f"C{x}: {cluster_info[x]['nombre']}")

# ==========================================
# PANEL LATERAL (FILTROS GLOBALES)
# ==========================================
st.sidebar.header("⚙️ Filtros Globales")

# 1. Filtro de Segmento / Clúster
all_clusters = sorted(df['Clúster Nombre'].unique())
selected_clusters = st.sidebar.multiselect(
    "Segmento / Clúster:",
    options=all_clusters,
    default=all_clusters
)

# 2. Filtro de País
all_countries = sorted(df['Pais'].unique())
selected_countries = st.sidebar.multiselect(
    "País:",
    options=all_countries,
    default=all_countries
)

# 3. Filtro de Categoría Favorita
all_categories = sorted(df['Categoria_Favorita'].unique())
selected_categories = st.sidebar.multiselect(
    "Categoría Favorita:",
    options=all_categories,
    default=all_categories
)

# 4. Filtro de Canal Principal
all_channels = sorted(df['Canal_Principal'].unique())
selected_channels = st.sidebar.multiselect(
    "Canal Principal:",
    options=all_channels,
    default=all_channels
)

# 5. Filtro de rango de Gasto Total (USD)
min_gasto, max_gasto = float(df['Gasto_Total_USD'].min()), float(df['Gasto_Total_USD'].max())
rango_gasto = st.sidebar.slider(
    "Rango Gasto Total (USD):",
    min_value=min_gasto,
    max_value=max_gasto,
    value=(min_gasto, max_gasto)
)

# 6. Filtro de rango de Recencia (Días)
min_rec, max_rec = int(df['Recencia_Dias'].min()), int(df['Recencia_Dias'].max())
rango_recencia = st.sidebar.slider(
    "Rango Recencia (Días):",
    min_value=min_rec,
    max_value=max_rec,
    value=(min_rec, max_rec)
)

# Aplicación de filtros al dataframe
df_filtered = df[
    (df['Clúster Nombre'].isin(selected_clusters)) &
    (df['Pais'].isin(selected_countries)) &
    (df['Categoria_Favorita'].isin(selected_categories)) &
    (df['Canal_Principal'].isin(selected_channels)) &
    (df['Gasto_Total_USD'].between(rango_gasto[0], rango_gasto[1])) &
    (df['Recencia_Dias'].between(rango_recencia[0], rango_recencia[1]))
]

# Botón de descarga de datos filtrados
st.sidebar.markdown("---")
csv_data = df_filtered.to_csv(index=False).encode('utf-8')
st.sidebar.download_button(
    label="📥 Descargar Datos Filtrados (CSV)",
    data=csv_data,
    file_name="andes_retail_filtrado.csv",
    mime="text/csv"
)

# ==========================================
# CUERPO DEL DASHBOARD (PESTAÑAS SEPARADAS)
# ==========================================
st.title("🎯 Andes Retail - Segmentación Estratégica")

tab1, tab2, tab3 = st.tabs([
    "📊 Resumen Ejecutivo y KPIs",
    "🔬 Simulador de Nuevos Clientes",
    "🌌 Exploración de Clústeres 3D"
])

with tab1:
    st.subheader("Indicadores Clave de Rendimiento (KPIs)")

    col1, col2, col3, col4 = st.columns(4)
    total_clientes = len(df_filtered)
    gasto_medio = df_filtered['Gasto_Total_USD'].mean() if total_clientes > 0 else 0.0
    recencia_media = df_filtered['Recencia_Dias'].mean() if total_clientes > 0 else 0.0
    satisfaccion_media = df_filtered['Puntaje_Satisfaccion'].mean() if total_clientes > 0 else 0.0

    col1.metric(label="Clientes Seleccionados", value=f"{total_clientes:,}")
    col2.metric(label="Gasto Promedio", value=f"${gasto_medio:,.2f} USD")
    col3.metric(label="Recencia Media", value=f"{recencia_media:.1f} días")
    col4.metric(label="Satisfacción Promedio", value=f"{satisfaccion_media:.2f} / 5.0")

    st.markdown("---")
    st.subheader("📌 Matriz Comparativa Estratégica")
    resumen_clusters = []
    for c_id, info in cluster_info.items():
        c_subset = df_filtered[df_filtered['Cluster'] == c_id]
        conteo = len(c_subset)
        gasto_avg = c_subset['Gasto_Total_USD'].mean() if conteo > 0 else 0
        resumen_clusters.append({
            "Clúster": f"Clúster {c_id}",
            "Nombre Comercial": info["nombre"],
            "Clientes": conteo,
            "Gasto Promedio": f"${gasto_avg:,.2f} USD",
            "Descripción de Comportamiento": info["descripcion"],
            "Estrategia Comercial Recomendada": info["estrategia"]
        })
    st.table(pd.DataFrame(resumen_clusters))

    st.markdown("---")
    st.subheader("📈 Distribución de Clientes por País y Categoría")
    col_plot1, col_plot2 = st.columns(2)
    with col_plot1:
        if total_clientes > 0:
            fig_pais = px.pie(df_filtered, names='Pais', title='Composición por País', color_discrete_sequence=px.colors.qualitative.Pastel)
            st.plotly_chart(fig_pais, use_container_width=True)
        else:
            st.info("No hay datos filtrados.")
    with col_plot2:
        if total_clientes > 0:
            fig_cat = px.bar(
                df_filtered.groupby('Categoria_Favorita').size().reset_index(name='Cantidad'),
                x='Categoria_Favorita', y='Cantidad', title='Categoría Favorita',
                color='Categoria_Favorita', color_discrete_sequence=px.colors.qualitative.Safe
            )
            st.plotly_chart(fig_cat, use_container_width=True)

with tab2:
    st.subheader("🔮 Simulador de Clasificación de Nuevos Clientes")
    st.write("Ingresa los valores de comportamiento del nuevo cliente:")
    
    col_sim1, col_sim2 = st.columns(2)
    with col_sim1:
        antiguedad = st.slider("Antigüedad (Meses)", 1, 60, 12)
        recencia = st.slider("Recencia (Días)", 1, 365, 30)
        frecuencia = st.slider("Frecuencia (Al año)", 1, 50, 6)
    with col_sim2:
        gasto = st.number_input("Gasto Total (USD)", min_value=10.0, max_value=25000.0, value=350.0, step=50.0)
        articulos = st.number_input("Artículos por Orden", min_value=1.0, max_value=20.0, value=2.5, step=0.1)
        descuento = st.slider("Descuento Promedio (%)", 0.0, 50.0, 10.0, step=0.5)
        
    if st.button("🔮 Clasificar Cliente"):
        input_data = np.array([[antiguedad, recencia, frecuencia, gasto, articulos, descuento]])
        input_scaled = scaler.transform(input_data)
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

with tab3:
    st.subheader("🌌 Espacio Tridimensional Interactiva de Clústeres")
    st.write("Gira y explora los clústeres en los ejes de Gasto, Recencia y Frecuencia:")
    if len(df_filtered) > 0:
        fig_3d = px.scatter_3d(
            df_filtered, x='Gasto_Total_USD', y='Recencia_Dias', z='Frecuencia_Compras',
            color='Clúster Nombre', hover_data=['CustomerID', 'Pais', 'Puntaje_Satisfaccion'],
            title='Segmentación 3D de Clientes',
            opacity=0.8, color_discrete_sequence=px.colors.qualitative.D3
        )
        fig_3d.update_layout(margin=dict(l=0, r=0, b=0, t=40))
        st.plotly_chart(fig_3d, use_container_width=True)
    else:
        st.info("Aplica filtros para visualizar los puntos en 3D.")
