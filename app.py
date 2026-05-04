import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Explorador de Datos", layout="wide")

st.title("📊 Exploración y Estandarización de Datos")

# 1. Carga de archivo
uploaded_file = st.file_uploader("Carga tu archivo CSV", type=["csv"])

if uploaded_file is not None:
    # Lectura de datos
    df = pd.read_csv(uploaded_file)
    
    st.success("¡Archivo cargado correctamente!")
    
    # 2. Previsualización (df.head)
    st.subheader("Vista previa de los datos (Top 5 filas)")
    st.dataframe(df.head())

    # 3. Selección de columnas numéricas para estandarizar
    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
    
    if numeric_cols:
        st.subheader("Estandarización de Datos")
        selected_cols = st.multiselect(
            "Selecciona las columnas para estandarizar (Escalado Z-Score):", 
            numeric_cols, 
            default=numeric_cols
        )

        if st.button("Ejecutar Estandarización"):
            # Proceso de estandarización: (x - media) / desviación estándar
            scaler = StandardScaler()
            df_scaled = df.copy()
            df_scaled[selected_cols] = scaler.fit_transform(df[selected_cols])
            
            st.write("Datos estandarizados:")
            st.dataframe(df_scaled.head())
            
            # Opción para descargar
            csv = df_scaled.to_csv(index=False).encode('utf-8')
            st.download_button("Descargar CSV estandarizado", csv, "datos_estandarizados.csv", "text/csv")
    else:
        st.warning("El archivo no contiene columnas numéricas para estandarizar.")
