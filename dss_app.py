import streamlit as st
import pandas as pd
import numpy as np

# ==========================================
# CONFIGURACIÓN DE LA PÁGINA
# ==========================================
st.set_page_config(
    page_title="DSS TechLogistics - Preprocesamiento",
    page_icon="📊",
    layout="wide"
)

# ==========================================
# 1. CARGA DE DATOS (MÓDULO DE INGESTA)
# ==========================================
@st.cache_data
def load_data():
    try:
        # Importación de los archivos crudos
        inv = pd.read_csv('inventario_central_v2.csv')
        log = pd.read_csv('transacciones_logistica_v2.csv')
        feed = pd.read_csv('feedback_clientes_v2.csv')
        return inv, log, feed
    except FileNotFoundError:
        st.error("⚠️ Archivos no encontrados. Asegúrate de tener los 3 CSV en el mismo directorio que app.py")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

# ==========================================
# 2. PIPELINE DE PREPROCESAMIENTO Y FE
# ==========================================
@st.cache_data
def preprocess_and_engineer(inv, log, feed):
    if inv.empty or log.empty or feed.empty:
        return pd.DataFrame()

    # --- A. PUNTO DE UNIÓN (MERGE) ---
    # Left Join: Logística (hechos) con Inventario (dimensiones) vía SKU_ID
    df_merged = pd.merge(log, inv, on='SKU_ID', how='left')
    # Left Join: Dataset anterior con Feedback vía Transaccion_ID
    df_final = pd.merge(df_merged, feed, on='Transaccion_ID', how='left')

    # --- B. CASTEO DE DATOS (TIPOS DE OBJETO) ---
    df_final['Fecha_Venta'] = pd.to_datetime(df_final['Fecha_Venta'], errors='coerce', dayfirst=True)
    df_final['Ultima_Revision'] = pd.to_datetime(df_final['Ultima_Revision'], errors='coerce')
    
    # Extraer solo los números de Lead_Time_Dias (ej. "25-30 días" -> 25)
    df_final['Lead_Time_Dias'] = df_final['Lead_Time_Dias'].astype(str).str.extract(r'(\d+)').astype(float)

    # --- C. IMPUTACIÓN DE NULOS ---
    # Costo de envío: Imputar con la mediana según la ciudad destino
    df_final['Costo_Envio'] = df_final.groupby('Ciudad_Destino')['Costo_Envio'].transform(lambda x: x.fillna(x.median()))
    df_final['Costo_Envio'].fillna(df_final['Costo_Envio'].median(), inplace=True) # Fallback general
    
    # Categoría y Stock
    df_final['Categoria'] = df_final['Categoria'].replace('???', 'Otros').fillna('Otros')
    df_final['Stock_Actual'] = df_final['Stock_Actual'].fillna(0) # Asumimos 0 si no hay registro
    df_final['Lead_Time_Dias'] = df_final.groupby('Categoria')['Lead_Time_Dias'].transform(lambda x: x.fillna(x.median()))

    # --- D. NORMALIZACIÓN Y ESTANDARIZACIÓN ---
    # Limpieza de Strings
    df_final['Bodega_Origen'] = df_final['Bodega_Origen'].astype(str).str.upper()
    
    ciudad_map = {'MED': 'Medellín', 'BOG': 'Bogotá', 'CALI': 'Cali', 'MEDELLIN': 'Medellín', 'BOGOTA': 'Bogotá'}
    df_final['Ciudad_Destino'] = df_final['Ciudad_Destino'].astype(str).str.upper().replace(ciudad_map).str.title()

    # Estandarización de Booleanos
    ticket_map = {'Sí': True, 'SI': True, '1': True, 'No': False, 'NO': False, '0': False}
    df_final['Ticket_Soporte_Abierto'] = df_final['Ticket_Soporte_Abierto'].map(ticket_map).fillna(False)

    recomienda_map = {'SI': 'Sí', 'NO': 'No', 'Maybe': 'Tal vez', 'N/A': np.nan}
    df_final['Recomienda_Marca'] = df_final['Recomienda_Marca'].replace(recomienda_map)

    # Estandarización de Outliers (Límites lógicos)
    df_final.loc[df_final['Tiempo_Entrega_Real'] > 100, 'Tiempo_Entrega_Real'] = np.nan
    df_final.loc[df_final['Edad_Cliente'] > 100, 'Edad_Cliente'] = np.nan
    df_final.loc[df_final['Rating_Producto'] > 5, 'Rating_Producto'] = np.nan

    # --- E. FEATURE ENGINEERING ---
    # Llenar nulos financieros críticos con 0 temporalmente para permitir cálculos
    df_final[['Costo_Unitario_USD', 'Precio_Venta_Final', 'Cantidad_Vendida']] = df_final[['Costo_Unitario_USD', 'Precio_Venta_Final', 'Cantidad_Vendida']].fillna(0)

    # 1. Margen de Ganancia
    df_final['Margen_Ganancia'] = ((df_final['Precio_Venta_Final'] - df_final['Costo_Unitario_USD']) * df_final['Cantidad_Vendida']) - df_final['Costo_Envio']
    
    # 2. Retraso Logístico
    df_final['Retraso_Logistico_Dias'] = df_final['Tiempo_Entrega_Real'] - df_final['Lead_Time_Dias']
    
    # 3. Alerta de Inventario
    df_final['Alerta_Inventario'] = df_final['Stock_Actual'] < df_final['Punto_Reorden']

    # 4. Eliminar variables innecesarias
    cols_to_drop = ['Feedback_ID', 'Comentario_Texto']
    df_final.drop(columns=[col for col in cols_to_drop if col in df_final.columns], inplace=True)

    return df_final

# ==========================================
# 3. INTERFAZ DE USUARIO (UI) EN STREAMLIT
# ==========================================
def main():
    st.title("⚙️ Motor de Preprocesamiento de Datos - TechLogistics S.A.S.")
    st.markdown("Este módulo unifica, limpia y transforma los datos crudos en un dataset analítico robusto.")

    # Cargar y procesar
    inv, log, feed = load_data()
    
    if not inv.empty:
        with st.spinner('Ejecutando pipeline de preprocesamiento...'):
            df_unificado = preprocess_and_engineer(inv, log, feed)
        
        st.success("✅ ¡Base de datos maestra consolidada exitosamente!")

        # Módulo de Transparencia (Vista previa)
        st.subheader("🔍 Vista Previa del Dataset Unificado y Limpio")
        st.dataframe(df_unificado.head(10))

        # Descarga del CSV Generado
        st.subheader("💾 Exportar Dataset")
        csv = df_unificado.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="Descargar Dataset Unificado (.csv)",
            data=csv,
            file_name='dataset_unificado_techlogistics.csv',
            mime='text/csv',
        )

        # Indicadores Básicos de Auditoría
        st.divider()
        st.subheader("📊 Auditoría Rápida de Datos")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Filas Totales", df_unificado.shape[0])
        col2.metric("Columnas (Features)", df_unificado.shape[1])
        col3.metric("Márgenes Negativos", (df_unificado['Margen_Ganancia'] < 0).sum())
        col4.metric("Quiebres de Stock", df_unificado['Alerta_Inventario'].sum())

if __name__ == "__main__":
    main()