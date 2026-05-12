import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score

# K-Medoids requiere scikit-learn-extra
try:
    from sklearn_extra.cluster import KMedoids
    KMEDOIDS_AVAILABLE = True
except ImportError:
    KMEDOIDS_AVAILABLE = False


# =========================
# CONFIGURACIÓN GENERAL
# =========================

st.set_page_config(
    page_title="Clustering App",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Clustering App")
st.write(
    """
    Aplicación interactiva para aplicar algoritmos de clustering sobre datasets CSV.
    Puedes seleccionar variables, aplicar PCA, escalar datos, codificar variables categóricas
    y evaluar la calidad de los clusters.
    """
)


# =========================
# FUNCIONES AUXILIARES
# =========================

def preprocess_data(df, selected_features):
    """
    Preprocesa los datos:
    - Escala variables numéricas.
    - Codifica variables categóricas con OneHotEncoder.
    """

    X = df[selected_features].copy()

    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    transformers = []

    if numeric_features:
        transformers.append(
            ("num", StandardScaler(), numeric_features)
        )

    if categorical_features:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features)
        )

    if not transformers:
        raise ValueError("No hay variables válidas para procesar.")

    preprocessor = ColumnTransformer(transformers=transformers)

    X_processed = preprocessor.fit_transform(X)

    return X_processed, numeric_features, categorical_features


def calculate_metrics(X, labels):
    """
    Calcula métricas de evaluación del clustering.
    Solo se calculan si existen al menos 2 clusters válidos.
    """

    unique_labels = set(labels)

    # DBSCAN puede generar ruido con etiqueta -1
    labels_without_noise = [label for label in unique_labels if label != -1]

    if len(labels_without_noise) < 2:
        return None, None

    try:
        silhouette = silhouette_score(X, labels)
        davies_bouldin = davies_bouldin_score(X, labels)
        return silhouette, davies_bouldin
    except Exception:
        return None, None


def plot_clusters(X_plot, labels, title="Visualización de Clusters"):
    """
    Genera un gráfico 2D de clusters.
    """

    fig, ax = plt.subplots(figsize=(8, 5))

    scatter = ax.scatter(
        X_plot[:, 0],
        X_plot[:, 1],
        c=labels,
        cmap="viridis",
        alpha=0.8,
        edgecolor="k"
    )

    ax.set_xlabel("Componente 1")
    ax.set_ylabel("Componente 2")
    ax.set_title(title)

    plt.colorbar(scatter, ax=ax, label="Cluster")

    st.pyplot(fig)


# =========================
# DATA INPUT
# =========================

st.sidebar.header("1. Cargar datos")

file = st.sidebar.file_uploader(
    "Sube un archivo CSV",
    type=["csv"]
)

if file is None:
    st.info("Por favor, sube un archivo CSV para comenzar.")
    st.stop()

try:
    df = pd.read_csv(file)
except Exception as e:
    st.error(f"Error al leer el archivo: {e}")
    st.stop()

if df.empty:
    st.error("El archivo CSV está vacío.")
    st.stop()


# =========================
# DATASET PREVIEW
# =========================

st.subheader("Vista previa del dataset")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Filas", df.shape[0])

with col2:
    st.metric("Columnas", df.shape[1])

with col3:
    st.metric("Valores nulos", df.isnull().sum().sum())

st.dataframe(df.head(), use_container_width=True)

with st.expander("Información de columnas"):
    info_df = pd.DataFrame({
        "Columna": df.columns,
        "Tipo de dato": df.dtypes.astype(str),
        "Valores nulos": df.isnull().sum().values,
        "Valores únicos": df.nunique().values
    })
    st.dataframe(info_df, use_container_width=True)


# =========================
# FEATURE SELECTION
# =========================

st.sidebar.header("2. Selección de variables")

feature_mode = st.sidebar.radio(
    "Selecciona el modo de selección de variables",
    [
        "Selección manual",
        "Reducción con PCA"
    ]
)

features = st.sidebar.multiselect(
    "Selecciona variables para clustering",
    df.columns.tolist()
)

if len(features) < 2:
    st.warning("Selecciona al menos 2 variables para continuar.")
    st.stop()


# =========================
# MANEJO DE VALORES NULOS
# =========================

st.sidebar.header("3. Preprocesamiento")

missing_strategy = st.sidebar.selectbox(
    "Tratamiento de valores nulos",
    [
        "Eliminar filas con nulos",
        "Rellenar numéricas con media y categóricas con moda"
    ]
)

df_work = df.copy()

if missing_strategy == "Eliminar filas con nulos":
    df_work = df_work.dropna(subset=features)
else:
    for col in features:
        if df_work[col].isnull().sum() > 0:
            if pd.api.types.is_numeric_dtype(df_work[col]):
                df_work[col] = df_work[col].fillna(df_work[col].mean())
            else:
                df_work[col] = df_work[col].fillna(df_work[col].mode()[0])

if df_work.empty:
    st.error("Después del tratamiento de valores nulos, no quedan datos disponibles.")
    st.stop()


# =========================
# PREPROCESSING
# =========================

try:
    X_processed, numeric_features, categorical_features = preprocess_data(df_work, features)
except Exception as e:
    st.error(f"Error durante el preprocesamiento: {e}")
    st.stop()

st.subheader("Preprocesamiento aplicado")

col1, col2 = st.columns(2)

with col1:
    st.write("Variables numéricas escaladas:")
    st.write(numeric_features if numeric_features else "Ninguna")

with col2:
    st.write("Variables categóricas codificadas:")
    st.write(categorical_features if categorical_features else "Ninguna")


# =========================
# PCA MODE
# =========================

if feature_mode == "Reducción con PCA":
    st.sidebar.header("4. PCA")

    max_components = min(X_processed.shape[1], X_processed.shape[0])

    if max_components < 2:
        st.error("No hay suficientes variables o registros para aplicar PCA.")
        st.stop()

    n_components = st.sidebar.slider(
        "Número de componentes PCA",
        min_value=2,
        max_value=max_components,
        value=2
    )

    pca_model = PCA(n_components=n_components)
    X_model = pca_model.fit_transform(X_processed)

    explained_variance = pca_model.explained_variance_ratio_

    st.subheader("Información de PCA")

    variance_df = pd.DataFrame({
        "Componente": [f"PC{i+1}" for i in range(n_components)],
        "Varianza explicada": explained_variance,
        "Varianza acumulada": np.cumsum(explained_variance)
    })

    st.dataframe(variance_df, use_container_width=True)

else:
    X_model = X_processed


# =========================
# MODEL SELECTION
# =========================

st.sidebar.header("5. Modelo de Clustering")

algorithm = st.sidebar.selectbox(
    "Selecciona un algoritmo",
    [
        "K-Means",
        "K-Medoids",
        "DBSCAN",
        "Hierarchical Clustering"
    ]
)


# =========================
# HYPERPARAMETER TUNING
# =========================

labels = None
model = None

if algorithm == "K-Means":
    n_clusters = st.sidebar.slider(
        "Número de clusters",
        min_value=2,
        max_value=10,
        value=3
    )

    model = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X_model)

elif algorithm == "K-Medoids":

    if not KMEDOIDS_AVAILABLE:
        st.error(
            """
            K-Medoids requiere instalar `scikit-learn-extra`.

            Ejecuta:

            `pip install scikit-learn-extra`
            """
        )
        st.stop()

    n_clusters = st.sidebar.slider(
        "Número de clusters",
        min_value=2,
        max_value=10,
        value=3
    )

    metric = st.sidebar.selectbox(
        "Métrica de distancia",
        [
            "euclidean",
            "manhattan",
            "cosine"
        ]
    )

    model = KMedoids(
        n_clusters=n_clusters,
        metric=metric,
        random_state=42
    )

    labels = model.fit_predict(X_model)

elif algorithm == "DBSCAN":

    eps = st.sidebar.slider(
        "eps",
        min_value=0.1,
        max_value=10.0,
        value=0.5,
        step=0.1
    )

    min_samples = st.sidebar.slider(
        "min_samples",
        min_value=2,
        max_value=20,
        value=5
    )

    model = DBSCAN(
        eps=eps,
        min_samples=min_samples
    )

    labels = model.fit_predict(X_model)

elif algorithm == "Hierarchical Clustering":

    n_clusters = st.sidebar.slider(
        "Número de clusters",
        min_value=2,
        max_value=10,
        value=3
    )

    linkage = st.sidebar.selectbox(
        "Tipo de linkage",
        [
            "ward",
            "complete",
            "average",
            "single"
        ]
    )

    # Ward solo funciona con distancia euclidiana
    model = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage=linkage
    )

    labels = model.fit_predict(X_model)


# =========================
# OUTPUT
# =========================

df_result = df_work.copy()
df_result["Cluster"] = labels

st.subheader("Resultados del Clustering")

cluster_counts = df_result["Cluster"].value_counts().sort_index()

col1, col2 = st.columns(2)

with col1:
    st.write("Cantidad de registros por cluster")
    st.dataframe(
        cluster_counts.rename("Cantidad").reset_index().rename(columns={"index": "Cluster"}),
        use_container_width=True
    )

with col2:
    st.write("Resumen")
    st.metric("Clusters detectados", len(set(labels)))
    if -1 in labels:
        st.metric("Puntos marcados como ruido", list(labels).count(-1))

st.subheader("Dataset con etiquetas de cluster")
st.dataframe(df_result, use_container_width=True)


# =========================
# VISUALIZATION
# =========================

st.subheader("Visualización de Clusters")

if feature_mode == "Selección manual" and len(features) == 2:
    selected_df = df_work[features].copy()

    if all(pd.api.types.is_numeric_dtype(selected_df[col]) for col in features):
        X_plot = selected_df.values

        plot_clusters(
            X_plot,
            labels,
            title="Clusters usando las 2 variables seleccionadas"
        )
    else:
        st.info(
            """
            Las variables seleccionadas no son ambas numéricas.
            Se aplicará PCA sobre los datos preprocesados para visualizar en 2D.
            """
        )

        pca_plot = PCA(n_components=2)
        X_plot = pca_plot.fit_transform(X_model)

        plot_clusters(
            X_plot,
            labels,
            title="Clusters visualizados con PCA"
        )

else:
    if X_model.shape[1] >= 2:
        pca_plot = PCA(n_components=2)
        X_plot = pca_plot.fit_transform(X_model)

        plot_clusters(
            X_plot,
            labels,
            title="Clusters visualizados con PCA"
        )
    else:
        st.warning("No hay suficientes dimensiones para generar una visualización 2D.")


# =========================
# EVALUATION
# =========================

st.subheader("Evaluación del Clustering")

silhouette, davies_bouldin = calculate_metrics(X_model, labels)

if silhouette is not None and davies_bouldin is not None:
    col1, col2 = st.columns(2)

    with col1:
        st.metric("Silhouette Score", round(silhouette, 4))

    with col2:
        st.metric("Davies-Bouldin Index", round(davies_bouldin, 4))

    st.info(
        """
        **Interpretación rápida:**

        - Un **Silhouette Score** más cercano a 1 indica clusters mejor separados.
        - Un **Davies-Bouldin Index** más bajo indica mejor separación entre clusters.
        """
    )

else:
    st.warning(
        """
        No fue posible calcular las métricas.

        Esto suele pasar cuando:
        - Solo se detecta un cluster.
        - DBSCAN clasificó demasiados puntos como ruido.
        - No hay suficiente separación entre grupos.
        """
    )


# =========================
# DOWNLOAD
# =========================

st.subheader("Descargar resultados")

csv = df_result.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Descargar dataset clusterizado",
    data=csv,
    file_name="clustered_dataset.csv",
    mime="text/csv"
)