
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

st.set_page_config(page_title="Amazon Music Clustering", layout="wide")

st.title("Amazon Music Clustering Dashboard")
st.write("Clustering songs based on audio features")

df = pd.read_csv("single_genre_artists.csv")

st.subheader("Dataset Preview")
st.dataframe(df.head())
st.write("Dataset Shape:", df.shape)

# df_clean = df.drop(['id_songs','name_song','name_artists'], axis=1)
# Remove text columns
df_clean  = df.drop(['id_songs','name_song','name_artists'], axis=1, errors='ignore')

# Keep only numeric columns
df_clean = df_clean.select_dtypes(include=['number'])

# Scaling
scaler = StandardScaler()
scaled = scaler.fit_transform(df_clean)

menu = st.sidebar.selectbox(
    "Navigation",
    ["EDA", "Clustering", "PCA Visualization", "Cluster Analysis"]
)

if menu == "EDA":
    st.subheader("Feature Distribution")
    fig = plt.figure()
    df_clean.hist(figsize=(12,8))
    st.pyplot(fig)

    st.subheader("Correlation Heatmap")
    fig2 = plt.figure(figsize=(10,6))
    sns.heatmap(df_clean.corr(), cmap="coolwarm")
    st.pyplot(fig2)

elif menu == "Clustering":
    st.subheader("K-Means Clustering")

    scaler = StandardScaler()
    scaled = scaler.fit_transform(df_clean)

    k = st.slider("Select Number of Clusters",2,10,5)

    kmeans = KMeans(n_clusters=k, random_state=42)
    clusters = kmeans.fit_predict(scaled)

    df['Cluster'] = clusters

    fig = plt.figure()
    sns.countplot(x='Cluster', data=df)
    st.pyplot(fig)

elif menu == "PCA Visualization":
    scaler = StandardScaler()
    scaled = scaler.fit_transform(df_clean)

    kmeans = KMeans(n_clusters=5, random_state=42)
    clusters = kmeans.fit_predict(scaled)

    pca = PCA(n_components=2)
    pca_data = pca.fit_transform(scaled)

    pca_df = pd.DataFrame(pca_data, columns=['PC1','PC2'])
    pca_df['Cluster'] = clusters

    fig = plt.figure()
    sns.scatterplot(x='PC1', y='PC2', hue='Cluster', palette='viridis', data=pca_df)
    st.pyplot(fig)

elif menu == "Cluster Analysis":
    scaler = StandardScaler()
    scaled = scaler.fit_transform(df_clean)

    kmeans = KMeans(n_clusters=5, random_state=42)
    clusters = kmeans.fit_predict(scaled)

    df_clean['Cluster'] = clusters

    cluster_analysis = df_clean.groupby('Cluster').mean()

    fig = plt.figure(figsize=(10,6))
    sns.heatmap(cluster_analysis, cmap="coolwarm")
    st.pyplot(fig)

    st.dataframe(cluster_analysis)
