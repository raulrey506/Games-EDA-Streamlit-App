import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

st.set_page_config(page_title="EDA & Mini-Modelo - Raul Rey", layout="wide")

st.title("📊 Proyecto de Portafolio games-n-graphs 🎮📊 — EDA & Mini-Modelo")
st.markdown("Autor: **Raul Rey**")

uploaded_file = st.file_uploader("Sube tu archivo CSV (ejemplo: games.csv)", type=["csv"])
if uploaded_file:
    df = pd.read_csv(uploaded_file)
else:
    st.info("Usando dataset por defecto `games.csv`.")
    df = pd.read_csv("games.csv")

st.write("### Vista previa del dataset")
st.dataframe(df.head())

st.subheader("1. Información General")
st.write("Dimensiones:", df.shape)
try:
    st.write(df.describe(include="all").T)
except Exception:
    st.write(df.describe().T)

st.subheader("2. Distribuciones de Variables Numéricas")
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if num_cols:
    col = st.selectbox("Selecciona variable numérica", num_cols)
    fig, ax = plt.subplots()
    df[col].dropna().hist(bins=30, ax=ax)
    ax.set_title(f"Distribución de {col}")
    st.pyplot(fig)
else:
    st.write("No se detectaron columnas numéricas.")

st.subheader("3. Mini-Modelo Predictivo (RandomForest)")
if len(num_cols) >= 2:
    target_col = st.selectbox("Selecciona variable target", num_cols)
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_num = X.select_dtypes(include=[np.number]).columns.tolist()
    X_cat = X.select_dtypes(include=["object", "category"]).columns.tolist()

    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                         ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=0.01))])
    pre = ColumnTransformer([("num", num_pipe, X_num),
                             ("cat", cat_pipe, X_cat)],
                            remainder="drop")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = Pipeline([("pre", pre),
                      ("rf", RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1))])
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    st.write(f"**MAE:** {mae:,.3f} | **R²:** {r2:,.3f}")
else:
    st.write("No hay suficientes variables numéricas para entrenar un modelo.")

st.markdown("---")
st.caption("Hecho con ❤️ por Raul Rey")
