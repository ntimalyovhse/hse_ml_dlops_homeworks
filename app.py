import pandas as pd
import numpy as np
import streamlit as st
from sklearn.metrics import mean_absolute_error

st.set_page_config(page_title="Airbnb price analysis", layout="wide")
st.title("Анализ предсказаний модели Airbnb")
st.caption("Сравнение распределений цен: базовая выборка vs новая")

col1, col2 = st.columns(2)
with col1:
    baseline_file = st.file_uploader("Базовая выборка", type=["csv"], key="baseline")
with col2:
    new_file = st.file_uploader("Новая выборка", type=["csv"], key="new")

def show_analysis(df: pd.DataFrame, name: str):
    st.subheader(f"{name}: {len(df)} объектов")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Объектов", len(df))
    c2.metric("Средняя цена", f"{df['prediction'].mean():.1f} у.е.")
    c3.metric("Медиана", f"{df['prediction'].median():.1f} у.е.")
    c4.metric("Ст. отклонение", f"{df['prediction'].std():.1f} у.е.")

    if "price" in df.columns:
        mae = mean_absolute_error(df["price"], df["prediction"])
        st.metric("MAE по истинным меткам", f"{mae:.2f} у.е.")

    st.markdown("**Распределение предсказаний**")
    binned = pd.cut(df["prediction"], bins=30).value_counts().sort_index()
    binned.index = [f"{b.left:.0f}-{b.right:.0f}" for b in binned.index]
    st.bar_chart(binned)

def load_and_check(file, name):
    try:
        df = pd.read_csv(file)
    except Exception as exc:
        st.error(f"{name}: не удалось прочитать CSV - {exc}")
        return None
    if "prediction" not in df.columns:
        st.error(f"{name}: в CSV нет колонки `prediction`")
        return None
    return df


baseline = load_and_check(baseline_file, "Базовая выборка") if baseline_file else None
new = load_and_check(new_file, "Новая выборка") if new_file else None

if baseline is None and new is None:
    st.info("Загрузите хотя бы один CSV с колонкой `prediction`")
    st.stop()

if baseline is not None:
    show_analysis(baseline, "Базовая выборка")

if new is not None:
    show_analysis(new, "Новая выборка")

if baseline is not None and new is not None:
    st.divider()
    st.subheader("Сравнение распределений предсказаний")

    # Общие границы бинов - чтобы столбики были сопоставимы
    all_prices = pd.concat([baseline["prediction"], new["prediction"]])
    bins = np.linspace(all_prices.min(), all_prices.max(), 31)

    base_hist = pd.cut(baseline["prediction"], bins=bins).value_counts(normalize=True, sort=False)
    new_hist = pd.cut(new["prediction"], bins=bins).value_counts(normalize=True, sort=False)
    labels = [f"{b.left:.0f}-{b.right:.0f}" for b in base_hist.index]

    comparison = pd.DataFrame({"Базовая, доля": base_hist.values, "Новая, доля": new_hist.values}, index=labels)
    st.bar_chart(comparison)

    st.markdown("**Сводная статистика**")
    summary = pd.DataFrame({"Базовая": baseline["prediction"].describe(), "Новая": new["prediction"].describe()})
    st.dataframe(summary)

    st.markdown("**Изменение средних показателей**")
    delta_mean = new["prediction"].mean() - baseline["prediction"].mean()
    delta_median = new["prediction"].median() - baseline["prediction"].median()
    d1, d2 = st.columns(2)
    d1.metric("Дельта средних", f"{delta_mean:+.1f} у.е.")
    d2.metric("Дельта медиан", f"{delta_median:+.1f} у.е.")