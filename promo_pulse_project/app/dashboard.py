import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import sys
import os

# src klasörünü bulabilmek için yol ayarı
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from src.uplift_model import UpliftModel

st.set_page_config(page_title="PromoPulse", layout="wide")

st.title("🎯 PromoPulse: İndirim Optimizasyon Paneli")

# 1. Veri Yaratma (Simülasyon)
st.sidebar.header("Ayarlar")
sample_size = st.sidebar.slider("Müşteri Sayısı", 100, 5000, 1000)

df = pd.DataFrame({
    'Age': np.random.randint(18, 70, sample_size),
    'Spend': np.random.uniform(10, 500, sample_size)
})

# 2. Model Çalıştırma
model = UpliftModel()
df['Uplift_Score'] = model.predict_mock(df)

# 3. Karar Mekanizması
threshold = st.sidebar.slider("Hedefleme Eşiği (Top %)", 10, 100, 30)
cutoff = np.percentile(df['Uplift_Score'], 100 - threshold)

# Müşterileri Etiketle
df['Durum'] = df['Uplift_Score'].apply(lambda x: 'Kupon Gönder' if x >= cutoff else 'Pas Geç')

# 4. Görselleştirme
col1, col2 = st.columns(2)

with col1:
    st.metric("Hedeflenen Kişi Sayısı", len(df[df['Durum'] == 'Kupon Gönder']))
    
with col2:
    st.metric("Tahmini Gelir Artışı", f"${df[df['Durum'] == 'Kupon Gönder']['Uplift_Score'].sum() * 10:.0f}")

st.subheader("Kime Kupon Gidiyor?")
fig = px.scatter(df, x='Age', y='Spend', color='Durum', title="Yaş ve Harcamaya Göre Hedefleme")
st.plotly_chart(fig, use_container_width=True)