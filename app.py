import joblib
import pandas as pd
import streamlit as st

@st.cache_resource
def load():
    return joblib.load('model_laptop.joblib'), pd.read_csv('modern_laptops_kaggle_dataset.csv')

model, df = load()
st.title('Prediksi Tingkat Performa Laptop')
st.caption('Alat bantu belajar. Dilatih dari 200 data, bukan pengganti benchmark.')
row = {}
for col, label in [('Brand','Merek'), ('CPU','Prosesor'), ('RAM','RAM'), ('Storage','Penyimpanan'), ('GPU','Kartu grafis')]:
    row[col] = st.selectbox(label, sorted(df[col].unique()))
row['Price_USD'] = st.number_input('Harga (USD)', 200, 5000, 1200)
if st.button('Prediksi'):
    st.success(f"Hasil: {model.predict(pd.DataFrame([row]))[0]}")
    st.info('Kombinasi spesifikasi yang tidak lazim bisa menghasilkan prediksi yang tidak akurat.')
