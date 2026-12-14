import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Prediksi Laptop', page_icon='💻')

@st.cache_resource
def load():
    return joblib.load('model_laptop.joblib'), pd.read_csv('modern_laptops_kaggle_dataset.csv')

model, df = load()
st.title('💻 Prediksi Tingkat Performa Laptop')
st.caption('Alat bantu belajar. Dilatih dari 200 data, bukan pengganti benchmark.')

row = {}
kiri, kanan = st.columns(2)
with kiri:
    row['Brand'] = st.selectbox('Merek', sorted(df['Brand'].unique()))
    row['CPU'] = st.selectbox('Prosesor', sorted(df['CPU'].unique()))
    row['RAM'] = st.selectbox('RAM', sorted(df['RAM'].unique(), key=lambda x: int(x[:-2])))
with kanan:
    row['Storage'] = st.selectbox('Penyimpanan', sorted(df['Storage'].unique()))
    row['GPU'] = st.selectbox('Kartu grafis', sorted(df['GPU'].unique()))
    row['Price_USD'] = st.number_input('Harga (USD)', 200, 5000, 1200)

if st.button('🔍 Prediksi', type='primary', use_container_width=True):
    hasil = model.predict(pd.DataFrame([row]))[0]
    st.success(f"Hasil: {hasil}")

    ram = int(row['RAM'][:-2])
    gpu = row['GPU']
    kencang = any(x in gpu for x in ['RTX 4070', 'RTX 4080', 'RTX 4090', 'RTX 5080', '40-Core'])
    dasar = any(x in gpu for x in ['UHD', 'Iris Xe', '610M', 'Intel Graphics'])

    st.subheader('Cocok buat apa?')
    cocok = {
        '📚 Kuliah & tugas kantor': True,
        '👨‍💻 Coding': ram >= 8,
        '🎨 Desain grafis': ram >= 16,
        '🎬 Edit video': ram >= 16 and not dasar,
        '🎮 Gaming': 'RTX' in gpu,
        '🤖 AI & render 3D': ram >= 32 and kencang,
    }
    for nama, ok in cocok.items():
        st.write(f"{'✅' if ok else '❌'} {nama}")

    st.caption('Daftar kecocokan ini perkiraan berdasarkan RAM dan GPU, bukan hasil model.')
