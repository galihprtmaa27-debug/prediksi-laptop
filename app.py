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
    X = pd.DataFrame([row])
    hasil = model.predict(X)[0]
    st.success(f"Hasil: {hasil}")

        gpu = row['GPU']
    if any(x in gpu for x in ['RTX 4070', 'RTX 4080', 'RTX 4090', 'RTX 5080']):
        st.write('🎮 **Sangat cocok buat gaming**, termasuk game berat.')
    elif any(x in gpu for x in ['RTX 3050', 'RTX 4050', 'RTX 4060']):
        st.write('🎮 **Cocok buat gaming**, setting grafis menengah sampai tinggi.')
    elif 'Core GPU' in gpu:
        st.write('🎮 **Bisa buat sebagian game**, tapi pilihan game di Mac lebih terbatas.')
    else:
        st.write('🎮 **Kurang cocok buat gaming berat**, cukup untuk game ringan.')

    arti = {
        'Tier 1': 'Kelas tertinggi: gaming berat, render 3D, dan AI.',
        'Tier 2': 'Kelas atas: editing video, desain, dan kerja berat.',
        'Tier 3': 'Kelas menengah: coding, multitasking, dan gaming ringan.',
        'Tier 4': 'Kelas hemat: mengetik, browsing, dan belajar online.',
    }
    st.write(arti[hasil.split(':')[0]])

    st.subheader('Keyakinan model')
    peluang = pd.DataFrame({'Peluang': model.predict_proba(X)[0]}, index=model.classes_)
    st.bar_chart(peluang)
    st.info('Kombinasi spesifikasi yang tidak lazim bisa menghasilkan prediksi yang tidak akurat.')
