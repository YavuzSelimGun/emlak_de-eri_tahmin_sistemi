import streamlit as st
import joblib
import numpy as np
import pandas as pd

# Sabit dosya isimleri
MODEL_FILENAME = 'random_forest_modeli.pkl'
FEATURES_FILENAME = 'ozellik_isimleri.pkl'

# Veri setinize göre KATEGORİK ve LOGARİTMİK sütunları tanımlıyoruz
KATEGORIK_SUTUNLAR = [
    'property_type', 'neighborhood', 'kitchen_type', 'balcony', 
    'elevator', 'parking', 'furnished', 'credit_eligible', 'deed_status'
]
LOGARITMIK_SUTUNLAR = ['area_net', 'area_gross']
SAYISAL_SUTUNLAR = [
    'building_age', 'floor_number', 'total_floors', 'bathroom_count', 
    'maintenance_fee', 'total_room_count'
]


# -------------------------------------------------------------
# 1. MODELİ ÖNBELLEĞE YÜKLEME FONKSİYONU
# -------------------------------------------------------------

# Bu dekoratör sayesinde model sadece BİR KEZ yüklenir, uygulama hızlı çalışır.
@st.cache_resource
def load_assets():
    """Modeli ve özellik listesini yükler."""
    try:
        model = joblib.load(MODEL_FILENAME)
        feature_list = joblib.load(FEATURES_FILENAME)
        return model, feature_list
    except FileNotFoundError:
        st.error(f"HATA: {MODEL_FILENAME} veya {FEATURES_FILENAME} dosyaları bulunamadı. Lütfen klasörde olduklarından emin olun.")
        st.stop()
    except Exception as e:
        st.error(f"Yükleme hatası: {e}")
        st.stop()

loaded_model, loaded_features = load_assets()


# -------------------------------------------------------------
# 2. TAHMİN MANTIĞI (Önceki make_prediction fonksiyonu)
# -------------------------------------------------------------

def make_prediction_web(input_data: dict, model, feature_list) -> float:
    """Kullanıcıdan alınan girdilerle emlak fiyat tahmini yapar."""
    
    # Girdiyi DataFrame'e dönüştürme
    input_df = pd.DataFrame([input_data])
    
    # Logaritmik dönüşümler (Eğitimde ne yaptıysak aynısını!)
    for col in LOGARITMIK_SUTUNLAR:
        if col in input_df.columns:
            input_df[col] = np.log1p(input_df[col])

    # OHE Şablonu oluşturma: Modelin beklediği tüm sütunları 0 olarak ayarlar
    final_df = pd.DataFrame(0, index=[0], columns=feature_list)
    
    # Girdileri Şablona İşleme
    for col, value in input_df.items():
        val = value.iloc[0]

        if col in feature_list and col not in KATEGORIK_SUTUNLAR:
            # Sayısal sütunları (loglanmış olanlar dahil) kopyala
            final_df[col] = val
        
        elif col in KATEGORIK_SUTUNLAR:
            # Kategorik girdileri OHE formatına dönüştür
            ohe_col_name = f"{col}_{val}"
            if ohe_col_name in final_df.columns:
                final_df[ohe_col_name] = 1

    # TAHMİNİ YAPMA ve TERS DÖNÜŞÜM
    log_price_pred = model.predict(final_df)[0]
    predicted_price = np.expm1(log_price_pred) 
    
    return predicted_price


# -------------------------------------------------------------
# 3. STREAMLIT ARAYÜZÜ (UI)
# -------------------------------------------------------------

st.set_page_config(page_title="Emlak Fiyat Tahmin Uygulaması", layout="wide")

st.title("🏡 Random Forest Emlak Fiyat Tahmin Uygulaması")
st.markdown("Projeniz için eğitilen Random Forest modeli ile emlak fiyatı tahmini yapın.")

# Yan Sütun (Sidebar)
with st.sidebar:
    st.header("🏠 Emlak Özellikleri")
    
    # Kullanıcı girdilerini toplamak için sözlük
    user_inputs = {}

    # Kategori listeleri (Bunları kendi eğitim verinizdeki benzersiz değerlerle doldurun!)
    # Örnek: 'Satılık Villa', 'Satılık Daire' vb.
    prop_type_options = ['Satılık Villa', 'Satılık Daire', 'Satılık İşyeri'] 
    
    # Örnek: 'Açık (Amerikan)', 'Kapalı'
    kitchen_type_options = ['Açık (Amerikan)', 'Kapalı', 'Yarı Açık'] 
    
    # Varsayılanlar: 'Var', 'Yok', 'Hayır', 'Evet' vb.
    binary_options = ['Var', 'Yok', 'Hayır', 'Evet', 'Müstakil Tapulu']
    
    # Girdi Bileşenleri
    
    # Sayısal Girdiler (Number Input)
    user_inputs['area_net'] = st.number_input("Net Alan (m²)", min_value=10.0, max_value=1000.0, value=120.0, step=5.0)
    user_inputs['area_gross'] = st.number_input("Brüt Alan (m²)", min_value=10.0, max_value=1200.0, value=140.0, step=5.0)
    user_inputs['total_room_count'] = st.number_input("Toplam Oda Sayısı (Örn: 3.0)", min_value=1.0, max_value=10.0, value=3.0, step=0.5)
    user_inputs['building_age'] = st.number_input("Bina Yaşı", min_value=0.0, max_value=50.0, value=0.0, step=1.0)
    user_inputs['floor_number'] = st.number_input("Bulunduğu Kat", min_value=-2.0, max_value=50.0, value=3.0, step=1.0)
    user_inputs['total_floors'] = st.number_input("Toplam Kat Sayısı", min_value=1.0, max_value=50.0, value=5.0, step=1.0)
    user_inputs['bathroom_count'] = st.number_input("Banyo Sayısı", min_value=1.0, max_value=5.0, value=1.0, step=1.0)
    user_inputs['maintenance_fee'] = st.number_input("Aidat (TL)", min_value=0.0, max_value=5000.0, value=0.0, step=100.0)

    # Kategorik Girdiler (Select Box/Text Input)
    user_inputs['property_type'] = st.selectbox("Emlak Tipi", options=prop_type_options, index=0)
    
    # Not: Semt/Mahalle listesi çok uzun olacağı için şimdilik Text Input bırakıyorum, 
    # ancak hocanızın bilgisayarında doğru çalışması için tam olarak 'Ahlatlıbel Mh.' gibi 
    # eğitim verisindeki formatta girilmelidir.
    user_inputs['neighborhood'] = st.text_input("Semt/Mahalle Adı (Eğitim verinizdeki gibi)", value='Ahlatlıbel Mh.')
    
    user_inputs['kitchen_type'] = st.selectbox("Mutfak Tipi", options=kitchen_type_options, index=0)
    user_inputs['balcony'] = st.selectbox("Balkon Var mı?", options=binary_options[:2], index=0) # Var/Yok
    user_inputs['elevator'] = st.selectbox("Asansör Var mı?", options=binary_options[:2], index=0) # Var/Yok
    user_inputs['parking'] = st.selectbox("Otopark Tipi", options=['Açık Otopark', 'Kapalı Otopark', 'Yok'], index=0)
    user_inputs['furnished'] = st.selectbox("Eşyalı mı?", options=binary_options[2:4], index=1) # Hayır/Evet
    user_inputs['credit_eligible'] = st.selectbox("Krediye Uygun mu?", options=binary_options[3:5], index=0) # Evet/Hayır
    user_inputs['deed_status'] = st.selectbox("Tapu Durumu", options=['Müstakil Tapulu', 'Kat Mülkiyetli'], index=0)
    

# Ana Bölüm (Tahmin butonu ve sonuç)
if st.button("💰 Fiyatı Tahmin Et"):
    
    # 1. Tahmini Hesapla
    try:
        tahmin_fiyati = make_prediction_web(user_inputs, loaded_model, loaded_features)

        st.subheader("✅ Tahmin Sonucu")
        
        # Sonucu daha okunabilir formatta gösterme
        st.success(f"Tahmin Edilen Emlak Fiyatı:")
        st.markdown(f"**<p style='font-size: 40px;'>{tahmin_fiyati:,.2f} TL</p>**", unsafe_allow_html=True)
        
        st.info("Logaritmik dönüşümün tersine çevrilmiş halidir.")

    except Exception as e:
        st.error(f"Tahmin hesaplanırken bir sorun oluştu. Lütfen girdi değerlerini kontrol edin: {e}")