# Emlak Fiyat Tahmin Uygulaması (House Price Prediction System)

Bu proje, Ankara Çankaya ilçesindeki konut ilanlarına ait özellikleri kullanarak
emlak fiyatı tahmini yapan bir makine öğrenmesi uygulamasıdır. Proje; veri toplama,
ön işleme, model geliştirme, değerlendirme ve bir web arayüzü ile sunum aşamalarını
içeren uçtan uca bir veri bilimi çalışmasıdır.

---

## Proje Amacı
- Konut fiyatlarını etkileyen temel faktörleri analiz etmek  
- Makine öğrenmesi modelleri ile fiyat tahmini yapmak  
- Eğitilen modeli bir web uygulaması üzerinden kullanılabilir hale getirmek  
- Teorik veri bilimi bilgisini pratik bir problem üzerinde uygulamak  

---

## Kullanılan Teknolojiler
- Python  
- Pandas, NumPy  
- Scikit-learn  
- XGBoost, Gradient Boosting, Random Forest  
- Streamlit  
- Matplotlib, Seaborn  
- Jupyter Notebook  

---

## Veri Seti
- Veri seti, sahibinden.com üzerinden **manuel olarak** toplanmıştır.  
- Çankaya ilçesindeki farklı mahallelerden 1200+ konut ilanı içermektedir.  
- Telif ve kullanım hassasiyetleri nedeniyle **ham veri seti repository’de paylaşılmamaktadır**.  

Kullanılan temel özellikler:
- Konut tipi (daire, villa, rezidans vb.)  
- Brüt / net alan  
- Oda sayısı  
- Bina yaşı  
- Kat bilgisi  
- Otopark, asansör, balkon gibi nitelikler  
- Mahalle bilgisi  
- Satış fiyatı (hedef değişken)  

---

## Veri Ön İşleme
- Metinsel alanlar sayısal formata dönüştürüldü  
- Eksik veriler uygun yöntemlerle dolduruldu  
- Kategorik değişkenler one-hot encoding ile dönüştürüldü  
- Fiyat ve alan değişkenlerine logaritmik dönüşüm uygulandı  
- Toplamda 47 özellikten oluşan bir özellik uzayı elde edildi  

---

## Model Geliştirme
Projede birden fazla regresyon modeli denenmiş ve karşılaştırılmıştır:
- Random Forest Regressor  
- XGBoost Regressor  
- Gradient Boosting Regressor  

Model performansları R², MAE ve MSE metrikleri kullanılarak
K-Fold Cross Validation ile değerlendirilmiştir.

Karşılaştırmalar sonucunda **Random Forest Regressor**, genel veri seti üzerinde
en dengeli performansı gösterdiği için nihai model olarak seçilmiştir.

---

## Model Eğitimi (Notebook)
Model eğitimi ve deneysel çalışmalar aşağıdaki dosyada yer almaktadır:

`House_price_guessing_system.ipynb`

Bu notebook içerisinde:
- Veri temizleme  
- Feature engineering  
- Model karşılaştırmaları  
- Performans analizleri  
- Görselleştirmeler  

bulunmaktadır.

---

## Web Uygulaması
Eğitilen model, Streamlit kullanılarak basit bir web arayüzü ile sunulmuştur.

- Kullanıcıdan konut özellikleri alınır  
- Model ile fiyat tahmini yapılır  
- Tahmin sonucu kullanıcıya anlık olarak gösterilir  

Uygulama dosyası: `app.py`

---

## Model Dosyaları
- `random_forest_modeli.pkl` → Eğitilmiş Random Forest modeli  
- `ozellik_isimleri.pkl` → Modelin beklediği özellik sırası  

Bu dosyalar, eğitim sonrası deployment amacıyla kaydedilmiştir.

---

## Çalıştırma (Yerel)

```bash
conda env create -f environment.yml
conda activate <environment_name>
streamlit run app.py

## Not
Bu proje, bir üniversite dersi kapsamında geliştirilmiş akademik bir çalışmadır.
Ham veri seti, veri gizliliği ve telif hassasiyetleri nedeniyle repository’de
paylaşılmamaktadır. Model eğitimi, veri ön işleme adımları ve deneysel çalışmalar
`House_price_guessing_system.ipynb` dosyasında detaylı olarak yer almaktadır.
