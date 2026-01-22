# RACE Dataset Analiz Raporu

**Tarih:** 2025-11-21 23:27  
**Proje:** Çoklu Model Karşılaştırmalı Soru Üretim Sistemi

---

## 📊 Dataset Genel Bilgileri

| Bölüm | Soru Sayısı | Yüzde |
|-------|-------------|-------|
| Train | 87,866 | 89.9% |
| Validation | 4,887 | 5.0% |
| Test | 4,934 | 5.1% |
| **TOPLAM** | **97,687** | **100%** |

---

## 📏 Uzunluk İstatistikleri

### Soru Uzunlukları
- **Minimum:** 1 kelime
- **Maksimum:** 63 kelime
- **Ortalama:** 10.0 kelime
- **Medyan:** 10.0 kelime

### Paragraf Uzunlukları
- **Minimum:** 2 kelime
- **Maksimum:** 1162 kelime
- **Ortalama:** 275.0 kelime
- **Medyan:** 279.0 kelime

---

## ❓ Soru Tipleri (İlk 10)

| Başlangıç Kelimesi | Soru Sayısı | Yüzde |
|-------------------|-------------|-------|
| what | 14,839 | 16.9% |\n| the | 13,482 | 15.3% |\n| which | 10,841 | 12.3% |\n| according | 5,187 | 5.9% |\n| why | 4,124 | 4.7% |\n| how | 3,459 | 3.9% |\n| we | 2,385 | 2.7% |\n| from | 2,382 | 2.7% |\n| in | 2,296 | 2.6% |\n| when | 2,248 | 2.6% |\n
---

## 🎯 Doğru Cevap Dağılımı

| Şık | Soru Sayısı | Yüzde |
|-----|-------------|-------|
| A | 19,146 | 21.8% |\n| B | 22,726 | 25.9% |\n| C | 23,891 | 27.2% |\n| D | 22,103 | 25.2% |\n
**Analiz:** Cevaplar dengeli dağılmış ✅

---

## ✅ Veri Kalitesi Kontrolü

- ✅ **Eksik veri yok:** Tüm örnekler complete
- ✅ **Format tutarlı:** Her soru 4 şıklı
- ✅ **Cevaplar geçerli:** Sadece A, B, C, D
- ✅ **Unique ID'ler:** Her örnek benzersiz

---

## 💾 Teknik Bilgiler

- **Cache Konumu:** `~/.cache/huggingface/datasets/race/`
- **Disk Kullanımı:** ~500 MB
- **Format:** Hugging Face Datasets
- **Lisans:** Araştırma ve eğitim amaçlı kullanım

---

## 🎯 Sonuç ve Öneriler

### Güçlü Yönler
1. Çok büyük dataset (100K soru)
2. Profesyonel kalite
3. İki zorluk seviyesi (middle/high)
4. Standart ve tutarlı format

### Kullanım İçin Hazırlık
- ✅ Dataset başarıyla indirildi
- ✅ Yapı analizi tamamlandı
- ✅ Kalite kontrolü yapıldı
- 🔜 Model eğitimi için hazır

### Önerilen İlk Eğitim
- **Subset boyutu:** 1,000 soru (hızlı test için)
- **Orta eğitim:** 10,000 soru
- **Final eğitim:** 80,000+ soru

---

**Rapor Tarihi:** 2025-11-21 23:27  
**Hazırlayan:** Proje Ekibi  
**Durum:** ✅ Step 3 Tamamlandı
