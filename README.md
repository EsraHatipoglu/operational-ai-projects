# Operational AI Projects | Operasyonel Yapay Zeka Projeleri

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-Data%20Analysis-150458?logo=pandas&logoColor=white)

> Comparative machine learning experiments across **2 binary classification** and **1 regression** dataset (9 models total), built with leak-free `Pipeline` and `ColumnTransformer` preprocessing.
>
> *Veri sızıntısını önleyen `Pipeline` ve `ColumnTransformer` mimarisiyle geliştirilmiş **2 ikili sınıflandırma** ve **1 regresyon** problemi üzerinde karşılaştırmalı makine öğrenmesi çalışmaları (toplam 9 model).*

---

## English

### Overview

This repository compares three machine learning algorithms on each of three tabular datasets representing real-world operational problems (9 trained models in total):

| Dataset | Shape | Target | Task | Missing Values |
| :--- | :---: | :---: | :---: | :---: |
| `O01_Restoran_Bahsis.csv` | 244 × 7 | `high_tip` (0: 135, 1: 109) | Binary Classification | 0 |
| `O02_Firma_Yatirim_Tutari.csv` | 220 × 3 | `invest` (`value`, `capital` features) | Regression | 0 |
| `O03_Okul_Basari.csv` | 303 × 9 | `high_achievement` | Binary Classification | 0 |

### Methodology

- **Train / Test Split:** 80% / 20% with `random_state=42` for reproducibility (`stratify=y` applied on classification tasks to preserve class ratios).
- **Leak-Free Preprocessing:** All scaling (`StandardScaler`) and categorical encoding (`OneHotEncoder(handle_unknown="ignore")`) steps are encapsulated inside `scikit-learn` `Pipeline` and `ColumnTransformer` objects so transformations are fit strictly on training data.
- **Evaluation Metrics:** `Accuracy` & `F1-Score` for classification; `MAE` & `R²` for regression.

### Results

#### 1. Restaurant Tipping (`O01_Restoran_Bahsis.csv`) — *Binary Classification*

| Model | Accuracy | F1-Score |
| :--- | :---: | :---: |
| **Logistic Regression** | **0.6735** | **0.6364** |
| Random Forest Classifier | 0.5918 | 0.5000 |
| Gradient Boosting Classifier | 0.5714 | 0.5532 |

*Takeaway:* With only 244 rows and expanded one-hot encoded features, Logistic Regression's lower-variance linear boundary generalized best and avoided overfitting.

#### 2. Firm Investment Amount (`O02_Firma_Yatirim_Tutari.csv`) — *Regression*

| Model | MAE | R² |
| :--- | :---: | :---: |
| Linear Regression | 41.890 | 0.9306 |
| **Random Forest Regressor** | **29.770** | **0.9478** |
| Gradient Boosting Regressor | 34.616 | 0.9316 |

*Takeaway:* All three models explained over 93% of variance; Random Forest Regressor captured nonlinear investment growth at higher firm values and capital levels most accurately.

#### 3. School Achievement (`O03_Okul_Basari.csv`) — *Binary Classification*

| Model | Accuracy | F1-Score |
| :--- | :---: | :---: |
| **Logistic Regression** | **0.8852** | **0.8679** |
| **Random Forest Classifier** | **0.8852** | **0.8679** |
| Gradient Boosting Classifier | 0.8689 | 0.8462 |

*Takeaway:* Strong, largely linear predictive features (`LOWINC`, `AVYRSEXP`, `AVSALK`, `PERSPENK`, `PTRATIO`, `PCTAF`, `PCTCHRT`, `PCTYRRND`) allowed both Logistic Regression and Random Forest to tie at 88.52% accuracy.

### Summary Table

| Dataset | Best Model | Best Score |
| :--- | :--- | :--- |
| Restaurant Tipping (`O01`) | Logistic Regression | Accuracy: `0.6735` / F1: `0.6364` |
| Firm Investment (`O02`) | Random Forest Regressor | MAE: `29.770` / R²: `0.9478` |
| School Achievement (`O03`) | Logistic Regression & Random Forest | Accuracy: `0.8852` / F1: `0.8679` |

### How to Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Place the dataset CSV files in the project root directory:
   - `O01_Restoran_Bahsis.csv`
   - `O02_Firma_Yatirim_Tutari.csv`
   - `O03_Okul_Basari.csv`
   > **Note:** Course dataset CSV files are not included in this repository.
3. Run the script:
   ```bash
   python proje.py
   ```

---

## Türkçe

### Genel Bakış

Bu depo, operasyonel problemleri temsil eden üç farklı CSV veri kümesi üzerinde ikili sınıflandırma ve regresyon modellerini karşılaştırmaktadır (toplam 9 model denemesi):

| Veri Kümesi | Boyut | Hedef Değişken | Problem Türü | Eksik Değer |
| :--- | :---: | :---: | :---: | :---: |
| `O01_Restoran_Bahsis.csv` | 244 × 7 | `high_tip` (0: 135, 1: 109) | İkili Sınıflandırma | 0 |
| `O02_Firma_Yatirim_Tutari.csv` | 220 × 3 | `invest` (`value`, `capital` girdileri) | Regresyon | 0 |
| `O03_Okul_Basari.csv` | 303 × 9 | `high_achievement` | İkili Sınıflandırma | 0 |

### Yöntem ve Ön İşleme

- **Eğitim / Test Ayrımı:** Tekrarlanabilirlik için `random_state=42` sabitiyle %80 eğitim / %20 test ayrımı uygulanmış; sınıflandırma görevlerinde sınıf dağılımını korumak amacıyla katmanlı örnekleme (`stratify=y`) kullanılmıştır.
- **Veri Sızıntısı Önleme:** Sayısal ölçekleme (`StandardScaler`) ve kategorik kodlama (`OneHotEncoder(handle_unknown="ignore")`) adımları `Pipeline` ve `ColumnTransformer` yapıları içine alınmıştır.
- **Metrikler:** Sınıflandırmada `Accuracy` ve `F1-Skoru`; regresyonda `MAE` ve `R²`.

### Sonuçlar ve Değerlendirme

#### 1. Restoran Bahşiş Durumu (`O01_Restoran_Bahsis.csv`)

| Algoritma | Accuracy | F1-Skoru |
| :--- | :---: | :---: |
| **Logistic Regression** | **0.6735** | **0.6364** |
| Random Forest Classifier | 0.5918 | 0.5000 |
| Gradient Boosting Classifier | 0.5714 | 0.5532 |

*Yorum:* Küçük örneklem (244 satır) ve kategorik kodlama sonrası genişleyen özellik uzayında, düşük varyanslı doğrusal karar sınırı çizen Logistic Regression aşırı uyumu sınırlayarak en dengeli sonucu vermiştir.

#### 2. Firma Yatırım Tutarı (`O02_Firma_Yatirim_Tutari.csv`)

| Algoritma | MAE | R² |
| :--- | :---: | :---: |
| Linear Regression | 41.890 | 0.9306 |
| **Random Forest Regressor** | **29.770** | **0.9478** |
| Gradient Boosting Regressor | 34.616 | 0.9316 |

*Yorum:* Üç model de varyansın %93'ünden fazlasını açıklamıştır; doğrusal olmayan yatırım artışlarını bölgesel eşiklerle modelleyen Random Forest Regressor en düşük hata ve en yüksek R² değerini elde etmiştir.

#### 3. Okul Başarı Durumu (`O03_Okul_Basari.csv`)

| Algoritma | Accuracy | F1-Skoru |
| :--- | :---: | :---: |
| **Logistic Regression** | **0.8852** | **0.8679** |
| **Random Forest Classifier** | **0.8852** | **0.8679** |
| Gradient Boosting Classifier | 0.8689 | 0.8462 |

*Yorum:* Güçlü ve büyük ölçüde doğrusal ayrışan açıklayıcı değişkenler sayesinde Logistic Regression ve Random Forest Classifier %88.52 doğruluk ve `0.8679` F1-skoruyla eşit en yüksek performansı göstermiştir.

### Çalıştırma

```bash
pip install -r requirements.txt
python proje.py
```

> **Not:** Ders kapsamında kullanılan `.csv` veri dosyaları (`O01_Restoran_Bahsis.csv`, `O02_Firma_Yatirim_Tutari.csv`, `O03_Okul_Basari.csv`) bu depoya dahil edilmemiştir. Kodu çalıştırmadan önce bu dosyaları proje ana dizinine ekleyiniz.

---

## Tech Stack

- **Language:** Python
- **Libraries:** `pandas`, `scikit-learn`
- **Author:** Esra Hatipoğlu — [GitHub](https://github.com/EsraHatipoglu)
