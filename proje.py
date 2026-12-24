import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Veriyi yükle
df1 = pd.read_csv("O01_Restoran_Bahsis.csv")

# 2. Boyut, eksik değer ve hedef dağılımı
print("Boyut:", df1.shape)
print("Eksik değerler:\n", df1.isnull().sum())
print("Hedef (high_tip) dağılımı:\n", df1["high_tip"].value_counts())

# 3. X ve y ayır
X1 = df1.drop(columns=["high_tip"])
y1 = df1["high_tip"]

# 4. %80 eğitim / %20 test ayır (sınıf oranını koruyarak)
X1_train, X1_test, y1_train, y1_test = train_test_split(
    X1, y1, test_size=0.2, random_state=42, stratify=y1
)
print("Eğitim:", X1_train.shape, "Test:", X1_test.shape)

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Sayısal ve kategorik sütunları ayır (veri sızıntısını önlemek için Pipeline içinde işleyeceğiz)
kategorik_sutunlar = ["sex", "smoker", "day", "time"]
sayisal_sutunlar = ["total_bill", "size"]

on_isleme = ColumnTransformer([
    ("num", StandardScaler(), sayisal_sutunlar),
    ("cat", OneHotEncoder(handle_unknown="ignore"), kategorik_sutunlar),
])

modeller1 = {
    "LogisticRegression": LogisticRegression(max_iter=1000),
    "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
    "GradientBoosting": GradientBoostingClassifier(random_state=42),
}

sonuclar1 = []
for ad, model in modeller1.items():
  # Ön işleme + modeli tek boru hatta birleştir
  boru_hatti = Pipeline([("prep", on_isleme), ("model", model)])
  boru_hatti.fit(X1_train, y1_train)
  tahmin = boru_hatti.predict(X1_test)
  sonuclar1.append({
      "Model": ad,
      "Accuracy": round(accuracy_score(y1_test, tahmin), 4),
      "F1": round(f1_score(y1_test, tahmin), 4),
  })

print("\n--- 1. VERİ KÜMESİ (O01) SONUÇLARI ---")
print(pd.DataFrame(sonuclar1).to_string(index=False))

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Veriyi yükle
df2 = pd.read_csv("O02_Firma_Yatirim_Tutari.csv")
print("\n--- 2. VERİ KÜMESİ (O02) BOYUT:", df2.shape)
print("Eksik değerler:\n", df2.isnull().sum())

# 2. X ve y ayır (%80 eğitim / %20 test)
X2 = df2.drop(columns=["invest"])
y2 = df2["invest"]
X2_train, X2_test, y2_train, y2_test = train_test_split(
    X2, y2, test_size=0.2, random_state=42
)

# 3. En az 3 farklı regresyon algoritması
modeller2 = {
    "LinearRegression": LinearRegression(),
    "RandomForestRegressor": RandomForestRegressor(
        n_estimators=200, random_state=42
    ),
    "GradientBoostingRegressor": GradientBoostingRegressor(random_state=42),
}

sonuclar2 = []
for ad, model in modeller2.items():
  boru_hatti = Pipeline([("scaler", StandardScaler()), ("model", model)])
  boru_hatti.fit(X2_train, y2_train)
  tahmin = boru_hatti.predict(X2_test)
  sonuclar2.append({
      "Model": ad,
      "MAE": round(mean_absolute_error(y2_test, tahmin), 3),
      "R2": round(r2_score(y2_test, tahmin), 4),
  })

print(pd.DataFrame(sonuclar2).to_string(index=False))

# 1. Veriyi yükle
df3 = pd.read_csv("O03_Okul_Basari.csv")
print("\n--- 3. VERİ KÜMESİ (O03) BOYUT:", df3.shape)
print("Eksik değerler:\n", df3.isnull().sum())

# 2. X ve y ayır (%80 eğitim / %20 test, sınıf dengesini koruyarak)
X3 = df3.drop(columns=["high_achievement"])
y3 = df3["high_achievement"]
X3_train, X3_test, y3_train, y3_test = train_test_split(
    X3, y3, test_size=0.2, random_state=42, stratify=y3
)

# 3. En az 3 farklı sınıflandırma algoritması
modeller3 = {
    "LogisticRegression": LogisticRegression(max_iter=1000),
    "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
    "GradientBoosting": GradientBoostingClassifier(random_state=42),
}

sonuclar3 = []
for ad, model in modeller3.items():
  boru_hatti = Pipeline([("scaler", StandardScaler()), ("model", model)])
  boru_hatti.fit(X3_train, y3_train)
  tahmin = boru_hatti.predict(X3_test)
  sonuclar3.append({
      "Model": ad,
      "Accuracy": round(accuracy_score(y3_test, tahmin), 4),
      "F1": round(f1_score(y3_test, tahmin), 4),
  })

print(pd.DataFrame(sonuclar3).to_string(index=False))
