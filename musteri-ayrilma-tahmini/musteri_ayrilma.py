"""
Müşteri Ayrılma Tahmini - Makine Öğrenmesi Ara Ödev

Amaç: Müşterilerin ayrılma durumunu sınıflandırma modelleri ile tahmin etmek.
Kütüphaneler: NumPy, Pandas, Scikit-learn.
Çalıştırma:
    pip install -r requirements.txt
    python musteri_ayrilma.py
Veri seti sentetik olarak üretilir. churn: 0 = kalır, 1 = ayrılır.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score,
    recall_score, f1_score
)

RANDOM_STATE = 42


def veri_olustur(n=500):
    """Tekrarlanabilir sentetik müşteri verisi oluşturur."""
    rng = np.random.default_rng(RANDOM_STATE)
    yas = rng.integers(18, 71, n).astype(float)
    gelir = rng.integers(20000, 120001, n).astype(float)
    sure = rng.integers(1, 73, n).astype(float)
    destek = rng.poisson(3, n)
    sehir = rng.choice(["Istanbul", "Ankara", "Izmir", "Bursa"], n)
    uyelik = rng.choice(["Temel", "Standart", "Premium"], n,
                       p=[0.4, 0.35, 0.25])

    # Ayrılma olasılığı: kısa abonelik ve çok destek talebi riski artırır.
    skor = (-1.0 + 0.35 * (destek - 3) - 0.035 * (sure - 24)
            + 0.000004 * (50000 - gelir)
            + 0.35 * (uyelik == "Temel")
            - 0.25 * (uyelik == "Premium"))
    olasilik = 1 / (1 + np.exp(-skor))
    churn = rng.binomial(1, olasilik)

    df = pd.DataFrame({
        "yas": yas, "gelir": gelir, "abonelik_suresi": sure,
        "destek_talebi_sayisi": destek, "sehir": sehir,
        "uyelik_tipi": uyelik, "churn": churn
    })

    # Ön işleme pratiği için eksik değerler eklenir.
    for sutun in ["yas", "gelir", "abonelik_suresi", "sehir"]:
        indeks = rng.choice(df.index, size=10, replace=False)
        df.loc[indeks, sutun] = np.nan
    return df


def ozellik_uret(df):
    """Hedef bilgisi kullanmadan yeni öznitelik üretir."""
    df = df.copy()
    df["destek_talebi_var_mi"] = (
        df["destek_talebi_sayisi"] > 0
    ).astype(int)
    return df


def metrikler(y, tahmin):
    return {
        "Accuracy": accuracy_score(y, tahmin),
        "Precision": precision_score(y, tahmin, zero_division=0),
        "Recall": recall_score(y, tahmin, zero_division=0),
        "F1-score": f1_score(y, tahmin, zero_division=0)
    }


def main():
    # 1-2. Veri setinin hazırlanması
    df = veri_olustur()
    print("1. VERİ SETİ")
    print(df.head())
    print("Boyut (satır, sütun):", df.shape)

    # 3. Temel veri inceleme
    print("\n2. HEDEF DEĞİŞKEN DAĞILIMI")
    print(df["churn"].value_counts().sort_index())
    print("0 = kalır, 1 = ayrılır")

    # 4. Eksik değer kontrolü
    print("\n3. EKSİK DEĞERLER")
    print(df.isnull().sum())

    # 7. Öznitelik üretimi
    df = ozellik_uret(df)
    print("\nYeni öznitelik: destek_talebi_var_mi")
    print(df[["destek_talebi_sayisi", "destek_talebi_var_mi"]].head())

    X = df.drop(columns="churn")
    y = df["churn"]

    # 8. Önce %20 test, kalan %80'den %25 validation ayır.
    # Nihai oranlar: %60 train, %20 validation, %20 test.
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25,
        stratify=y_train_val, random_state=RANDOM_STATE
    )
    print("\n4. VERİ BÖLÜMLERİ")
    print(f"Train: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}")

    sayisal = ["yas", "gelir", "abonelik_suresi",
               "destek_talebi_sayisi", "destek_talebi_var_mi"]
    kategorik = ["sehir", "uyelik_tipi"]

    # 4-6. Eksik değerleri doldurma, ölçekleme ve One-Hot Encoding.
    # İşlemler sadece eğitim verisinden öğrenilir.
    on_isleme = ColumnTransformer([
        ("sayisal", Pipeline([
            ("doldur", SimpleImputer(strategy="median")),
            ("olcekle", StandardScaler())
        ]), sayisal),
        ("kategorik", Pipeline([
            ("doldur", SimpleImputer(strategy="most_frequent")),
            ("kodla", OneHotEncoder(handle_unknown="ignore"))
        ]), kategorik)
    ])

    # 9. İki sınıflandırma modeli
    modeller = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=5)
    }

    # 10. Validation üzerinde karşılaştırma (F1-score)
    print("\n5. VALIDATION SONUÇLARI")
    egitilen = {}
    sonuclar = {}
    for ad, model in modeller.items():
        akis = Pipeline([
            ("on_isleme", on_isleme),
            ("model", model)
        ])
        akis.fit(X_train, y_train)
        tahmin = akis.predict(X_val)
        skorlar = metrikler(y_val, tahmin)
        egitilen[ad] = akis
        sonuclar[ad] = skorlar
        print(f"\n{ad}")
        for metrik, deger in skorlar.items():
            print(f"{metrik}: {deger:.4f}")

    en_iyi = max(sonuclar, key=lambda ad: sonuclar[ad]["F1-score"])
    print("\nSeçilen model:", en_iyi)
    print("Seçim ölçütü: Validation F1-score")

    # 11. Test seti yalnızca seçilen modeli değerlendirmek için kullanılır.
    test_tahmin = egitilen[en_iyi].predict(X_test)
    print("\n6. TEST SONUÇLARI")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, test_tahmin, labels=[0, 1]))
    print("Satırlar: gerçek sınıf, sütunlar: tahmin edilen sınıf.")
    for metrik, deger in metrikler(y_test, test_tahmin).items():
        print(f"{metrik}: {deger:.4f}")

    # 12. Sonuç yorumu
    print("\n7. SONUÇ YORUMU")
    print(f"{en_iyi}, validation F1-score ölçütüne göre seçildi.")
    if en_iyi == "Logistic Regression":
        print("Doğrusal ilişkileri modelleyebilmesi sentetik verinin "
              "üretim yapısına uygun olabilir.")
    else:
        print("Benzer özelliklere sahip müşterilerin komşuluk ilişkileri "
              "ayrılma tahmininde faydalı olmuş olabilir.")
    print("Veri sentetik olduğu için sonuçlar gerçek müşteri verisine "
          "doğrudan genellenmemelidir.")


if __name__ == "__main__":
    main()
