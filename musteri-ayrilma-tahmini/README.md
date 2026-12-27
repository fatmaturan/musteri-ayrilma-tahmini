# Müşteri Ayrılma Tahmini ile Temel Makine Öğrenmesi Akışı

## Proje Açıklaması

Bu proje, Türkiye Yapay Zekâ Akademisi Makine Öğrenmesi ara ödevi kapsamında hazırlanmıştır. Projenin amacı, müşterilerin aboneliklerini sonlandırıp sonlandırmayacağını tahmin etmek ve temel makine öğrenmesi adımlarını uygulamalı olarak gerçekleştirmektir.

Çalışmada Python programlama dili kullanılmış, sentetik müşteri verileri üzerinde veri ön işleme, özellik mühendisliği, model eğitimi ve model değerlendirme işlemleri gerçekleştirilmiştir.

## Kullanılan Teknolojiler ve Kütüphaneler

- Python
- NumPy
- Pandas
- Scikit-learn

## 1. Veri Setinin Oluşturulması

Projede 500 satırdan oluşan sentetik bir müşteri veri seti kullanılmıştır. Veri seti Python ve Pandas kütüphanesi yardımıyla oluşturulmuştur.

Veri setinde müşteri özellikleri ve müşterinin ayrılma durumunu ifade eden hedef değişken bulunmaktadır.

Hedef değişken:

- `0`: Müşteri ayrılmadı.
- `1`: Müşteri ayrıldı.

Veri seti eğitim amacıyla oluşturulmuş olup gerçek müşteri verisi değildir.

## 2. Veri Setinin İncelenmesi

Pandas kütüphanesi kullanılarak veri seti üzerinde aşağıdaki incelemeler gerçekleştirilmiştir:

- İlk beş satırın görüntülenmesi (`head()`).
- Veri setinin boyutunun incelenmesi (`shape`).
- Sütunların ve veri tiplerinin incelenmesi (`info()`).
- Temel istatistiksel bilgilerin görüntülenmesi (`describe()`).
- Eksik değerlerin kontrol edilmesi (`isnull().sum()`).
- Hedef değişkenin sınıf dağılımının incelenmesi (`value_counts()`).

## 3. Eksik Verilerin İşlenmesi

Veri setindeki eksik değerler kontrol edilmiş ve veri ön işleme aşamasında uygun yöntemlerle doldurulmuştur.

- Sayısal değişkenlerde medyan (`median`) yöntemi.
- Kategorik değişkenlerde en sık görülen değer (`most_frequent`) yöntemi.

Bu işlemler `SimpleImputer` kullanılarak gerçekleştirilmiştir.

## 4. Kategorik Değişkenlerin Dönüştürülmesi

Makine öğrenmesi algoritmalarının kategorik değişkenleri sayısal olarak işleyebilmesi için One-Hot Encoding yöntemi uygulanmıştır.

Bu işlem Scikit-learn kütüphanesindeki `OneHotEncoder` sınıfı kullanılarak gerçekleştirilmiştir.

## 5. Özellik Ölçeklendirme

Sayısal değişkenlerin farklı ölçeklerde bulunmasının model performansı üzerindeki etkisini azaltmak amacıyla `StandardScaler` kullanılmıştır.

Özellikle mesafe tabanlı bir algoritma olan KNN için özellik ölçeklendirme önemlidir.

## 6. Özellik Mühendisliği (Feature Engineering)

Mevcut değişkenlerden yararlanılarak yeni bir özellik oluşturulmuştur.

Oluşturulan özellik:

`destek_talebi_var_mi`

Bu özellik, müşterinin destek talebinde bulunup bulunmadığını ifade etmektedir.

- `0`: Destek talebi bulunmamaktadır.
- `1`: Destek talebi bulunmaktadır.

Özellik mühendisliği ile modelin müşteri davranışlarına ilişkin ek bilgilerden yararlanması amaçlanmıştır.

## 7. Eğitim, Doğrulama ve Test Kümelerinin Oluşturulması

Veri seti eğitim, doğrulama ve test olmak üzere üç farklı kümeye ayrılmıştır.

| Veri Kümesi | Oran | Örnek Sayısı |
| --- | --- | --- |
| Eğitim (Train) | %60 | 300 |
| Doğrulama (Validation) | %20 | 100 |
| Test | %20 | 100 |

Veri setinin bölünmesi sırasında `train_test_split` fonksiyonu kullanılmıştır. Sınıf dağılımının korunması amacıyla `stratify` parametresinden yararlanılmıştır.

Veri ön işleme adımları `Pipeline` ve `ColumnTransformer` yapıları kullanılarak gerçekleştirilmiştir. Böylece veri sızıntısının (Data Leakage) önlenmesi amaçlanmıştır.

## 8. Makine Öğrenmesi Modellerinin Eğitilmesi

Projede iki farklı sınıflandırma algoritması kullanılmıştır.

### Logistic Regression

İkili sınıflandırma problemlerinde yaygın olarak kullanılan bir makine öğrenmesi algoritmasıdır. Müşterinin ayrılma olasılığını tahmin etmek amacıyla kullanılmıştır.

### K-Nearest Neighbors (KNN)

Bir örneğin sınıfını, kendisine en yakın komşuların sınıflarına göre belirleyen bir makine öğrenmesi algoritmasıdır.

Her iki model eğitim veri seti üzerinde eğitilmiştir.

## 9. Modellerin Karşılaştırılması ve Model Seçimi

Eğitilen modeller doğrulama veri seti üzerinde değerlendirilmiştir.

Model performanslarının karşılaştırılmasında aşağıdaki metrikler kullanılmıştır:

- Accuracy
- Precision
- Recall
- F1-score

### Doğrulama Kümesi Sonuçları

| Model | Accuracy | Precision | Recall | F1-score |
| --- | --- | --- | --- | --- |
| Logistic Regression | 0.7900 | 0.5000 | 0.1429 | 0.2222 |
| KNN | 0.7700 | 0.3333 | 0.0952 | 0.1481 |

Doğrulama kümesinde daha yüksek F1-score değerine sahip olan Logistic Regression modeli seçilmiştir.

Seçilen model test veri seti üzerinde değerlendirilmiştir.

## 10. Model Performansının Değerlendirilmesi

Modelin performansını değerlendirmek amacıyla Scikit-learn kütüphanesindeki değerlendirme metrikleri kullanılmıştır.

- `accuracy_score`
- `precision_score`
- `recall_score`
- `f1_score`
- `confusion_matrix`
- `classification_report`

### Test Kümesi Sonuçları

Seçilen Logistic Regression modelinin test kümesi üzerindeki performansı aşağıdaki gibidir:

| Metrik | Değer |
| --- | --- |
| Accuracy | 0.7900 |
| Precision | 0.5000 |
| Recall | 0.1429 |
| F1-score | 0.2222 |

### Confusion Matrix (Karmaşıklık Matrisi)

| Gerçek / Tahmin | Ayrılmadı (0) | Ayrıldı (1) |
| --- | --- | --- |
| Ayrılmadı (0) | 76 | 3 |
| Ayrıldı (1) | 18 | 3 |

## 11. Sonuçların Yorumlanması

Doğrulama kümesi sonuçları incelendiğinde Logistic Regression modelinin KNN modeline göre daha yüksek F1-score değerine sahip olduğu görülmektedir. Bu nedenle nihai model olarak Logistic Regression seçilmiştir.

Test kümesinde model %79 doğruluk oranı elde etmiştir. Ancak Recall değerinin düşük olması, modelin ayrılan müşterilerin büyük bir kısmını doğru şekilde tespit edemediğini göstermektedir.

Bu durum, özellikle dengesiz sınıflandırma problemlerinde yalnızca Accuracy değerinin değerlendirilmesinin yeterli olmadığını göstermektedir.

Model performansını iyileştirmek amacıyla gelecekte aşağıdaki çalışmalar gerçekleştirilebilir:

- Daha fazla veri kullanılması.
- Sınıf dengesizliğinin giderilmesi.
- Yeni özelliklerin oluşturulması.
- Hiperparametre optimizasyonu.
- Farklı makine öğrenmesi algoritmalarının denenmesi.
- Gerçek müşteri verileriyle modelin değerlendirilmesi.

## 12. Proje Dosyaları

```text
musteri-ayrilma-tahmini/
│
├── musteri_ayrilma.py
├── requirements.txt
├── README.md
│
└── ekran görüntüsü/
    ├── f1.png
    └── f2.png
```

- `musteri_ayrilma.py`: Veri oluşturma, veri ön işleme, model eğitimi ve değerlendirme işlemlerini içeren Python dosyası.
- `requirements.txt`: Projede kullanılan gerekli Python kütüphaneleri.
- `README.md`: Projenin açıklamasını, uygulama adımlarını ve sonuçlarını içeren dosya.
- `ekran görüntüsü`: Projenin çalıştırılması sırasında elde edilen ekran görüntülerini içeren klasör.

## Kurulum ve Çalıştırma

### 1. Gerekli kütüphanelerin yüklenmesi

```bash
python -m pip install -r requirements.txt
```

### 2. Projenin çalıştırılması

```bash
python musteri_ayrilma.py
```

## Proje Ekran Görüntüleri

### Veri Seti ve Veri Ön İşleme Çıktıları

![Veri Seti ve Veri Ön İşleme Çıktıları](ekran%20görüntüsü/f1.png)

### Model Eğitimi ve Performans Değerlendirme Çıktıları

![Model Eğitimi ve Performans Değerlendirme Çıktıları](ekran%20görüntüsü/f2.png)

## Geliştirici

**Fatma Turan**

Türkiye Yapay Zekâ Akademisi

Makine Öğrenmesi Ara Ödevi