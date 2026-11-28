<div align="center">

# 🤟 RoboSignFormer

### Yardımcı Robotik Sistemler İçin 1,74M Parametreli 4-Akışlı İskelet Conv-Transformer Türk İşaret Dili (TİD) Tanıma Mimarisi
*A 1.74M-Parameter 4-Stream Skeletal Conv-Transformer for Signer-Independent Turkish Sign Language Recognition*

[![Code License](https://img.shields.io/badge/Code%20License-Apache%202.0-2563eb.svg)](LICENSE)
[![Weights License](https://img.shields.io/badge/Weights-CC%20BY--NC%204.0-f59e0b.svg)](MODEL_LICENSE.md)
[![AUTSL Top-1](https://img.shields.io/badge/AUTSL%20Test%20Top--1-91.37%25%20(1x)%20%7C%2092.04%25%20(Ensemble)-16a34a.svg)](#benchmarks-tr)
[![Params](https://img.shields.io/badge/Parameters-1.74M%20%7C%20108.2%20MFLOPs-7c3aed.svg)](#latency-tr)
[![Edge Target](https://img.shields.io/badge/Target-PC%20CPU%2FGPU%20%7C%20Jetson%20Orin%20Nano%2FNX%208GB-76b900.svg)](#ros2-tr)
[![ROS2](https://img.shields.io/badge/ROS2-Humble%20%7C%20Jazzy-22314e.svg)](package.xml)
[![Release](https://img.shields.io/badge/Release-v1.1.0-0ea5e9.svg)](https://github.com/feyyazekici/RoboSignFormer/releases)

**Geliştirici / Author:** Abdullah Feyyaz Ekici

[**🇹🇷 Türkçe Dokümantasyon**](#tr-docs) • [**🇬🇧 English Documentation**](#en-docs) • [**📊 Benchmark & Ablasyonlar**](#benchmarks-tr) • [**⚡ Gecikme Analizi**](#latency-tr) • [**⚠️ Sınırlamalar**](#limitations-tr) • [**🚀 Hızlı Kurulum**](#quickstart-tr) • [**📚 Atıf / Citation**](#citation)

<br />

<img src="assets/robosignformer_live_demo.gif" alt="RoboSignFormer Durum Makinesi ve ONNX Çıkarım Demosu" width="92%" />

*`robosignformer_jetson.onnx` (`1,74M` parametre, masaüstü CPU'da `2,15 ms` tek geçiş) ile çalışan `IDLE → SIGNING → CONFIRMED` durum makinesi (`SELAM → TESEKKUR → HASTANE`) ve `/robodost/tts_speak` ROS2 yayını.*

</div>

---

<a id="tr-docs"></a>

# 🇹🇷 Türkçe Dokümantasyon

## 1. Genel Bakış ve Motivasyon

Düşük güç tüketimli yardımcı hizmet robotlarında (**NVIDIA Jetson Orin Nano 8GB / Orin NX 8GB** gibi gömülü platformlar veya harici GPU bulunmayan masaüstü sistemler) izole Türk İşaret Dili (TİD) tanıma yapabilmek için ağır 3B-CNN ve Video-Transformer omurgalarının bellek ve hesaplama maliyetini düşürmek gerekir. Bunun yanında pratik kullanımda şu gereksinimler öne çıkar:
1. **Görülmemiş İşaretçiler (Signer-Independent Genelleme):** Sistemin eğitim kümesinde yer almayan yeni kullanıcılara genelleme yapabilmesi.
2. **Baskın El Farklılıkları (Sağlak / Solak Kullanım):** İşaretlerin sağ veya sol baskın el ile gerçekleştirilebilmesi.
3. **Kısmi Yüz Kapanması ve Kadraj Kısıtları:** Masa başı kullanımda alt gövde eklemlerinin kadraj dışında kalması veya yüz noktalarının takip kaybına uğraması.
4. **Arka Plan ve Aydınlatma Değişimi:** Ham RGB piksel modelleri yerine iskelet temsiline dayanarak arka plan bağımlılığının azaltılması.

**RoboSignFormer**, bu gereksinimler doğrultusunda tasarlanmış **1,74 Milyon eğitilebilir parametreli (`1.737.763` parametre, `108,20 MFLOPs`, `6,79 MB` ONNX FP32 / `~3,39 MB` TensorRT FP16)** 4-akışlı hibrit bir iskelet Conv-Transformer sistemidir. Omuz açıklığına göre ölçek normalizasyonu ve 52 kemik yönelim hesabı doğrudan `nn.Module` / ONNX hesaplama grafiğinin içine gömülüdür (`PyTorch vs. ONNX maks. mutlak fark = 1.79e-06`). Resmi **226 sınıflı AUTSL görülmemiş işaretçi (`unseen-signer`, `3.742` video) test ayrımında** damıtılmış tekil öğrenci model tek geçişte (`1x`) **`%91,37` Top-1 (`%95 GA: [90,51, 92,25]`, `%98,00` Top-5, `%91,20` Makro-F1)**, 3-tohum öğretmen topluluğu ise **`%92,04` Top-1 (`%98,56` Top-5)** doğruluk elde eder.

---

## 2. Mimari ve Mühendislik Tasarımı

```mermaid
flowchart LR
    A["Kamera Akışı\n(MediaPipe VIDEO Modu)"] --> B["32 Kare x 80 İskelet Noktası\n(8 Gövde + 30 Yüz + 42 El)\n+ Bilek-El Eşleştirme\n+ 1-5 Kare Kopma İnterpolasyonu"]
    B --> C["Grafik-İçi RoboSignFeatureEngineer\n(1111-B / Kare)"]
    C --> S1["Akış 1: Omuz-Normalizeli Gövde\n+ Yüz ve 6 Mimik Oranı"]
    C --> S2["Akış 2: Bilek-Yerel Eller\n+ 24 El-Yüz Yakınlık Mesafesi"]
    C --> S3["Akış 3: 52 Anatomik Kemik\nVektörü ve Birim Yönelimler"]
    C --> S4["Akış 4: Birinci Derece Zamansal\nEklem ve Kemik Hızları"]
    S1 & S2 & S3 & S4 --> D["Çok-Ölçekli Gruplu Conv1D\n(k=3, k=5)"]
    D --> E["4-Katman Pre-LN Transformer\n(d_model=192, nhead=6)"]
    E --> F["Kapılı Zamansal Dikkat Havuzlaması\n(Boş Kenar Kare Bastırma)"]
    F --> G["226 TİD İşaret Sınıfı\n(Opsiyonel 2x Ayna TTA)"]
```

### Temel Mimari Bileşenler
* **Grafik-İçi `1111-B` Biyomekanik Özellik Katmanı (`RoboSignFeatureEngineer`):** Ham `(B, 32, 80, 3)` MediaPipe VIDEO koordinatlarını doğrudan giriş olarak alır; omuz merkezleme ve omuz açıklığı ölçeklemesi, 6 el-dışı yüz açıklık oranı, bilek-yerel parmak geometrisi, **24 el–yüz yakınlık mesafesi**, **52 birim kemik yönelim vektörü** ve birinci derece eklem/kemik hızlarını ONNX/TensorRT grafiği içinde hesaplar (`1e-4` epsilon ile IEEE-754 FP16 alt taşma korumalı).
* **4-Akışlı Çok-Ölçekli Conv1D + 4-Katman Pre-LN Transformer:** Her kinematik akışı doğrusal projeksiyonların ardından gruplu çok-ölçekli zamansal evrişimden (`k=3, k=5`) geçirir; 4 katmanlı Pre-LN Transformer (`d_model=192, nhead=6`) ve **Kapılı Zamansal Dikkat Havuzlaması** ile kareler arası birleştirme yapar.
* **Yüz Mevcudiyet Kapılaması (`face_ok` Gating):** `FaceLandmarker` yüzü hiç tespit edemediğinde (`8..37` noktalarının tamamı sıfır olduğunda) `face_ok = 0` kapısı el-yüz mesafe ve mimik kanallarını sıfırlayarak sayısal bozulmayı önler; AUTSL test setinde tüm yüz sıfırlandığında Top-1 doğruluk yalnızca `0,80` puan düşüşle **`%90,57`** seviyesinde kalır (kısmi alt-yüz kapanma davranışı için [Tablo 3.3](#robustness-tr) ve [Sınırlamalar](#limitations-tr) bölümüne bakınız).
* **Yatay Yansıtma ve Solak İşaretçi Desteği (`_mirror_seq80`):** Eğitim sırasında `p_flip = 0,35` anatomik yatay aynalama uygulanmıştır; yatay yansıtılmış test setinde tek geçiş (`1x`) **`%90,91`** (`-0,45` puan), canlı boru hattındaki çift geçişli (`2x`, `mirror_tta=True`) mod ise düz ve aynalanmış girdilerde **`%100,0` tahmin uyumuyla `%91,29`** doğruluk üretir.
* **Topluluktan Öğrenciye Bilgi Damıtma (Knowledge Distillation):** 3 bağımsız öğretmen modelin (`Seeds: 42, 123, 2026`) yumuşak olasılık dağılımı ($\tau = 3,0$) tek bir `1,74M` parametreli öğrenci modele damıtılmıştır.

### Giriş Tensörü Şeması `(B, 32, 80, 3)`
| İndeks Aralığı | Bölge | Nokta Sayısı | Açıklama |
| :--- | :--- | :---: | :--- |
| `0 .. 7` | **Üst Gövde (`Pose`)** | `8` | Sol/Sağ Omuz (`11,12`), Dirsek (`13,14`), Bilek (`15,16`), Kalça (`23,24`) |
| `8 .. 37` | **Yüz ve Mimikler (`Face`)** | `30` | `10` orta hat noktası (alın, burun, dudak, çene) + `20` simetrik kaş/göz/ağız/yanak çifti |
| `38 .. 58` | **Sol El (`LH`)** | `21` | `Pose` sol bileğine Öklid yakınlığıyla eşlenmiş 21 MediaPipe el eklemi |
| `59 .. 79` | **Sağ El (`RH`)** | `21` | `Pose` sağ bileğine Öklid yakınlığıyla eşlenmiş 21 MediaPipe el eklemi |

---

<a id="benchmarks-tr"></a>

## 3. Deneysel Değerlendirme ve Ablasyon Çalışmaları

<p align="center">
  <img src="assets/robosignformer_robustness_figure.png" alt="RoboSignFormer v1.1.0 AUTSL Karşılaştırma, Pertürbasyon Ablasyonu ve Gecikme Grafiği" width="98%" />
</p>

### 3.1 Eğitim ve Model Seçim Hijyeni (Zero Test-Leakage Protocol)
Tüm model seçimi, hiperparametre kararları ve damıtma başlangıç ağırlıkları **test ayrımına (`3.742` video) hiçbir aşamada bakılmaksızın** yalnızca resmi **AUTSL doğrulama (`val`, `4.418` video)** ayrımı üzerinden yürütülmüştür (`notebooks/RoboSignFormer.ipynb` ve `benchmarks/autsl_perturbation_eval.json`):
1. **Öğretmen Tohumları (`Seeds = 42, 123, 2026`):** Her tohum 60 epoch boyunca `AdamW` (`lr = 6e-4`, `label_smoothing = 0.1`) ile bağımsız eğitilmiş ve yalnızca `val` Top-1 doğruluğunu maksimize eden checkpoint kaydedilmiştir (`Val Top-1`: Seed 42 = **`%92,82`**, Seed 123 = **`%92,55`**, Seed 2026 = **`%92,39`**).
2. **Öğrenci Başlatma ve Bilgi Damıtma (`Seed = 777`):** Tekil öğrenci modeli, **en yüksek `val` doğruluğuna sahip öğretmenin (`Seed 42`, `%92,82 Val`)** ağırlıklarından başlatılmış (`warm-start`), sabit $\tau = 3,0$ sıcaklığında $0,30\,\mathcal{L}_{\text{CE}} + 0,70\,\mathcal{L}_{\text{KL}}$ kaybıyla 35 epoch boyunca 3 öğretmenden damıtılmış ve yine **yalnızca `val` doğruluğuna göre (`%92,69 Val`, KD Epoch 23)** seçilmiştir.
3. **Tek Seferlik Test Değerlendirmesi:** Resmi `test` ayrımı (`3.742` görülmemiş işaretçi videosu) tüm eğitim ve damıtma tamamlandıktan sonra değerlendirilmiştir (`Seed 42: %91,42`, `Seed 123: %90,57`, `Seed 2026: %90,86` $\rightarrow$ Ortalama **`%90,95 ± 0,35`**; Damıtılmış Tekil Öğrenci **`%91,37`**).

### 3.2 AUTSL (226 Sınıf) Literatür Karşılaştırması

| Yöntem | Giriş / İskelet Çıkarıcı | Sınıf | Parametre | Değerlendirme Ayrımı | Top-1 (%) | Top-5 (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| AUTSL Baseline *(Sincan & Keleş, IEEE Access 2020)* | RGB CNN + FPM + BiLSTM + Attn | 226 | — | Resmi Test | %47,62 | — |
| AUTSL Baseline *(Sincan & Keleş, IEEE Access 2020)* | **RGB-D** (RGB + Derinlik) CNN + BiLSTM | 226 | — | Resmi Test | %62,02 | — |
| Önceki Baz Modelimiz *(SL.ipynb, 16 kare)* | MediaPipe 48-Nokta (Yüzsüz, Ham) | 226 | ~1,7M | Resmi Test | %67,42 | %90,89 |
| ST-GCN + Holistic *(Marais vd., 2025)* | MediaPipe Holistic İskelet | 226 | — | Resmi Test | %88,95 | — |
| Skeletal GAT + GRU *(Mederos vd., 2025)* | PoseNet İskelet Grafı | 226 | — | Doğrulama / Test | %90,04 | — |
| *SAM-SLR 4-Akış SL-GCN (Jiang vd., CVPRW 2021)*\* | *Çevrimdışı Ağır HRNet-133 (GPU Üst Sınırı)* | *226* | *Çoklu-Ağ* | *Doğrulama (`Val`)* | *%95,45* | — |
| **RoboSignFormer (3-Tohum Öğretmen Ort. ± Std)** | **MediaPipe 80-Nokta (`VIDEO` Modu)** | **226** | **1,74M** | **Resmi Test (`Val` seçili)** | **%90,95 ± 0,35** | **%98,01 ± 0,12** |
| **RoboSignFormer (Damıtılmış Tekil Öğrenci, `1x`)** | **MediaPipe 80-Nokta (`VIDEO` Modu)** | **226** | **1,74M** | **Resmi Test (`Val: %92,69`)** | **%91,37** `[90,51, 92,25]` | **%98,00** |
| **RoboSignFormer (3-Tohum Öğretmen Topluluğu)** | **MediaPipe 80-Nokta (`VIDEO` Modu)** | **226** | 3 × 1,74M | **Resmi Test (Üst Sınır)** | **%92,04** `[91,18, 92,84]` | **%98,56** |

> \* **Üst Sınır ve Kapsam Notu:** *Jiang vd. (CVPRW 2021)* çalışmasının çevrimdışı yüksek çözünürlüklü `HRNet-WholeBody (133 nokta)` kullanan 4-akışlı SL-GCN modeli (`%95,45` Val; RGB+İskelet çoklu-modalite topluluğu `%97,51` Test) literatürdeki **çevrimdışı GPU üst sınırı** olarak referans verilmiştir. Farklı işaret dili veri setlerinde raporlanan 60 sınıflı çalışmalar (*ör. Wanchi vd., 2026 — TransSLR, `CASL-W60` üzerinde `%80,39`*) elma-elma karşılaştırmayı bozmamak adına 226 sınıflı AUTSL tablosuna dahil edilmemiştir.

<a id="robustness-tr"></a>

### 3.3 Pertürbasyon, Solak Yansıtma ve Kapanma Ablasyonu (`N = 3.742` Test Videosu)

İddia edilen her mimari özelliğin gerçek etkisini ölçmek amacıyla damıtılmış `robosignformer_jetson.onnx` modeli resmi AUTSL test seti üzerinde sistematik pertürbasyonlara tabi tutulmuştur (`benchmarks/eval_autsl_perturbations.py`, 1.000 örneklemeli `%95` bootstrap güven aralığı):

| Test Koşulu / Pertürbasyon Senaryosu | Çıkarım Modu | Test Top-1 (%) | `%95` Bootstrap GA | Test Top-5 (%) | Makro-F1 (%) | Temiz `1x`'e Göre Fark |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standart Temiz Test Girdisi** | `1x` Tek Geçiş | **%91,37** | `[90,51, 92,25]` | **%98,00** | **%91,20** | — *(Referans)* |
| **Standart Temiz Test Girdisi (`predict_sequence`)** | `2x` Ayna TTA | **%91,29** | `[90,38, 92,22]` | **%97,76** | **%91,14** | `-0,08` puan |
| **Yatay Aynalanmış Test Seti (Solak Simülasyonu)** | `1x` Tek Geçiş | **%90,91** | `[90,00, 91,80]` | **%97,70** | **%90,75** | `-0,45` puan *(Uyum: `%97,14`)* |
| **Yatay Aynalanmış Test Seti (Solak Simülasyonu)** | `2x` Ayna TTA | **%91,29** | `[90,38, 92,22]` | **%97,76** | **%91,14** | **`0,00` puan *(Uyum: `%100,0`)*\*** |
| **Tam Yüz Sıfırlama (`8..37 = 0` $\rightarrow$ `face_ok = 0`)** | `1x` Tek Geçiş | **%90,57** | `[89,58, 91,48]` | **%97,57** | **%90,37** | `-0,80` puan (`0` NaN/Inf) |
| **Alt-Yüz / Cerrahi Maske Sıfırlama (Burun/Ağız/Çene = `0`, `face_ok = 1`)** | `1x` Tek Geçiş | **%89,60** | `[88,62, 90,54]` | **%97,49** | **%89,33** | `-1,76` puan *(Bkz. analiz)* |
| **`%10` Rastgele El Karesi Düşürme — İnterpolasyonsuz** | `1x` Tek Geçiş | **%89,68** | `[88,64, 90,59]` | **%97,65** | **%89,50** | `-1,69` puan |
| **`%10` Rastgele El Karesi Düşürme — `1–5` Kare İnterpolasyonlu** | `1x` Tek Geçiş | **%91,18** | `[90,25, 92,09]` | **%97,94** | **%91,00** | **`+1,50` puan geri kazanım** |

> **Bulguların Teknik Analizi:**
> * **Yüz Kapanması İki Farklı Rejim Gösterir:** MediaPipe yüzü tamamen kaçırdığında (`8..37 = 0`), `face_ok = 0` kapısı devreye girerek tüm mimik ve el-yüz mesafelerini temiz biçimde kapatır (`%90,57`, yalnızca `-0,80` puan kayıp; doğal olarak yüz bulunamayan `1.051` AUTSL test videosunda da `%89,91` doğruluk). Buna karşın kaş/göz noktaları görünür kalıp yalnızca alt-yüz noktaları sıfırlandığında `face_ok = 1` açık kaldığı için ağız/çene odaklı 20 işarette (`261` video) doğruluk `%90,04`'ten **`%83,14`**'e (`-6,90` puan) düşerken, el-baskın 206 sınıfta (`3.481` video) **`%90,09`** (`-1,38` puan) korunur.
> * **Tek Komutla Yeniden Üretim:**
>   ```bash
>   python benchmarks/eval_autsl_perturbations.py --landmarks path/to/test_landmarks_32x80x3.npy --labels path/to/test_labels.npy
>   ```

<a id="latency-tr"></a>

### 3.4 Donanım Karmaşıklığı ve Aşama Bazlı Gecikme Profili (`batch_size = 1`)

Canlı boru hattında darboğaz `1,74M` parametreli `RoboSignFormer` ağı değil, her karede çalışan **3 görevli MediaPipe (`Pose + Face + Hand`)** iskelet çıkarıcısıdır (**toplam CPU süresinin `%87–91`'i**):

| Metrik / Çalışma Aşaması | Masaüstü CPU (`Ryzen 5 5600X`) | Bulut CPU (`2-vCPU Xeon`) / CUDA GPU | Açıklama |
| :--- | :---: | :---: | :--- |
| **Eğitilebilir Parametre ve FLOPs** | `1.737.763` (`1,74M`) | `108,20 MFLOPs` (`~54,10 MMACs`) | `6,79 MB` ONNX FP32 • `~3,39 MB` TRT FP16 |
| **MediaPipe `VIDEO` 3-Görev Toplamı (`640×480`)** | **`22,56 ms`** (`P95: 24,33 ms`) | `34,27 ms` (`P95: 35,41 ms`, Xeon CPU) | `Pose: 10,62 ms` + `Hand: 10,14 ms` + `Face: 1,80 ms` |
| **`RoboSignFormer` ONNX Tek Geçiş (`1x`, FP32)** | **`2,15 ± 0,08 ms`** (`P95: 2,22 ms`) | `5,16 ms` (Xeon CPU) • `7,89 ms` (PyTorch GPU) | Yalnızca işaret sonunda veya `10` karede bir çalışır |
| **`RoboSignFormer` ONNX Çift Geçiş (`2x` Ayna TTA)** | **`4,48 ± 0,16 ms`** (`P95: 4,61 ms`) | — | Canlı boru hattı varsayılanı (`mirror_tta=True`) |
| **Uçtan Uca Canlı Akış (`stride=10`, `2x` TTA)** | **`23,01 ms` / kare (`~43,5 FPS`)** | `39,43 ms` / kare (`~25,4 FPS`, her kare `1x`) | Harici GPU olmadan masaüstü/dizüstü CPU ölçümü |
| **Hedef Gömülü Kartlar (`Jetson Orin Nano / NX 8GB`)** | *Kart Üstü Ölçüm Bekleniyor* | Tepe GPU VRAM: `91,46 MB` | TensorRT FP16 model geçişi `< 2 ms` beklense de ARM CPU'da 3'lü MediaPipe ana darboğazdır |

### 🎯 Kapılı Zamansal Dikkat Havuzlaması (Gated Temporal Attention Pooling)

Standart tekdüze ortalama alma (`1/32`, kesikli kırmızı çizgi), işaret temsilini başlangıç/bitiş bekleme kareleriyle seyreltir. **Kapılı Zamansal Dikkat Havuzlaması**, boş kenar karelerini (`0..6` ve `25..31`) **`0,00`** seviyesine bastırırken ağırlığı etkin işaret çekirdeğine odaklar:

<p align="center">
  <img src="assets/gated_temporal_attention.png" alt="RoboSignFormer Kapılı Zamansal Dikkat Havuzlaması Ağırlıkları" width="94%" />
</p>

<a id="limitations-tr"></a>

### 3.5 Bilinen Sınırlamalar ve Saha Alan Farkı (Limitations & Domain Gap)
1. **Stüdyo vs. Robot Kamerası Alan Farkı (Domain Gap):** `%91,37` test başarımı AUTSL'nin karşıdan çekilmiş stüdyo/iç mekan kadrajında elde edilmiştir. Fiziksel robot kamerasının görüş açısı (ör. aşağıdan yukarıya bakış), geniş açı lens distorsiyonu ve değişken mesafe MediaPipe eklem doğruluğunu etkileyebilir. Kendi kaydettiğiniz robot/webcam kliplerinde uçtan uca doğruluğu ölçmek için `benchmarks/eval_video_clips.py` betiği sunulmuştur.
2. **Gömülü ARM CPU'da MediaPipe Darboğazı:** Masaüstü x86 işlemcide `43,5 FPS` elde edilse de **Jetson Orin Nano 8GB / Orin NX 8GB** üzerinde MediaPipe Python `Tasks` paketleri varsayılan olarak ARM CPU üzerinde çalışır; fiziksel kart üstü ölçümler tamamlanana kadar gömülü kare hızı iddiasında bulunulmamaktadır.
3. **Kısmi Alt-Yüz Kapanması:** Eğitimde yüz düşürme (`face dropout`) augmentasyonu kullanılmamıştır. Tam yüz kaybında `face_ok = 0` kapısı `%90,57` doğruluk sağlasa da, göz/kaş açıkken yalnızca ağız/çene kapandığında ağız-temaslı işaretlerde `-6,90` puanlık düşüş gözlenir.
4. **Yönlü Kelimeler ve `mirror_tta`:** Mevcut 226 sınıflı AUTSL sözlüğünde *sağ / sol* gibi saf yön çiftleri yer almamaktadır (`NON_FLIPPABLE_IDS = []`). Sözlük ileride yönlü işaretlerle genişletilirse `mirror_tta=False` (`--no-mirror-tta`) kullanılmalıdır.
5. **İzole İşaret Bölütleme:** Sistem sürekli cümle çevirisi (CSLR) değil, elin bel hizası üstüne kalkıp inmesine dayalı izole işaret tanıma (`IDLE → SIGNING → IDLE`) yapar.

---

## 4. Depo Yapısı ve Ağırlık Yönetimi

```text
RoboSignFormer/
├── assets/
│   ├── robosignformer_live_demo.gif          # Canlı durum makinesi ve ONNX Top-3 telemetri demosu
│   ├── robosignformer_robustness_figure.png  # AUTSL literatür, pertürbasyon GA ve gecikme grafiği (300 DPI)
│   └── gated_temporal_attention.png          # Kapılı Zamansal Dikkat Havuzlaması ağırlık dağılımı
├── benchmarks/
│   ├── eval_autsl_perturbations.py           # Tekrarlanabilir AUTSL pertürbasyon, ayna/maske ve gecikme paketi
│   ├── autsl_perturbation_eval.json          # 3.742 test videosu için tam sayısal çıktılar ve %95 bootstrap GA
│   ├── eval_video_clips.py                   # Gerçek robot/webcam video klipleri için alan-farkı değerlendirici
│   └── plot_robustness_figure.py             # Makale kalitesinde 300 DPI grafik üretim betiği
├── models/
│   ├── robosignformer_jetson.onnx            # Bağımsız ONNX FP32 model (6,8 MB, grafik-içi özellikler)
│   ├── best_robosignformer_jetson.pt         # Damıtılmış PyTorch ağırlık dosyası (6,8 MB)
│   ├── robosignformer_config.json            # 226 sınıf sözlüğü, eklem indeksleri ve 52 kemik çifti
│   └── {pose,face,hand}_landmarker.task      # MediaPipe VIDEO görev paketleri (Apache-2.0)
├── robosignformer/
│   ├── __init__.py
│   ├── pipeline.py                           # ONNXRuntime / TensorRT .engine durum makinesi boru hattı
│   └── sign_node.py                          # ROS2 Humble / Jazzy kamera ve TTS yayın düğümü
├── tests/
│   └── test_robosignformer.py                # Ayna involüsyonu, interpolasyon, maske kararlılığı ve CLI testleri
├── notebooks/
│   └── RoboSignFormer.ipynb                  # Tekrarlanabilir eğitim, damıtma ve ONNX dışa aktarım defteri
├── pc_webcam_demo.py                         # Bağımsız PC canlı kamera / video klip uygulaması
├── package.xml & setup.py                    # ROS2 ament_python derleme yapılandırması
├── requirements.txt                          # Minimal çalışma zamanı bağımlılıkları
└── LICENSE, MODEL_LICENSE.md, NOTICE, CITATION.cff
```

---

<a id="quickstart-tr"></a>

## 5. Hızlı Kurulum, Test ve Dağıtım

### A) Bağımsız PC / Dizüstü Kamera ve Video Klip Çalıştırma (ROS2 Gerektirmez)
```bash
git clone https://github.com/feyyazekici/RoboSignFormer.git
cd RoboSignFormer
pip install -r requirements.txt

# 1) Birim testlerini doğrula:
python -m unittest discover -s tests -v

# 2) Varsayılan USB/Laptop kamerası ile canlı çalıştır (conf_threshold=0.55):
python pc_webcam_demo.py

# 3) Kayıtlı bir video dosyası üzerinde test et (dosya yoksa açıkça FileNotFoundError verir):
python pc_webcam_demo.py ornek_isaret.mp4

# 4) Gerçek robot kamerasıyla kaydedilmiş etiketli klip klasörünü değerlendir:
python benchmarks/eval_video_clips.py --clips-dir kayitli_klipler/ --output real_cam_eval.json
```

### B) Python SDK Kullanımı
```python
import cv2
from robosignformer.pipeline import RoboSignFormerPipeline

pipe = RoboSignFormerPipeline(conf_threshold=0.55, mirror_camera=False, mirror_tta=True)
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break
    word, score_pct, vis = pipe.process_frame(frame, draw_hud=True)
    if word:
        print(f"Onaylanan TİD İşareti: {word} (%{score_pct})")
    cv2.imshow("RoboSignFormer", vis)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
pipe.close()
```

<a id="ros2-tr"></a>

### C) ROS2 Humble / Jazzy ve NVIDIA Jetson Orin Nano / NX (8GB) TensorRT Dağıtımı
```bash
cd ~/ros2_ws/src
git clone https://github.com/feyyazekici/RoboSignFormer.git
cd ~/ros2_ws
colcon build --packages-select robosignformer
source install/setup.bash

# Seçenek 1 — Otomatik ONNXRuntime-TensorRT FP16 Motor Önbellekleme:
ros2 run robosignformer sign_node --ros-args -p trt_fp16:=true -p conf_threshold:=0.55

# Seçenek 2 — trtexec ile Önceden Derlenmiş Bağımsız TensorRT FP16 (.engine):
/usr/src/tensorrt/bin/trtexec \
  --onnx=src/RoboSignFormer/models/robosignformer_jetson.onnx \
  --saveEngine=src/RoboSignFormer/models/robosignformer_fp16.engine \
  --fp16

ros2 run robosignformer sign_node --ros-args \
  -p engine_path:=src/RoboSignFormer/models/robosignformer_fp16.engine \
  -p conf_threshold:=0.55 \
  -p mirror_tta:=true
```

#### ROS2 Topic ve Parametre Arayüzü
| Topic / Parametre | Tür | Yön | Açıklama |
| :--- | :--- | :---: | :--- |
| `/camera/image_raw` | `sensor_msgs/Image` | Giriş | Ham BGR/RGB kamera akışı (`camera_topic` parametresi) |
| **`/robodost/tts_speak`** | **`std_msgs/String`** | **Çıkış** | Alt akış TTS düğümleri (ör. Piper) için tanınan Türkçe kelime |
| `/robodost/sign_update` | `VisionUpdate` / `String` | Çıkış | Yapılandırılmış JSON (`kelime`, `guven_skoru`, `nesne_bulundu`) |
| `/robodost/sign_debug_image` | `sensor_msgs/Image` | Çıkış | İskelet HUD akışı (yalnızca abone varken tembel işlenir) |
| `conf_threshold` / `mirror_tta` | `double` / `bool` | Param | Onay güven eşiği (`0.55`) ve çift geçişli solak/sağlak ayna TTA (`true`) |
| `engine_path` / `trt_fp16` | `string` / `bool` | Param | Derlenmiş `.engine` yolu veya ONNXRuntime-TRT önbellekleme için `trt_fp16:=true` |

---
---

<a id="en-docs"></a>

# 🇬🇧 English Documentation

## 1. Overview & Motivation

Deploying isolated Sign Language Recognition (SLR) on low-power assistive service robots (targeting **NVIDIA Jetson Orin Nano 8GB / Orin NX 8GB** or CPU-only workstations) requires avoiding the heavy memory and compute footprint of 3D-CNN and Video-Transformer backbones while addressing practical operating conditions:
1. **Unseen Signers (Signer-Independent Generalization):** Generalizing to users who do not appear in the training split.
2. **Handedness Variation:** Supporting signs executed with either the right or left dominant hand.
3. **Facial Tracking Loss & Partial Framing:** Handling seated users whose lower body is out of frame or whose facial landmarks drop out.
4. **Background & Illumination Shifts:** Reducing appearance sensitivity via normalized 3D skeletal representations.

**RoboSignFormer** is a **1.74M-parameter (`1,737,763` trainable parameters, `108.20 MFLOPs`, `6.79 MB` ONNX FP32 / `~3.39 MB` TensorRT FP16)** 4-stream skeletal Conv-Transformer. Shoulder-span normalization and 52-bone orientation computations are embedded directly inside the `nn.Module` / ONNX computation graph (`PyTorch vs. ONNX max absolute diff = 1.79e-06`). On the official **226-class AUTSL unseen-signer test split (`3,742` videos)**, the single distilled student model achieves **`91.37%` Top-1 (`95% CI: [90.51, 92.25]`, `98.00%` Top-5, `91.20%` Macro-F1)** in single-pass (`1x`) mode, while the 3-seed teacher ensemble reaches **`92.04%` Top-1 (`98.56%` Top-5)**.

---

## 2. Architecture & Engineering Design

```mermaid
flowchart LR
    A["Camera Stream\n(MediaPipe VIDEO Mode)"] --> B["32 Frames x 80 Landmarks\n(8 Pose + 30 Face + 42 Hand)\n+ Pose-Wrist Hand Matching\n+ 1-5 Frame Gap Interpolation"]
    B --> C["In-Graph RoboSignFeatureEngineer\n(1111-D / Frame)"]
    C --> S1["Stream 1: Shoulder-Normalized Pose\n+ Face & 6 Expression Ratios"]
    C --> S2["Stream 2: Wrist-Local Hands\n+ 24 Hand-to-Face Distances"]
    C --> S3["Stream 3: 52 Anatomical Bone\nVectors & Unit Directions"]
    C --> S4["Stream 4: First-Order Temporal\nJoint & Bone Velocities"]
    S1 & S2 & S3 & S4 --> D["Multi-Scale Grouped Conv1D\n(k=3, k=5)"]
    D --> E["4-Layer Pre-LN Transformer\n(d_model=192, nhead=6)"]
    E --> F["Gated Temporal Attention Pooling\n(Idle Boundary Suppression)"]
    F --> G["226 TİD Sign Classes\n(Optional 2x Mirror TTA)"]
```

### Core Architectural Components
* **In-Graph `1111-D` Biomechanical Feature Layer (`RoboSignFeatureEngineer`):** Consumes raw `(B, 32, 80, 3)` MediaPipe VIDEO coordinates and computes shoulder-centered scale normalization, 6 facial aperture ratios, wrist-local finger geometry, **24 hand-to-face proximity distances**, **52 unit bone direction vectors**, and first-order joint/bone velocities inside the ONNX/TensorRT graph (with `1e-4` epsilon guards against IEEE-754 FP16 underflow).
* **4-Stream Multi-Scale Conv1D + 4-Layer Pre-LN Transformer:** Applies stream-specific projections followed by grouped multi-scale temporal convolutions (`k=3, k=5`), a 4-layer Pre-LN Transformer (`d_model=192, nhead=6`), and **Gated Temporal Attention Pooling**.
* **Facial Presence Gating (`face_ok` Gating):** When `FaceLandmarker` fails to detect a face (`8..37` all zero), `face_ok = 0` zeroes out hand-to-face proximity and expression channels without numerical instability; zeroing all facial landmarks across the entire AUTSL test split reduces Top-1 accuracy by only `0.80` percentage points to **`90.57%`** (see [Section 3.3](#robustness-en) and [Limitations](#limitations-en) for partial lower-face mask behavior).
* **Horizontal Reflection & Left-Handed Signing Support (`_mirror_seq80`):** Trained with `p_flip = 0.35` anatomical reflection; horizontally mirrored test sequences achieve **`90.91%`** (`-0.45` pts) in `1x` single-pass mode and **`91.29%` with `100.0%` original-vs-mirrored prediction agreement** in the live `2x` dual-pass mode (`mirror_tta=True`).
* **Ensemble-to-Student Knowledge Distillation:** Soft probability distributions ($\tau = 3.0$) from 3 independent teacher seeds (`Seeds: 42, 123, 2026`) are distilled into a single `1.74M`-parameter student.

### Input Tensor Specification `(B, 32, 80, 3)`
| Index Slice | Region | Landmarks | Description |
| :--- | :--- | :---: | :--- |
| `0 .. 7` | **Upper Body (`Pose`)** | `8` | Left/Right Shoulder (`11,12`), Elbow (`13,14`), Wrist (`15,16`), Hip (`23,24`) |
| `8 .. 37` | **Face & Expressions (`Face`)** | `30` | `10` midline landmarks (forehead, nose, lips, chin) + `20` symmetric brow/eye/mouth/cheek pairs |
| `38 .. 58` | **Left Hand (`LH`)** | `21` | 21 MediaPipe hand joints matched by Euclidean proximity to `Pose` left wrist |
| `59 .. 79` | **Right Hand (`RH`)** | `21` | 21 MediaPipe hand joints matched by Euclidean proximity to `Pose` right wrist |

---

<a id="benchmarks-en"></a>

## 3. Experimental Evaluation & Ablation Studies

### 3.1 Training & Model Selection Hygiene (Zero Test-Leakage Protocol)
All checkpoint selection, warm-start initialization, and distillation hyperparameters were determined **strictly on the official AUTSL validation split (`4,418` videos)** without inspecting the unseen-signer test split (`3,742` videos) (`notebooks/RoboSignFormer.ipynb`, `benchmarks/autsl_perturbation_eval.json`):
1. **Teacher Seeds (`Seeds = 42, 123, 2026`):** Each seed was trained independently for 60 epochs (`AdamW`, `lr = 6e-4`, `label_smoothing = 0.1`), saving only the checkpoint that maximized validation Top-1 accuracy (`Val Top-1`: Seed 42 = **`92.82%`**, Seed 123 = **`92.55%`**, Seed 2026 = **`92.39%`**).
2. **Student Warm-Start & Distillation (`Seed = 777`):** The student was initialized from the **highest-validation teacher (`Seed 42`, `92.82% Val`)**, refined for 35 epochs via $0.30\,\mathcal{L}_{\text{CE}} + 0.70\,\mathcal{L}_{\text{KL}}$ at fixed $\tau = 3.0$, and saved strictly by maximum validation accuracy (**`92.69% Val`** at KD Epoch 23).
3. **Single-Shot Test Evaluation:** The official unseen-signer `test` split (`3,742` videos) was evaluated after training and distillation (`Seed 42: 91.42%`, `Seed 123: 90.57%`, `Seed 2026: 90.86%` $\rightarrow$ Mean **`90.95% ± 0.35`**; Distilled Student **`91.37%`**).

### 3.2 AUTSL (226-Class) Literature Comparison

| Method | Input / Pose Extractor | Classes | Params | Evaluation Split | Top-1 (%) | Top-5 (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| AUTSL Baseline *(Sincan & Keleş, IEEE Access 2020)* | RGB CNN + FPM + BiLSTM + Attn | 226 | — | Official Test | 47.62% | — |
| AUTSL Baseline *(Sincan & Keleş, IEEE Access 2020)* | **RGB-D** (RGB + Depth) CNN + BiLSTM | 226 | — | Official Test | 62.02% | — |
| Legacy Baseline *(SL.ipynb, 16 frames)* | MediaPipe 48-Landmark (No Face, Raw) | 226 | ~1.7M | Official Test | 67.42% | 90.89% |
| ST-GCN + Holistic *(Marais et al., 2025)* | MediaPipe Holistic Skeleton | 226 | — | Official Test | 88.95% | — |
| Skeletal GAT + GRU *(Mederos et al., 2025)* | PoseNet Skeletal Graph | 226 | — | Val / Test | 90.04% | — |
| *SAM-SLR 4-Stream SL-GCN (Jiang et al., CVPRW 2021)*\* | *Offline Heavy HRNet-133 (GPU Upper Bound)* | *226* | *Multi-Net* | *Official Val* | *95.45%* | — |
| **RoboSignFormer (3-Seed Teacher Mean ± Std)** | **MediaPipe 80-Landmark (`VIDEO` Mode)** | **226** | **1.74M** | **Official Test (`Val`-selected)** | **90.95% ± 0.35** | **98.01% ± 0.12** |
| **RoboSignFormer (Distilled Single Student, `1x`)** | **MediaPipe 80-Landmark (`VIDEO` Mode)** | **226** | **1.74M** | **Official Test (`Val: 92.69%`)** | **91.37%** `[90.51, 92.25]` | **98.00%** |
| **RoboSignFormer (3-Seed Teacher Ensemble)** | **MediaPipe 80-Landmark (`VIDEO` Mode)** | **226** | 3 × 1.74M | **Official Test (Upper Bound)** | **92.04%** `[91.18, 92.84]` | **98.56%** |

> \* **Upper-Bound & Scope Note:** The 4-stream SL-GCN from *Jiang et al. (CVPRW 2021)* using offline high-resolution `HRNet-WholeBody (133 keypoints)` (`95.45%` Val; multi-modal RGB+Skeleton ensemble `97.51%` Test) is included as the **offline heavy-extractor GPU upper bound**. Studies evaluated on different 60-class sign datasets (*e.g., Wanchi et al., 2026 — TransSLR, `80.39%` on `CASL-W60`*) are excluded to maintain strict dataset parity.

<a id="robustness-en"></a>

### 3.3 Perturbation, Handedness & Occlusion Ablations (`N = 3,742` Test Videos)

To empirically test handedness invariance, facial occlusion behavior, and temporal gap interpolation, `robosignformer_jetson.onnx` was evaluated across systematic perturbations on the full unseen-signer test set (`benchmarks/eval_autsl_perturbations.py`, 1,000-resample `95%` bootstrap CIs):

| Perturbation / Evaluation Scenario | Inference Mode | Test Top-1 (%) | `95%` Bootstrap CI | Test Top-5 (%) | Macro-F1 (%) | $\Delta$ vs. Clean `1x` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standard Clean Test Input** | `1x` Single-Pass | **91.37%** | `[90.51, 92.25]` | **98.00%** | **91.20%** | — *(Reference)* |
| **Standard Clean Test Input (`predict_sequence`)** | `2x` Mirror TTA | **91.29%** | `[90.38, 92.22]` | **97.76%** | **91.14%** | `-0.08` pts |
| **Horizontally Mirrored Test Set (Left-Handed Sim.)** | `1x` Single-Pass | **90.91%** | `[90.00, 91.80]` | **97.70%** | **90.75%** | `-0.45` pts *(Agree: `97.14%`)* |
| **Horizontally Mirrored Test Set (Left-Handed Sim.)** | `2x` Mirror TTA | **91.29%** | `[90.38, 92.22]` | **97.76%** | **91.14%** | **`0.00` pts *(Agree: `100.0%`)*\*** |
| **Full Face Zeroed (`8..37 = 0` $\rightarrow$ `face_ok = 0`)** | `1x` Single-Pass | **90.57%** | `[89.58, 91.48]` | **97.57%** | **90.37%** | `-0.80` pts (`0` NaN/Inf) |
| **Lower-Face / Mask Zeroed (Nose/Mouth/Chin = `0`, `face_ok = 1`)** | `1x` Single-Pass | **89.60%** | `[88.62, 90.54]` | **97.49%** | **89.33%** | `-1.76` pts *(See note)* |
| **`10%` Random Hand-Frame Dropout — Without Interp.** | `1x` Single-Pass | **89.68%** | `[88.64, 90.59]` | **97.65%** | **89.50%** | `-1.69` pts |
| **`10%` Random Hand-Frame Dropout — With `1–5f` Interp.** | `1x` Single-Pass | **91.18%** | `[90.25, 92.09]` | **97.94%** | **91.00%** | **`+1.50` pts recovered** |

> **Diagnostic Interpretation:**
> * **Two Distinct Facial Occlusion Regimes:** When `FaceLandmarker` drops the entire face (`8..37 = 0`), the group-level `face_ok = 0` gate cleanly suppresses all facial proximity and expression features (`90.57%`, `-0.80` pts; `89.91%` on the `1,051` AUTSL test clips with natural MediaPipe face misses). When upper-face landmarks (brows/eyes) remain visible while lower-face landmarks are zeroed, `face_ok = 1` stays active; accuracy holds at **`90.09%`** (`-1.38` pts) across the 206 manual-dominant signs (`3,481` clips) but drops from `90.04%` to **`83.14%`** (`-6.90` pts) on the 20 face/mouth-anchored signs (`261` clips).
> * **Single-Command Reproduction:**
>   ```bash
>   python benchmarks/eval_autsl_perturbations.py --landmarks path/to/test_landmarks_32x80x3.npy --labels path/to/test_labels.npy
>   ```

<a id="latency-en"></a>

### 3.4 Hardware Complexity & Stage-Wise Latency Profile (`batch_size = 1`)

In live execution, the primary CPU bottleneck is **3-task MediaPipe landmark extraction (`87–91%` of frame time)** rather than the `1.74M`-parameter `RoboSignFormer` classifier:

| Metric / Pipeline Stage | Desktop CPU (`Ryzen 5 5600X`) | Cloud CPU (`2-vCPU Xeon`) / CUDA GPU | Notes |
| :--- | :---: | :---: | :--- |
| **Trainable Parameters & FLOPs** | `1,737,763` (`1.74M`) | `108.20 MFLOPs` (`~54.10 MMACs`) | `6.79 MB` ONNX FP32 • `~3.39 MB` TRT FP16 |
| **MediaPipe `VIDEO` 3-Task Total (`640×480`)** | **`22.56 ms`** (`P95: 24.33 ms`) | `34.27 ms` (`P95: 35.41 ms`, Xeon CPU) | `Pose: 10.62 ms` + `Hand: 10.14 ms` + `Face: 1.80 ms` |
| **`RoboSignFormer` ONNX Single-Pass (`1x`, FP32)** | **`2.15 ± 0.08 ms`** (`P95: 2.22 ms`) | `5.16 ms` (Xeon CPU) • `7.89 ms` (PyTorch GPU) | Runs only on sign completion or every `10` frames |
| **`RoboSignFormer` ONNX Dual-Pass (`2x` Mirror TTA)** | **`4.48 ± 0.16 ms`** (`P95: 4.61 ms`) | — | Live pipeline default (`mirror_tta=True`) |
| **End-to-End Streaming (`stride=10`, `2x` TTA)** | **`23.01 ms` / frame (`~43.5 FPS`)** | `39.43 ms` / frame (`~25.4 FPS`, per-frame `1x`) | Measured on x86 CPU without discrete GPU |
| **Target Edge Boards (`Jetson Orin Nano / NX 8GB`)** | *On-Board Profiling Pending* | Peak GPU VRAM: `91.46 MB` | While TensorRT FP16 model latency is small, 3-task MediaPipe on ARM CPU is the expected bottleneck |

<a id="limitations-en"></a>

### 3.5 Known Limitations & Domain Gap
1. **Studio vs. Robot-Camera Domain Gap:** The `91.37%` benchmark is measured on AUTSL's front-facing indoor recordings. Physical robot camera elevation/tilt, wide-angle lens distortion, and variable standoff distance introduce domain shift; `benchmarks/eval_video_clips.py` is provided to quantify accuracy on custom robot-camera recordings.
2. **MediaPipe Bottleneck on Embedded ARM CPUs:** Although desktop x86 CPU execution reaches `43.5 FPS`, MediaPipe Python `Tasks` run on the ARM CPU by default on **Jetson Orin Nano 8GB / Orin NX 8GB**; no embedded real-time FPS claim is made prior to on-board profiling.
3. **Partial Lower-Face Occlusion:** Face-dropout augmentation was not applied during training. Full face loss triggers `face_ok = 0` cleanly (`90.57%`), whereas partial lower-face occlusion with visible eyes/brows reduces accuracy by `-6.90` pts on mouth/chin-contact signs.
4. **Directional Signs & `mirror_tta`:** AUTSL's 226 classes contain no pure left/right directional pairs (`NON_FLIPPABLE_IDS = []`). Extending the vocabulary with directional glosses requires setting `mirror_tta=False` (`--no-mirror-tta`).
5. **Isolated Sign Segmentation:** The `IDLE → SIGNING → IDLE` state machine recognizes isolated signs delimited by hand-rest transitions rather than continuous sign language translation (CSLR).

---

## 4. Repository Structure

```text
RoboSignFormer/
├── assets/
│   ├── robosignformer_live_demo.gif          # Live state-machine & ONNX Top-3 telemetry demo
│   ├── robosignformer_robustness_figure.png  # AUTSL literature, perturbation CI & latency figure (300 DPI)
│   └── gated_temporal_attention.png          # Gated Temporal Attention Pooling weight distribution
├── benchmarks/
│   ├── eval_autsl_perturbations.py           # Reproducible AUTSL perturbation, mirror/mask & latency suite
│   ├── autsl_perturbation_eval.json          # Full metrics & 95% bootstrap CIs across 3,742 test videos
│   ├── eval_video_clips.py                   # End-to-end evaluator for recorded robot/webcam video clips
│   └── plot_robustness_figure.py             # Publication-grade 300-DPI figure generator
├── models/
│   ├── robosignformer_jetson.onnx            # Self-contained ONNX FP32 model (6.8 MB, in-graph features)
│   ├── best_robosignformer_jetson.pt         # Distilled PyTorch checkpoint (6.8 MB)
│   ├── robosignformer_config.json            # 226-class vocabulary, landmark indices & 52 bone pairs
│   └── {pose,face,hand}_landmarker.task      # MediaPipe VIDEO task bundles (Apache-2.0)
├── robosignformer/
│   ├── __init__.py
│   ├── pipeline.py                           # ONNXRuntime / TensorRT .engine state-machine pipeline
│   └── sign_node.py                          # ROS2 Humble / Jazzy camera & TTS publisher node
├── tests/
│   └── test_robosignformer.py                # Unit tests for mirror involution, interpolation, mask & CLI
├── notebooks/
│   └── RoboSignFormer.ipynb                  # Reproducible training, distillation & ONNX export notebook
├── pc_webcam_demo.py                         # Standalone PC webcam / video clip runner
├── package.xml & setup.py                    # ROS2 ament_python build configuration
├── requirements.txt                          # Minimal runtime dependencies
└── LICENSE, MODEL_LICENSE.md, NOTICE, CITATION.cff
```

---

<a id="quickstart-en"></a>

## 5. Quick Start, Testing & Deployment

### A) Standalone PC / Laptop Webcam & Video Clip Runner (No ROS2 Required)
```bash
git clone https://github.com/feyyazekici/RoboSignFormer.git
cd RoboSignFormer
pip install -r requirements.txt

# 1) Run unit tests:
python -m unittest discover -s tests -v

# 2) Run live USB/Laptop webcam demo (conf_threshold=0.55):
python pc_webcam_demo.py

# 3) Test on a recorded video file (raises explicit FileNotFoundError if path is invalid):
python pc_webcam_demo.py sample_sign.mp4

# 4) Evaluate a folder of labeled real-camera clips:
python benchmarks/eval_video_clips.py --clips-dir recorded_clips/ --output real_cam_eval.json
```

### B) Python SDK Usage
```python
import cv2
from robosignformer.pipeline import RoboSignFormerPipeline

pipe = RoboSignFormerPipeline(conf_threshold=0.55, mirror_camera=False, mirror_tta=True)
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break
    word, score_pct, vis = pipe.process_frame(frame, draw_hud=True)
    if word:
        print(f"Confirmed TİD Sign: {word} ({score_pct}%)")
    cv2.imshow("RoboSignFormer", vis)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
pipe.close()
```

<a id="ros2-en"></a>

### C) ROS2 Humble / Jazzy & NVIDIA Jetson Orin Nano / NX (8GB) TensorRT Deployment
```bash
cd ~/ros2_ws/src
git clone https://github.com/feyyazekici/RoboSignFormer.git
cd ~/ros2_ws
colcon build --packages-select robosignformer
source install/setup.bash

# Option 1 — Automatic ONNXRuntime-TensorRT FP16 Engine Caching:
ros2 run robosignformer sign_node --ros-args -p trt_fp16:=true -p conf_threshold:=0.55

# Option 2 — Pre-compiled Standalone TensorRT FP16 .engine via trtexec:
/usr/src/tensorrt/bin/trtexec \
  --onnx=src/RoboSignFormer/models/robosignformer_jetson.onnx \
  --saveEngine=src/RoboSignFormer/models/robosignformer_fp16.engine \
  --fp16

ros2 run robosignformer sign_node --ros-args \
  -p engine_path:=src/RoboSignFormer/models/robosignformer_fp16.engine \
  -p conf_threshold:=0.55 \
  -p mirror_tta:=true
```

#### ROS2 Topics & Parameters
| Topic / Parameter | Type | Direction | Description |
| :--- | :--- | :---: | :--- |
| `/camera/image_raw` | `sensor_msgs/Image` | Input | Raw BGR/RGB camera stream (`camera_topic` param) |
| **`/robodost/tts_speak`** | **`std_msgs/String`** | **Output** | Recognized Turkish gloss published for downstream TTS nodes (e.g., Piper) |
| `/robodost/sign_update` | `VisionUpdate` / `String` | Output | Structured JSON (`kelime`, `guven_skoru`, `nesne_bulundu`) |
| `/robodost/sign_debug_image` | `sensor_msgs/Image` | Output | Annotated skeletal HUD stream (rendered lazily only when subscribed) |
| `conf_threshold` / `mirror_tta` | `double` / `bool` | Param | Confirmation threshold (`0.55`) and dual-pass mirror TTA (`true`) |
| `engine_path` / `trt_fp16` | `string` / `bool` | Param | Path to compiled `.engine` file, or `trt_fp16:=true` for ONNXRuntime-TRT caching |

---

## 📄 Lisans / License

* **Kaynak Kodu / Source Code:** [Apache License 2.0](LICENSE) — Copyright © 2026 **Abdullah Feyyaz Ekici**.
* **Eğitilmiş Model Ağırlıkları / Pretrained Weights:** **AUTSL** veri setinin *(Sincan & Keleş, 2020)* akademik ticari olmayan paylaşım koşulları doğrultusunda [CC BY-NC 4.0](MODEL_LICENSE.md) altında sunulmaktadır. Üçüncü parti bileşen bildirimleri için [NOTICE](NOTICE) dosyasına bakınız.

---

<a id="citation"></a>

## 📚 Atıf / Citation

**RoboSignFormer** projesini akademik çalışmalarınızda veya robotik sistemlerinizde kullanırsanız lütfen aşağıdaki şekilde atıf yapınız / If you use **RoboSignFormer** in your research or robotics system, please cite:

```bibtex
@software{ekici2026robosignformer,
  author       = {Ekici, Abdullah Feyyaz},
  title        = {RoboSignFormer: A 1.74M-Parameter 4-Stream Skeletal Conv-Transformer for Signer-Independent Turkish Sign Language Recognition},
  year         = {2026},
  version      = {1.1.0},
  url          = {https://github.com/feyyazekici/RoboSignFormer},
  license      = {Apache-2.0}
}
```
