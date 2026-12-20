# GNSS-Denied Localization with Multi-Sensor Fusion and SLAM

**Robot Tasarımı ve Uygulamaları 2026–2027 · Konu 14 · Localization, SLAM & Sensor Fusion**

> **Teorik rapor:** [docs/teorik_rapor.md](docs/teorik_rapor.md). Bayes filtresi, EKF/UKF/PF,
> factor graph, VO/LiDAR odometrisi, loop closure, gözlemlenebilirlik, filtering ve
> smoothing, tutarlılık metrikleri ve füzyonun neden başarısız olduğu.
>
> **Sunum:** 10 dakikalık proje sunumu (bağlantı grup içinde paylaşılır).

### Grup üyeleri

| Ad Soyad | Öğrenci No |
|---|---|
| Ertuğrul Berk Kargın | 032290044 |
| Mert Arı | 032390074 |
| Mehmet Emin Duran | 032390042 |
| Mustafa Öztürk | 032290109 |
| Ali İhsan Dağaşan | 032390077 |
| Yusuf Mehmet Can Karataş | 60580106882 |

## Proje amacı ve problem tanımı

### Problem tanımı

Bir mobil robot, GNSS sinyali olmayan bir endüstriyel yapıda uzun süre gezinir ve daha önce
görmediği koridorlara ulaşır. Sensörleri farklı türde hatalar üretir:

- **Teker odometrisi:** yarıçap hatası (sistematik) ve kayma.
- **Gyro:** gürültü ve zamanla değişen bias; yönelim hatası birikir.
- **2D LiDAR:** menzil gürültüsü, toz, uzun koridorda boyuna yönde bilgi eksikliği.

Tek bir kaynakla yapılan konumlandırma zamanla bozulur. Bunun üstüne dört zorluk gelir:

1. **Drift:** GNSS olmadan mutlak konum gözlenemez; hata sınırsız büyür.
2. **Tekrarlı yapı:** 18 özdeş raf bloğu yanlış data association riski yaratır.
3. **Kısmi sensör kaybı:** LiDAR kesintisi veya gyro arızasında kalan kaynakların önemi değişir.
4. **Belirsizlik tutarlılığı:** Kestiricinin bildirdiği belirsizlik gerçek konum hatasıyla
   uyuşmalıdır.

### Amaç

- Teker, gyro ve 2D LiDAR'ı birleştiren bütünleşik bir **state estimation** sistemi (ön uç
  filtre) geliştirmek.
- Drift'i **loop closure** ile düzelten bir **pose-graph SLAM** arka ucu ve çevrenin
  occupancy grid haritasını oluşturmak.
- Sistemi yanlış eşleşmelere ve geçici sensör kaybına dayanıklı hale getirmek.
- Belirsizlik tahmini ile gerçek hata arasındaki ilişkiyi NEES ve Monte Carlo ANEES ile
  ölçmek.
- Simülasyonda gerçek ve tahmini konumun farkını, haritanın zaman içinde oluşumunu, tekrar
  ziyaretlerdeki düzeltmeleri ve sensör kaybından sonraki davranışı izlenebilir kılmak.

**Değerlendirme ölçütleri:** ATE ve RPE (doğruluk), NEES ve ANEES'in %95 bandında kalma oranı
(tutarlılık), occupancy grid precision ve recall (harita), hazır ROS 2 yöntemleriyle
karşılaştırma.

## Kapsam ve iş paketleri

### Kapsam

| Kapsamda | Kapsam dışında |
|---|---|
| Düzlemde (2D) hareket eden diferansiyel sürüşlü robot | 3D hareket ve 3D LiDAR |
| Teker enkoderi, gyro ve 2D LiDAR | Kamera ve görsel odometri (raporda teorik olarak ele alındı) |
| Statik endüstriyel ortam: hol, özdeş raflar, koridor | Hareketli engeller ve insanlar |
| Python 2D simülatörü ve ROS 2 Humble + Gazebo Classic 11 | Gerçek robot donanımı |
| EKF (ana kestirici); UKF ve PF karşılaştırma için | Haritasız global konumlandırma ("kaçırılmış robot") |
| 6 senaryo: nominal, loop closure'sız, sensör kaybı, bozulma, aliasing, robust aliasing | |

### İş paketleri

| İP | İçerik | Çıktı | Durum |
|---|---|---|---|
| İP1 · Gereksinim analizi ve literatür | Kayıt formu, Konu 14 isterleri, kaynak taraması | [references/kaynakca.md](references/kaynakca.md) | Tamamlandı |
| İP2 · Simülasyon ortamı | Dünya, robot, sensör modelleri, arıza enjeksiyonu | `src/gdsim/`, [assets/dunya.png](assets/dunya.png) | Tamamlandı |
| İP3 · Kestirim çekirdeği | EKF, ICP, pose graph, loop closure, occupancy grid | `src/gdslam/` | Tamamlandı |
| İP4 · Senaryolar ve değerlendirme | 6 senaryo; ATE, RPE, NEES ve harita metrikleri | `simulation/scenarios/`, `results/<senaryo>/` | Tamamlandı |
| İP5 · ROS 2 / Gazebo | Düğümler, robot modeli, dünya; robot_localization ve slam_toolbox ile karşılaştırma | `simulation/ros2_ws/`, `results/gazebo_*/` | Tamamlandı |
| İP6 · Tutarlılık analizi | Monte Carlo ANEES, teker ölçeği kestirimi, korelasyonlu ICP gürültüsü | `simulation/monte_carlo.py`, `results/monte_carlo/` | Tamamlandı |
| İP7 · Yöntem karşılaştırması | EKF, UKF ve PF, 20 koşu | `src/gdslam/filters.py`, `results/monte_carlo/filters_*.png` | Tamamlandı |
| İP8 · Teorik rapor | 14 bölüm, 43 kaynak | [docs/teorik_rapor.md](docs/teorik_rapor.md) | Tamamlandı |
| İP9 · Teslim ve sunum | README, sunum, CV'ler, GitHub | README, `cv/` | Devam ediyor |

## Hibrit simülasyon yaklaşımı

| Katman | Araç | Amaç |
|---|---|---|
| Algoritma ve deney simülatörü | Python 2D (`src/`, `simulation/`) | Her sensör hatası ve arızası kontrol altında. Monte Carlo ve NEES deneyleri. Windows'ta doğrudan çalışır. |
| Gerçekçi demo | ROS 2 Humble + Gazebo (WSL2 Ubuntu 22.04) | Aynı dünya ve kestirim çekirdeği ROS 2 düğümü olarak. `robot_localization` / `slam_toolbox` ile karşılaştırma. |

## Sistem mimarisi

![Sistem mimarisi](assets/mimari.svg)

```
 simülatör (gdsim)                         kestirim (gdslam) – ground truth'u görmez
 ─────────────────                         ─────────────────────────────────────────
 endüstriyel dünya ─┐                      ┌─ dead reckoning (sadece teker)
 diff-drive robot ──┼─ teker enkoderi ───▶─┤
 arıza enjeksiyonu ─┤  gyro            ───▶─┼─ EKF / UKF / PF [x y θ v ω b_g s_l s_r | n | klon]  ── "sadece filtre"
                    └─ 2D LiDAR ─▶ ICP ───▶─┘        │ keyframe başına göreli poz
                                                     ▼
                                   pose graph ◀── loop closure (geometric | appearance)
                                   (LM + robust kernel)      + ICP doğrulama
                                         │ global pose correction ─▶ EKF
                                         ▼
                                   occupancy grid harita
```

- **EKF (`src/gdslam/ekf.py`).** Tekerler [v, ω] ölçer. Gyro ω + bias ölçer; bias, iki
  kaynak aynı büyüklüğü ölçtüğü için gözlemlenebilir. Teker ölçek faktörleri (s_l, s_r)
  durumda kestirilir. ICP sonucu *stochastic cloning* ile göreli poz ölçümü olarak füzyona
  girer. Ardışık ICP ölçümleri aynı taramayı paylaştığı için hataları korelasyonludur; önceki
  ölçümün gürültüsü (n) de durumda tutulur. Bir ICP eşleşmesi tahminle χ² eşiğinin üstünde
  çelişirse kovaryans adaptif olarak büyütülür (bias sıçraması ya da teker kayması gibi
  arızalarda).
- **UKF ve PF (`filters.py`).** Aynı arayüz ve aynı ölçümler; config'de
  `estimator.ekf.filter: ekf | ukf | pf`. Karşılaştırma aşağıda.
- **ICP (`icp.py`).** Point-to-line eşleşme. Kovaryans Hessian'dan hesaplanır, böylece
  koridorda dejenere yön kendiliğinden ortaya çıkar (observability). Bilgisi çok zayıf olan
  yön ölçümden tamamen çıkarılır.
- **Pose graph (`posegraph.py`).** SE(2), seyrek Levenberg–Marquardt. Loop kenarlarında
  Huber, Cauchy veya DCS robust kernel seçilebilir.
- **Loop closure (`loopclosure.py`).** İki aday seçme yöntemi var:
  - `geometric`: drift'le büyüyen arama penceresi ve χ² kapısı,
  - `appearance`: menzil histogramı; aliasing'e açık.
- **Değerlendirme (`metrics.py`).** ATE, RPE, NEES/χ² bandı, harita precision/recall.

## Yöntem seçimi ve alternatifler

Her karar ya bir deneyle ya da raporda bir argümanla destekleniyor.

| Karar | Seçilen | Alternatifler | Gerekçe |
|---|---|---|---|
| Ön uç kestirici | EKF | UKF, PF | Üçü de aynı arayüzle yazıldı ve 20 koşuda karşılaştırıldı. EKF en doğru ve en tutarlı sonuç verdi. UKF nominal koşulda EKF ile aynı ama %30 daha yavaş. PF hem daha az doğru hem aşırı güvenli. |
| Arka uç | Pose graph (keyframe smoothing) | EKF-SLAM, FastSLAM | Smoothing geçmişi yeniden doğrusallaştırır ve loop closure'ı tüm yörüngeye dağıtır. Seyrek yapısı sayesinde ölçeklenir (rapor §9). |
| Göreli ölçüm füzyonu | Stochastic cloning | Ardışık mutlak poz | Göreli ölçümü çift saymadan, tutarlı biçimde füzyona sokar. |
| Scan matching | Point-to-line ICP | Point-to-point ICP, NDT, korelatif | Yapısal iç mekânda hızlı yakınsar; kovaryansı Hessian'dan çıkar ve dejenerasyonu gösterir. |
| Loop closure kararı | Geometrik aday + χ² kapısı + ICP | Görünüş (menzil histogramı) | Özdeş raflarda görünüş tabanlı yöntem 28 eşleşmenin 18'ini yanlış kabul etti (`aliasing`). |
| Yanlış eşleşmeye karşı | Cauchy kernel | Huber, DCS, switchable constraints | Cauchy 18 yanlış kenarı bastırdı (56 → 0.10 m); DCS doğru kenarları da bastırdı. |
| Kalibrasyon | Teker ölçekleri durumda | Ek beyaz gürültü | Monte Carlo testi ek gürültünün tutarlı olamayacağını gösterdi; kestirmek doğruluğu ~20 kat artırdı. |
| Simülasyon | Python 2D + ROS 2/Gazebo | Yalnızca Gazebo | Python: hızlı, deterministik, Monte Carlo için. Gazebo: gerçek fizik ve ROS 2 entegrasyonu. |

## Dünya

![Simülasyon dünyası](assets/dunya.png)

60×40 m'lik bir hol ve 40 m uzunluğunda özelliksiz bir koridor. Holde **18 birebir aynı raf
bloğu** var; bu aliasing üretir. Koridor da ICP'yi eksen boyunca dejenere bırakır. Rota
yaklaşık 490 m uzunluğunda ve aynı yerlerden birçok kez geçer.

## Geliştirme araçları

| Araç | Kullanım |
|---|---|
| Python ≥ 3.10 (geliştirmede 3.15; WSL tarafında 3.10) · NumPy · SciPy · Matplotlib · PyYAML | Simülatör, kestirim, deneyler, grafikler |
| pytest | Birim ve uçtan uca testler (`tests/`) |
| ROS 2 Humble · Gazebo Classic 11 · RViz2 | Gerçekçi demo (WSL2 Ubuntu 22.04) |
| `robot_localization`, `slam_toolbox` | Hazır yöntemlerle karşılaştırma |
| Git / GitHub | Sürüm kontrolü ve teslim |

## Kurulum ve çalıştırma

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Canlı animasyon:

```powershell
.venv\Scripts\python simulation\run.py simulation\scenarios\baseline.yaml --live
```

Bütün senaryolar, ekran açmadan (çıktılar `results/<senaryo>/` klasörüne yazılır):

```powershell
.venv\Scripts\python simulation\run.py simulation\scenarios\baseline.yaml simulation\scenarios\no_loop_closure.yaml simulation\scenarios\sensor_loss.yaml simulation\scenarios\degraded.yaml simulation\scenarios\aliasing.yaml simulation\scenarios\aliasing_robust.yaml
```

Animasyonu GIF olarak kaydetmek için:

```powershell
.venv\Scripts\python simulation\run.py simulation\scenarios\sensor_loss.yaml --record results\sensor_loss\run.gif --viz-every 3
```

Testler:

```powershell
.venv\Scripts\python -m pytest
```

Her senaryo `baseline.yaml` dosyasını `extends:` ile devralır ve yalnızca değişen
parametreleri yazar. Sensörlerin **gerçek** davranışı (`sensors`, `faults`) ile
kestiricinin **varsaydığı** model (`estimator`) ayrı tutulur. Böylece model uyumsuzluğu
bilerek kurulabilir.

## ROS 2 Humble + Gazebo Classic 11 (WSL2 Ubuntu 22.04)

`simulation/ros2_ws/src/gdslam_ros` paketi aynı kestirim çekirdeğini Gazebo'da çalıştırır.

**Tek kaynaktan beslenme:**

- Gazebo dünyası `src/gdsim/world.py` dosyasından üretilir (`scripts/export_world.py`).
- Aynı senaryo YAML'ı şunların hepsini belirler:
  - robotun gerçek sensör hataları (xacro argümanları),
  - enjekte edilen arızalar,
  - rota,
  - kestirici ayarları.

```
Gazebo (fizik + sensör eklentileri)                     gdslam_ros düğümleri
───────────────────────────────────                     ────────────────────
diff_drive  ── /joint_states ──┐
IMU 100 Hz  ── /imu_raw ───────┼─▶ fault_injector ─▶ /wheel_states /imu /scan ─▶ estimator ─▶ /gdslam/*, TF map→odom
LiDAR 10 Hz ── /scan_raw ──────┘        ▲ (bölge için GT)                      ▲ (GT yalnızca kayıt)
p3d         ── /ground_truth/odom ──────┴──▶ route_follower ─▶ /cmd_vel        │
                                                     └─▶ /route_done ───────────┘ bitir, değerlendir, kaydet
```

**Fiziksel hata modelleri:**

- Teker yarıçapları URDF'te gerçekten farklı (0.0998 / 0.1003 m); kestirici ise nominal 0.1 m
  varsayıyor.
- Gyro gürültüsü ve bias'ı Gazebo'nun IMU gürültü modelinden geliyor.
- LiDAR, 360 ışın ve Gauss menzil gürültüsü ile çalışıyor.

**Düğümler:**

- **fault_injector:** kesinti, toz, bias sıçraması ve teker kayması arızalarını ekler.
- **estimator:** `SlamSystem`'i sarmalar. Sonunda 2D simülatörle aynı değerlendirmeyi (metrikler
  ve grafikler) `results/gazebo_<senaryo>/` klasörüne yazar.

Windows'tan, proje klasöründe açılmış bir PowerShell'den çalıştırmak için (betik derlemeyi
`~/gdslam_ws` altında yapar):

```powershell
wsl -d Ubuntu-22.04 -- bash simulation/ros2_ws/run_gazebo.sh simulation/scenarios/baseline.yaml gui:=true rviz:=true
```

Launch argümanları:

- `scenario:=<yaml>`
- `gui:=true|false` (gzclient penceresi)
- `rviz:=true|false`
- `speed:=2.0` (hedef gerçek zaman çarpanı; yalnızca hızlı göz atmak için, raporlanacak
  sonuçlarda `1` kullanın, bkz. madde 9)
- `out_dir:=...`
- `compare:=true`: aynı koşuda `robot_localization` (teker + gyro EKF) ve `slam_toolbox`
  (Karto + Ceres) da çalışır. Yörüngeleri `metrics.json` içindeki `external` alanına yazılır.
  Paketler ayrıca kurulmalıdır:

  ```bash
  sudo apt install ros-humble-robot-localization ros-humble-slam-toolbox
  ```

RViz'de şunlar görünür:

- SLAM haritası,
- ground truth (siyah), sadece filtre (turuncu, kovaryans elipsiyle), SLAM keyframe'leri (mavi),
- loop closure'lar (yeşil doğru / kırmızı yanlış),
- arıza sonrası LiDAR taraması.

## Çıktılar

Her senaryo için şu dosyalar üretilir:

- `trajectories.png`: yörüngeler; loop closure'lar doğru/yanlış olarak etiketli.
- `errors.png`: konum hatası, filtre 3σ zarfı, NEES ve χ² bandı, ICP belirsizliği
  (observability), sensör durum şeridi.
- `maps.png`: aynı taramalarla üç harita: gerçek pozlarla (referans), sadece filtreyle ve
  SLAM ile.
- `metrics.json`: tüm metrikler.

## Sonuçlar (seed 1, tek koşu)

| Senaryo | Dead reckoning ATE [m] | Sadece filtre ATE [m] | SLAM smoothed ATE [m] | Filtre NEES ort. (bantta %) | Loop closure kabul / yanlış | SLAM harita precision |
|---|---|---|---|---|---|---|
| `baseline` | 62.7 | 0.08 | 0.08 | 0.93 (78%) | 26 / 1 | 1.00 |
| `no_loop_closure` | 62.7 | 0.08 | 0.07 | 0.93 (78%) | 0 / 0 | 1.00 |
| `sensor_loss` | 63.2 | 1.13 | 0.11 | 1.28 (85%) | 22 / 1 | 1.00 |
| `degraded` | 59.1 | 1.11 | 4.45 | 23.3 (38%) | 17 / 4 | 0.48 |
| `aliasing` | 62.7 | 0.44 | 56.42 | 4.44 (97%) | 28 / 18 | 0.08 |
| `aliasing_robust` | 62.7 | 0.44 | 0.10 | 4.44 (97%) | 28 / 18 | 1.00 |

NEES için beklenen değer 3, %95 χ² bandı ise 0.22–9.35. Bunlar tek bir seed'in sonuçları.

- **Kalibrasyon belirleyici.** Filtre teker ölçek faktörlerini de kestiriyor (gerçek
  0.998 / 1.003, kestirim ±0.0003). Bu sayede LiDAR'lı filtre 492 m'de yalnızca 0.08 m drift
  ediyor. Ölçekler kestirilmeyen ilk sürümde bu değer 3.16 m'ydi.
- **Loop closure'ın etkisi en çok kesintiden sonra görülüyor.** `sensor_loss`'ta smoothed
  ATE loop closure ile 0.11 m, loop closure'sız 1.70 m. Kesintisiz baseline'da simülasyon
  ideal olduğu için fark yok.
- **`degraded`'da filtre aşırı güvenli.** Teker kayması ve toz modelde yok.

### Monte Carlo tutarlılık testi (20 koşu)

```powershell
.venv\Scripts\python simulation\monte_carlo.py simulation\scenarios\baseline.yaml --runs 20
.venv\Scripts\python simulation\monte_carlo.py simulation\scenarios\baseline.yaml --runs 20 --randomize-systematic
```

Koşular paralel çalışır; 16 çekirdekte 20 koşu yaklaşık 1–2 dakika sürer. Çıktılar
`results/monte_carlo/<senaryo>/` altında: `summary.json`, `anees.png`, `anees.npz`.
"Aynı robot" deneyinde her koşu aynı kalibrasyon hatalarını taşır. "Farklı robotlar"
deneyinde (`--randomize-systematic`) her koşu kendi teker ölçeğini ve gyro bias'ını çeker.

**İlk sürüm** (teker ölçek hatası beyaz gürültüyle örtülüyor):

| Deney | Tek koşu NEES bantta | ANEES bantta (bant 2.02–4.16) | Filtre ATE | SLAM smoothed ATE |
|---|---|---|---|---|
| `baseline`, aynı robot | %94 | %25 (%56 üstünde) | 3.15 ± 0.15 m | 0.11 ± 0.05 m |
| `baseline`, farklı robotlar | %78 | %45 (%48 altında) | 1.66 ± 1.01 m | 0.15 ± 0.08 m |
| `sensor_loss`, aynı robot | %61 | %28 (%53 üstünde) | 8.13 ± 1.08 m | 5.77 ± 2.47 m |
| `degraded`, aynı robot | %39 | %19 (%69 üstünde) | 6.69 ± 1.60 m | 3.76 ± 1.65 m |

- Tek koşu testi, filtrenin aynı robot için zamanla ~3 kat aşırı güvenli hale geldiğini
  gizliyordu.
- Sebep: Sabit teker ölçek hatası beyaz gürültüyle örtülmüştü. Bu yaklaşım tek robot için ve
  robot popülasyonu için aynı anda tutarlı olamıyor.

**Ara sürüm** (teker ölçek faktörleri durumda, ICP'de dejenere yön çıkarılıyor): Doğruluk
~20 kat arttı (baseline filtre ATE 0.14 ± 0.06 m), aşırı güven kayboldu. Ama filtre bu kez
temkinliydi: ANEES ~0.6, yani belirsizliğini ~5 kat büyük gösteriyordu.

**Son sürüm** (+ ardışık ICP ölçümlerinin korelasyonu modelleniyor):

| Deney | Tek koşu NEES bantta | ANEES ort. | ANEES bantta (bant 2.02–4.16) | Filtre ATE | SLAM smoothed ATE |
|---|---|---|---|---|---|
| `baseline`, aynı robot | %97 | 1.98 | %38 (%62 altında) | 0.14 ± 0.06 m | 0.05 ± 0.03 m |
| `baseline`, farklı robotlar | %97 | 1.99 | %37 (%63 altında) | 0.14 ± 0.06 m | 0.08 ± 0.05 m |
| `sensor_loss`, aynı robot | %97 | 1.92 | %33 (%67 altında) | 0.86 ± 0.49 m | 0.07 ± 0.04 m |
| `degraded`, aynı robot | %37 | 53.9 | %9 (%64 üstünde) | 2.86 ± 1.76 m | 2.12 ± 1.40 m |

- **Temkinliliğin kaynağı ölçüldü.** ICP ölçümlerinin gerçek hataları tek tek tutarlı
  (NEES 2.7, beklenen 3). Ama ardışık iki ölçümün hataları arasında −0.38 korelasyon var;
  iki adım ötedekilerle ~0. Aynı keyframe taraması bir eşleşmede "hedef", sonrakinde
  "kaynak" olduğu için gürültüsü iki ölçüme ters işaretle giriyor ve toplamda birbirini
  götürüyor. Filtre bu hataları bağımsız sayıp topluyordu.
- **Çözüm: renkli ölçüm gürültüsü.** Hata MA(1) sürecidir: e_k = w_k + θ·w_{k−1}, θ = −0.46.
  Önceki ölçümün gürültüsü w_{k−1} durumda tutuluyor (`icp_ma_coeff`). ANEES 0.6'dan 1.98'e
  çıktı (beklenen 3). Bandın alt sınırına (2.02) çok yakın; hafif temkinli.
- **`degraded`'da aşırı güven arttı** (ANEES 36 → 54). Korelasyonu modellemek gereksiz
  varyansı kaldırdı. Modelde olmayan kayma artık hiçbir "emniyet payıyla" örtülmüyor.
- Ayrıntılar raporda: [docs/teorik_rapor.md §11.5–11.7](docs/teorik_rapor.md#115-monte-carlo-testi-tek-koşu-neyi-gizliyor).

### EKF, UKF ve PF karşılaştırması (20 koşu, aynı seed'ler)

```powershell
.venv\Scripts\python simulation\monte_carlo.py simulation\scenarios\baseline.yaml simulation\scenarios\sensor_loss.yaml --runs 20 --filter ukf
.venv\Scripts\python simulation\monte_carlo.py simulation\scenarios\baseline.yaml simulation\scenarios\sensor_loss.yaml --runs 20 --filter pf
.venv\Scripts\python simulation\plot_filters.py baseline sensor_loss
```

Üç filtre aynı durumu, aynı gürültü modelini ve aynı ölçümleri kullanıyor; yalnızca kestirim
yöntemi farklı. Figürler: `results/monte_carlo/filters_<senaryo>.png`.

| Senaryo | Filtre | ANEES ort. (medyan) | Bantta / üstünde / altında | Filtre ATE | SLAM smoothed ATE | Süre / koşu |
|---|---|---|---|---|---|---|
| `baseline` | EKF | 1.98 (1.95) | %38 / %0 / %62 | 0.14 ± 0.06 m | 0.05 ± 0.03 m | 26 s |
| `baseline` | UKF | 1.98 (1.95) | %37 / %0 / %63 | 0.14 ± 0.06 m | 0.05 ± 0.03 m | 34 s |
| `baseline` | PF (2000 parçacık) | 62.9 (23.9) | %8 / %89 / %3 | 0.36 ± 0.23 m | 0.05 ± 0.03 m | 40 s |
| `sensor_loss` | EKF | 1.92 (1.93) | %33 / %0 / %67 | 0.86 ± 0.49 m | 0.07 ± 0.04 m | 21 s |
| `sensor_loss` | UKF | 5.21 (2.05) | %23 / %30 / %48 | 1.12 ± 0.74 m | 0.08 ± 0.04 m | 29 s |
| `sensor_loss` | PF (2000 parçacık) | 38.2 (28.4) | %8 / %89 / %3 | 1.35 ± 0.59 m | 0.20 ± 0.16 m | 34 s |

- **Nominal koşulda UKF ile EKF aynı.** Yönelim belirsizliği küçük olduğu için
  doğrusallaştırma hatası ihmal edilebilir; UKF yalnızca %30 daha yavaş.
- **LiDAR kesintisinden sonra UKF daha kötü.** LiDAR döndüğü anda (t = 290 s) ANEES bandın
  üstüne sıçrıyor. 17 boyutlu artırılmış durumda simetrik sigma noktaları ±√17 ≈ ±4σ'ya
  düşüyor. Büyük yönelim belirsizliğinde bu noktalar dağılımın gerçekte olmadığı bölgeleri
  örnekliyor. Daha küçük α'lı ölçekli UT bunu düzeltebilir (açık konu).
- **PF hem daha az doğru hem aşırı güvenli.** ICP mm hassasiyetinde; 2000 parçacıklık bulut
  bu dar olabilirliği ancak çekirdek yumuşatmasıyla temsil edebiliyor. Her yeniden
  örneklemede çeşitlilik kayboluyor (*sample impoverishment*) ve bulut gerçek belirsizlikten
  dar kalıyor. Gyro bias sıçramasında (t = 150 s) bias parçacıkları yeni değeri
  kapsamadığı için ANEES sıçrıyor. 11 boyutlu sürekli bir durum için PF doğru araç değil.
  PF'nin üstün olduğu yer çok tepeli dağılımlar, örneğin global konumlandırma ve kaçırılmış
  robot problemi.
- **Smoothed sonuç her filtrede aynı.** Arka uç pose graph'ı ön ucun hatalarını büyük ölçüde
  telafi ediyor; PF'de ön uç daha zayıf olduğu için biraz daha kötü.

Son kestirici Gazebo'da (`results/gazebo_<senaryo>/`, gerçek zamanlı, seed 1):

| Senaryo | Platform | Dead reckoning ATE [m] | Sadece filtre ATE [m] | SLAM smoothed ATE [m] | Filtre NEES ort. (bantta %) | Loop closure kabul / yanlış | SLAM harita precision |
|---|---|---|---|---|---|---|---|
| `baseline` | Python | 62.7 | 0.08 | 0.08 | 0.93 (78%) | 26 / 1 | 1.00 |
| `baseline` | Gazebo | 58.2 | 0.30 | 0.04 | 2.9 (78%) | 22 / 0 | 1.00 |
| `sensor_loss` | Python | 63.2 | 1.13 | 0.11 | 1.28 (85%) | 22 / 1 | 1.00 |
| `sensor_loss` | Gazebo | 60.0 | 0.68 | 0.05 | 5.1 (90%) | 18 / 0 | 1.00 |
| `degraded` | Python | 59.1 | 1.11 | 4.45 | 23.3 (38%) | 17 / 4 | 0.48 |
| `degraded` | Gazebo | 66.5 | 3.00 | 2.31 | 62.0 (33%) | 14 / 2 | 0.50 |

İlk sürüm kestiriciyle Gazebo'da filtre ATE'si baseline'da 4.21, sensor_loss'ta 10.97,
degraded'da 7.60 m idi.

- **Gazebo'daki robotun da kalibrasyon hatası var.** Modelde teker yarıçapları doğru, ama
  filtre ölçekleri 1.002 / 0.997 kestiriyor. Lastik–zemin teması ve kayma etkin yarıçapı
  değiştiriyor; tam da gerçek bir robottaki gibi. Ölçek kestirimi bu yüzden Gazebo'da da en
  büyük kazancı verdi.

Gazebo deterministik değildir: fizik ve sensör thread'leri yüzünden aynı seed bile koşudan
koşuya biraz farklı sonuç verir.

### Hazır ROS 2 yöntemleriyle karşılaştırma

`results/gazebo_baseline_compare/`: aynı Gazebo koşusunda dört kestirici paralel çalıştı.
Figür: `external.png`. Yeniden çizmek için:
`python simulation/plot_external.py results/gazebo_baseline_compare`.

| Yöntem | Kullandığı sensörler | ATE RMSE [m] | Drift [%/10 m] |
|---|---|---|---|
| `robot_localization` (EKF) | teker + gyro | 30.4 | 2.03 |
| Bizim filtre (loop closure yok) | teker + gyro + ICP | 0.47 | 0.26 |
| Bizim SLAM (online) | + pose graph, loop closure | 0.17 | 0.37 |
| Bizim SLAM (smoothed keyframe) | aynı | 0.05 | 0.13 |
| `slam_toolbox` (online) | teker odometrisi + LiDAR | 0.57 | 2.31 |

İlk sürüm kestiriciyle bizim değerlerimiz filtre 4.78, online SLAM 2.19, smoothed 0.71 m idi.

Rapor için yorum:

- **LiDAR'sız füzyon** (`robot_localization`) yalnızca drift'i yavaşlatabilir. GNSS-denied
  ortamda mutlak bir referans olmadan hata sınırsız büyüyor.
- **Son sürümde online tahminimiz slam_toolbox'tan iyi** (0.17'ye karşı 0.57 m). İlk sürümde
  durum tersti (2.19'a karşı 0.66 m). Farkı yaratan teker kalibrasyonunun kestirilmesi:
  slam_toolbox teker odometrisini olduğu gibi kullanıyor.
- **slam_toolbox bir belirsizlik tahmini vermiyor**, dolayısıyla NEES ile tutarlılığı
  ölçülemiyor. Bizim sistemin asıl farkı bu: kendi hatasını bilip bilmediği ölçülebiliyor.

Gazebo'da fizik motoru gerçek bir diferansiyel sürüş simüle ediyor:
- tekerler kayıyor,
- gövde dönüşlerde yalpalıyor,
- sensörler ayrı bir thread'de örnekleniyor.

Hata bütçesi bu yüzden Python'dakinden farklı.

- **Nominal koşulda iki platform aynı tabloyu veriyor:** filtre desimetre mertebesinde drift
  ediyor, smoothing santimetreye indiriyor.
- **Gazebo'da filtre daha az tutarlı** (NEES 3–7, Python'da ~1). Gerçek kayma ve gövde
  dinamiği, ideal 2D gürültü modelinin hesaba katmadığı hatalar ekliyor. `degraded`'da bu
  belirgin (NEES 62). Bu, "neden füzyon başarısız olur" başlığı için iyi bir tartışma
  malzemesi.

## Karşılaşılan sorunlar ve çözümler

1. **Tek adımlık hız gecikmesi.** Pozu bir önceki adımın ω'sıyla ilerletmek her dönüşte
   yaklaşık ω·dt kadar yaw hatası bırakıyordu. Kovaryans bu hatayı bilmediği için NEES
   patlıyordu (kenar χ² ortalaması 151). Ölçüm-sonra-ilerlet sıralamasıyla bu değer 1.9'a
   indi.
2. **Korelasyonlu ölçümü bağımsız saymak.** Her taramada aynı keyframe'e ICP yapmak aynı
   bilgiyi defalarca saymak demekti ve filtre aşırı güvenli hale geliyordu. Çözüm, keyframe
   başına tek bir ölçüm.
3. **Modellenmemiş sistematik teker hatası.** Teker yarıçapı hatası tekerin ω ölçümünü
   saptırıyor, bu sapma da gyro bias kestirimine sızıyor. İlk çözüm tekere fazladan ölçüm
   belirsizliği eklemekti. Monte Carlo testi bunun yetmediğini gösterdi (madde 12).
4. **Robust kernel tek başına yetmiyor.**
   - Cauchy kernel yanlış loop closure'ları bastırıyor (aliasing'de ATE 56 → 0.10 m).
   - DCS (Φ = 1…50) doğru kenarları da bastırdı.
   - Tutarsız (aşırı güvenli) bir ön uç, *gerçek* büyük düzeltmeleri de aykırı gibi
     gösterir. Bu yüzden ön uçta adaptif kovaryans gerekti.
5. **Adaptif filtrenin riski.** Kovaryansı çarpımsal olarak büyütmek tozlu bölgede filtreyi
   ıraksattı. Model hatası ile ölçüm hatasını ayırmak için adaptasyonu yalnızca yüksek
   kaliteli eşleşmelerle sınırladık.
6. **Koridor dejenerasyonu.** Gürültülü yüzey normalleri koridor ekseninde sahte bilgi
   üretiyor. ICP'nin belirsizliği ideal durumdakinden küçük çıkıyor. Son sürümde bilgisi
   en güçlü yönün %5'inin altında kalan yön ölçümden tamamen çıkarılıyor
   (`degenerate_ratio`).

Gazebo'ya taşırken çıkanlar (Python simülatöründe bu sorunların hiçbiri yoktu):

7. **LiDAR robotun kendi gövdesini görüyor.** Robot hareket ederken arka sektördeki
   ışınların bir kısmı 0.17–0.41 m'de gövdeye çarpıyordu. Bu noktalar robotla birlikte
   hareket ettiği için ICP'yi "hareket yok" yönüne çekiyordu: ICP kabul oranı %57,
   filtre ATE 12 m. Gerçek sürücülerdeki gibi bir *self-filter* (0.45 m altını at)
   eklendikten sonra kabul oranı %87'ye çıktı.
8. **Ölçümü kendi zaman damgasında işlemek.** Tarama 10 Hz, teker 20 Hz geliyor.
   - Kestirici önce tekerle ilerleyip taramayı sonra işlediğinde tarama 0.05–0.1 s
     sonraki pozla eşleşiyordu.
   - 1 rad/s'lik dönüşte bu, ICP kenarı başına 3–6° demek: U dönüşünde kalıcı −3° yaw
     hatası.
   - Teker aralığını tarama anında bölünce (lineer interpolasyon) SLAM ATE 4.9 m'den
     1.8 m'ye indi.
9. **Simülatörü hızlandırmak ölçümü bozuyor.** Gazebo Classic sensörleri fizikten ayrı bir
   thread'de günceller. Gerçek zamandan hızlı koşarken (speed:=3) tarama damgası ile ışın
   atış anı birbirinden kayıyor:

   | Ölçüt | speed:=1 | speed:=3 |
   |---|---|---|
   | Dönüş başına yaw hatası (rms) | 0.23° | 1.12° |
   | Smoothed NEES | 2.4 | 154 |
   | SLAM ATE [m] | 0.10 | 1.5 |

   Bu, "sensör senkronizasyonu" başlığı için gerçek bir örnek.
10. **Pasif tekerlekler yükü taşıyınca robot ilerlemiyor.** İlk sürümde caster'lar yere
    değiyordu. Tahrik tekerleri yeterli normal kuvvet alamayınca robot ~11 s boyunca
    tekerleri dönerken yerinde kaydı. Caster'lar 5 mm yukarı alındı.
11. **Kusursuz görünen yanlış eşleşme.** sensor_loss'ta, henüz hiçbir arıza yokken
    (t = 22 s) bir ICP eşleşmesi özdeş raf sıraları boyunca 1.2 m kaydı.
    - Eşleşme her kalite testini geçti (rmse, inlier). Filtre NIS'in büyüklüğünü bir
      *model hatası* sanıp kovaryansı şişirdi ve kaymayı kabul etti.
    - Tehlike yalnızca ICP kovaryansının en zayıf yönündeydi: std 0.13 m, en iyi yönde
      0.011 m.
    - İlk deneme ("iki ardışık ihlal görmeden adapte olma") gerçek gyro arızalarında
      adaptasyonu geciktirdi ve Python sensor_loss'u 4.2 → 8.0 m'ye kötüleştirdi.
    - Çözüm: adaptasyonu yalnızca *iyi koşullanmış* eşleşmelere tanımak
      (`trusted_max_std: 0.08`). Dejenere bir eşleşme tahmini ezemiyor. Son sürümde
      ICP kovaryansı artık şişirilmediği için eşik 0.025'e indi.

Monte Carlo testiyle çıkan:

12. **Sistematik hatayı beyaz gürültü saymak.** Madde 3'teki ek varyans tek koşuda tutarlı
    görünüyordu (%94 bantta). 20 koşunun ortalaması ise filtrenin rota sonunda ~3 kat aşırı
    güvenli olduğunu gösterdi.
    - Sabit bir hatanın etkisi yolla doğrusal, beyaz gürültününki karekökle büyür.
    - Çözüm: Teker ölçek faktörlerini duruma eklemek (`estimate_wheel_scale`). Filtre ATE'si
      3.15'ten 0.14 m'ye indi.
13. **Ölçümler tek tek tutarlı, toplamda değil.** Ölçek kestirilince filtre ~5 kat temkinli
    çıktı. Ek varyansları sıfırlamak bunu değiştirmedi. ICP hatalarını doğrudan ölçünce
    sebep görüldü: her ölçüm tek başına tutarlı (NEES 2.7), ama ardışık ölçümlerin hataları
    −0.38 korelasyonlu.
    - Ders: Tutarlılık yalnızca her ölçümün kovaryansıyla değil, ölçümler arası
      korelasyonla da ilgilidir. Bağımsız sanılan korelasyonlu ölçümler, korelasyon
      pozitifse aşırı güven (madde 2), negatifse aşırı temkin üretir.
    - Çözüm: Önceki ölçümün gürültüsünü durumda tutmak (MA(1) renkli gürültü). ANEES 0.6 → 2.0.

## Yol haritası

| Aşama | İçerik | Durum |
|---|---|---|
| 1. Gereksinim analizi | Kayıt formu, teslim beklentileri | Tamamlandı |
| 2. Python simülatörü | Dünya, robot, sensörler, arıza enjeksiyonu | Tamamlandı |
| 3. Kestirim çekirdeği | EKF, ICP, pose graph, loop closure, harita, metrikler | Tamamlandı |
| 4. Senaryolar | baseline, loop closure'sız, sensör kaybı, bozulma, aliasing | Tamamlandı |
| 5. ROS 2 / Gazebo | Düğümler, dünya, robot, karşılaştırma | Tamamlandı |
| 6. Teorik rapor | 14 bölüm, 43 kaynak | Tamamlandı |
| 7. Tutarlılık | Monte Carlo ANEES, kalibrasyon, korelasyon | Tamamlandı |
| 8. Yöntem karşılaştırması | EKF / UKF / PF | Tamamlandı |
| 9. Teslim | Grup bilgileri, CV'ler, GitHub | Tamamlandı |

## İlerleme günlüğü

| Tarih | Ne yapıldı? | Mevcut durum | Sonraki adım |
|---|---|---|---|
| 2026-12-17 | Kayıt formu ve Konu 14 isterleri incelendi.<br>Python 2D simülatörü yazıldı: 110×40 m endüstriyel yapı, 18 özdeş raf, 40 m koridor, teker / gyro / 2D LiDAR modelleri, arıza enjeksiyonu.<br>Kestirim çekirdeği: EKF + ICP ön uç, pose graph arka uç, loop closure, occupancy grid, metrikler.<br>6 senaryo koşuldu; çıktılar `results/<senaryo>/`. | Çalışan: simülatör, kestirici, 6 senaryo, birim testleri.<br>İlk sonuç (baseline): filtre ATE 3.16 m, SLAM 0.06 m.<br>Karar: hibrit yaklaşım (Python + ROS 2 / Gazebo); ground truth yalnızca değerlendirmede kullanılır; yanlış eşleşmelere karşı Cauchy robust kernel (aliasing 41.4 m → 1.2 m). | Aynı çekirdeği ROS 2 / Gazebo'da çalıştırmak. |
| 2026-12-18 | ROS 2 Humble + Gazebo Classic 11 paketi `gdslam_ros`: estimator, fault_injector, route_follower düğümleri; dünya Python'dan üretiliyor (`export_world.py`).<br>`compare:=true` ile robot_localization ve slam_toolbox aynı koşuda.<br>baseline, sensor_loss, degraded Gazebo'da koşuldu. | Çalışan: Gazebo simülasyonu, RViz görselleştirmesi, karşılaştırma.<br>Sorunlar: LiDAR'ın robotun kendi gövdesini görmesi ve zaman damgası sırası; ikisi de çözüldü.<br>İlk Gazebo filtre ATE: 4.21 / 10.97 / 7.60 m; online SLAM 2.19 m, slam_toolbox 0.66 m. | Teorik raporu yazmak. |
| 2026-12-18 | Teorik rapor `docs/teorik_rapor.md`: Bayes filtresi, EKF / UKF / PF, teker / görsel / LiDAR odometrisi, gözlemlenebilirlik, factor graph, filtering ve smoothing, loop closure, NEES / NIS, füzyonun başarısızlık nedenleri. | Rapor tamamlandı.<br>Açık soru: tek koşudaki NEES testi tutarlılığı kanıtlamaya yetiyor mu? | Monte Carlo tutarlılık testi. |
| 2026-12-18 | `simulation/monte_carlo.py`: 20 koşuluk ANEES testi.<br>Teker ölçek faktörleri filtrenin durumuna eklendi.<br>Ardışık ICP hatalarının korelasyonu ölçüldü (−0.38) ve MA(1) gürültü modeli eklendi. | Bulgu: tek koşuda NEES %94 bantta, 20 koşuda ANEES yalnızca %25 bantta (aşırı güven).<br>Ölçek kestirimiyle filtre ATE 3.15 → 0.14 m, ama ANEES 0.6 (aşırı temkin).<br>MA(1) modeliyle ANEES 1.98 (beklenen 3). | EKF / UKF / PF karşılaştırması; Gazebo'yu yeni kestiriciyle yeniden koşmak. |
| 2026-12-20 | UKF ve parçacık filtresi eklendi (`filters.py`), 20 koşuda karşılaştırıldı (`plot_filters.py`).<br>Gazebo'nun tüm senaryoları yeni kestiriciyle yeniden koşuldu. | EKF en doğru ve en tutarlı; UKF nominalde aynı, LiDAR dönüşünde aşırı güvenli; PF hem daha az doğru hem aşırı güvenli.<br>Gazebo baseline: filtre 0.30 m, SLAM 0.04 m; online SLAM 0.17 m, slam_toolbox 0.57 m.<br>Sorun: `compare:=true` koşusu `gazebo_baseline` sonuçlarının üzerine yazıyor; sonuçlar ayrı klasöre alındı. | Teslim dosyaları. |
| 2026-12-20 | `references/kaynakca.md` (43 kaynak), `assets/` (dünya görseli, mimari şeması), README formdaki maddelere göre tamamlandı.| 14 test geçiyor.<br>README'deki kişisel dosya yolu kaldırıldı.| |

## Kaynaklar

Tam liste ve konu tablosu: [references/kaynakca.md](references/kaynakca.md) (43 kaynak).
Temel kaynaklar: Thrun, Burgard ve Fox (2005) *Probabilistic Robotics*; Bar-Shalom, Li ve
Kirubarajan (2001); Cadena vd. (2016); Dellaert ve Kaess (2017); Censi (2007).

## Klasör düzeni

```
src/gdsim/        simülatör: dünya, robot, sensörler ve arızalar
src/gdslam/       kestirim: EKF (ekf.py), UKF ve PF (filters.py), ICP, pose graph,
                  loop closure, harita, metrikler
simulation/       çalıştırıcı, Monte Carlo, görselleştirme, senaryolar (YAML), ROS 2 paketi
results/          senaryo, Gazebo ve Monte Carlo çıktıları (grafikler, metrics.json)
tests/            birim ve uçtan uca testler
docs/             teorik rapor (teorik_rapor.md)
assets/           mimari diyagramı, dünya görseli
references/       kaynakça (kaynakca.md)
cv/               grup üyelerinin CV'leri
```
