# GNSS-Denied Localization with Multi-Sensor Fusion and SLAM

**Robot Tasarımı ve Uygulamaları 2026–2027 · Konu 14 · Localization, SLAM & Sensor Fusion**

> **Teorik rapor:** [docs/teorik_rapor.md](docs/teorik_rapor.md). Bayes filtresi, EKF/UKF/PF,
> factor graph, VO/LiDAR odometrisi, loop closure, gözlemlenebilirlik, filtering ve
> smoothing, tutarlılık metrikleri ve füzyonun neden başarısız olduğu.

### Grup üyeleri

| Ad Soyad | Öğrenci No |
|---|---|
| Ertuğrul Berk Kargın | 032290044 |
| Mert Arı | 032390074 |
| Mehmet Emin Duran | 032390042 |
| Mustafa Öztürk | 032290109 |
| Ali İhsan Dağaşan | 032390077 |
| Yusuf Mehmet Can Karataş | 60580106882 |

Bir mobil robot, GNSS sinyali olmayan bir endüstriyel yapıda uzun süre gezinir. Teker
odometrisi, gyro ve 2D LiDAR farklı türde hatalar üretir. Bu projede şunları geliştiriyoruz:

- bu sensörleri birleştiren bir **state estimation** sistemi,
- drifti **loop closure** ile düzelten bir **pose-graph SLAM** arka ucu.

Sistemi drift, yanlış data association (tekrarlı koridorlar), kısmi sensör kaybı ve
belirsizlik tutarlılığı (NEES) açısından inceliyoruz.

## Hibrit simülasyon yaklaşımı

| Katman | Araç | Amaç |
|---|---|---|
| Algoritma ve deney simülatörü | Python 2D (`src/`, `simulation/`) | Her sensör hatası ve arızası kontrol altında. Monte Carlo ve NEES deneyleri. Windows'ta doğrudan çalışır. |
| Gerçekçi demo *(sıradaki adım)* | ROS 2 Humble + Gazebo (WSL2 Ubuntu 22.04) | Aynı dünya ve kestirim çekirdeği ROS 2 düğümü olarak. `robot_localization` / `slam_toolbox` ile karşılaştırma. |

## Sistem mimarisi

```
 simülatör (gdsim)                         kestirim (gdslam) – ground truth'u görmez
 ─────────────────                         ─────────────────────────────────────────
 endüstriyel dünya ─┐                      ┌─ dead reckoning (sadece teker)
 diff-drive robot ──┼─ teker enkoderi ───▶─┤
 arıza enjeksiyonu ─┤  gyro            ───▶─┼─ EKF [x y θ v ω b_g | klon]  ── "sadece filtre"
                    └─ 2D LiDAR ─▶ ICP ───▶─┘        │ keyframe başına göreli poz
                                                     ▼
                                   pose graph ◀── loop closure (geometric | appearance)
                                   (LM + robust kernel)      + ICP doğrulama
                                         │ global pose correction ─▶ EKF
                                         ▼
                                   occupancy grid harita
```

- **EKF (`src/gdslam/ekf.py`).** Tekerler [v, ω] ölçer. Gyro ω + bias ölçer; bias, iki
  kaynak aynı büyüklüğü ölçtüğü için gözlemlenebilir. ICP sonucu *stochastic cloning* ile
  göreli poz ölçümü olarak füzyona girer. Bir ICP eşleşmesi tahminle χ² eşiğinin üstünde
  çelişirse kovaryans adaptif olarak büyütülür (bias sıçraması ya da teker kayması gibi
  arızalarda).
- **ICP (`icp.py`).** Point-to-line eşleşme. Kovaryans Hessian'dan hesaplanır, böylece
  koridorda dejenere yön kendiliğinden ortaya çıkar (observability).
- **Pose graph (`posegraph.py`).** SE(2), seyrek Levenberg–Marquardt. Loop kenarlarında
  Huber, Cauchy veya DCS robust kernel seçilebilir.
- **Loop closure (`loopclosure.py`).** İki aday seçme yöntemi var:
  - `geometric`: drift'le büyüyen arama penceresi ve χ² kapısı,
  - `appearance`: menzil histogramı; aliasing'e açık.
- **Değerlendirme (`metrics.py`).** ATE, RPE, NEES/χ² bandı, harita precision/recall.

## Dünya

60×40 m'lik bir hol ve 40 m uzunluğunda özelliksiz bir koridor. Holde **18 birebir aynı raf
bloğu** var; bu aliasing üretir. Koridor da ICP'yi eksen boyunca dejenere bırakır. Rota
yaklaşık 490 m uzunluğunda ve aynı yerlerden birçok kez geçer.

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

## İlk sonuçlar (seed 1, tek koşu)

| Senaryo | Dead reckoning ATE [m] | Sadece filtre ATE [m] | SLAM smoothed ATE [m] | Filtre NEES ort. (bantta %) | Loop closure kabul / yanlış | SLAM harita precision |
|---|---|---|---|---|---|---|
| `baseline` | 62.7 | 3.16 | 0.06 | 4.8 (98%) | 26 / 1 | 1.00 |
| `no_loop_closure` | 62.7 | 3.16 | 3.60 | 4.8 (98%) | 0 / 0 | 0.29 |
| `sensor_loss` | 63.2 | 7.71 | 4.16 | 14.2 (62%) | 10 / 2 | 0.63 |
| `degraded` | 59.1 | 5.50 | 0.79 | 15.2 (40%) | 18 / 1 | 0.63 |
| `aliasing` | 62.7 | 3.46 | 42.60 | 4.8 (95%) | 28 / 18 | 0.12 |
| `aliasing_robust` | 62.7 | 3.46 | 1.20 | 4.8 (95%) | 28 / 18 | 0.35 |

NEES için beklenen değer 3, %95 χ² bandı ise 0.22–9.35. Bunlar tek bir seed'in sonuçları;
Monte Carlo istatistikleri sonraki adımda eklenecek.

> **Not:** Bu sürümün Gazebo çıktı klasörleri (`results/gazebo_*`) bu kayıtta yer almıyor.
> Gazebo koşuları sonraki bir sürümde yeni kestiriciyle tekrarlandı ve bu klasörlerin üzerine
> yazıldı. Bu sürümün Gazebo sonuçları aşağıdaki tablolarda kayıtlı.

Aynı kestirici Gazebo'da (`results/gazebo_<senaryo>/`, gerçek zamanlı, seed 1):

| Senaryo | Platform | Dead reckoning ATE [m] | Sadece filtre ATE [m] | SLAM smoothed ATE [m] | Filtre NEES ort. (bantta %) | Loop closure kabul / yanlış | SLAM harita precision |
|---|---|---|---|---|---|---|---|
| `baseline` | Python | 62.7 | 3.16 | 0.06 | 4.8 (98%) | 26 / 1 | 1.00 |
| `baseline` | Gazebo | 58.4 | 4.21 | 0.03 | 7.0 (67%) | 24 / 0 | 1.00 |
| `sensor_loss` | Python | 63.2 | 7.71 | 4.16 | 14.2 (62%) | 10 / 2 | 0.63 |
| `sensor_loss` | Gazebo | 59.4 | 10.97 | 7.46 | 28.4 (58%) | 6 / 0 | 0.54 |
| `degraded` | Python | 59.1 | 5.50 | 0.79 | 15.2 (40%) | 18 / 1 | 0.63 |
| `degraded` | Gazebo | 66.9 | 7.60 | 3.12 | 25.0 (36%) | 8 / 2 | 0.50 |

Gazebo deterministik değildir: fizik ve sensör thread'leri yüzünden aynı seed bile koşudan
koşuya biraz farklı sonuç verir. Örneğin iki baseline koşusunda filtre ATE 3.8 ve 4.2 m çıktı.

### Hazır ROS 2 yöntemleriyle karşılaştırma (`compare:=true`)

`results/gazebo_baseline_compare/`: aynı Gazebo koşusunda dört kestirici paralel çalıştı.
Figür: `external.png`. Yeniden çizmek için:
`python simulation/plot_external.py results/gazebo_baseline_compare`.

| Yöntem | Kullandığı sensörler | ATE RMSE [m] | Drift [%/10 m] |
|---|---|---|---|
| `robot_localization` (EKF) | teker + gyro | 30.2 | 1.80 |
| Bizim filtre (loop closure yok) | teker + gyro + ICP | 4.78 | 0.72 |
| Bizim SLAM (online) | + pose graph, loop closure | 2.19 | – |
| Bizim SLAM (smoothed keyframe) | aynı | 0.71 | 0.33 |
| `slam_toolbox` (online) | teker odometrisi + LiDAR | 0.66 | 1.52 |

Rapor için yorum:

- **LiDAR'sız füzyon** (`robot_localization`) yalnızca drift'i yavaşlatabilir. GNSS-denied
  ortamda mutlak bir referans olmadan hata sınırsız büyüyor.
- **slam_toolbox'ın online tahmini bizimkinden iyi** (0.66'ya karşı 2.19 m). Taramayı tek
  keyframe'e değil, yerel bir haritaya (scan-to-map) eşliyor ve loop closure düzeltmesini
  anında uyguluyor.
- **Bizim smoothed yörüngemiz benzer doğrulukta.** Bu koşuda 0.71 m; robust kernel'in
  tamamen bastıramadığı bir yanlış loop closure vardı, son ağırlığı 0.48. Bundan önceki
  baseline koşusunda 0.03 m'ydi.
- **slam_toolbox bir belirsizlik tahmini vermiyor**, dolayısıyla NEES ile tutarlılığı
  ölçülemiyor. Bizim sistemin asıl farkı bu: kendi hatasını bilip bilmediği ölçülebiliyor.

Gazebo'da fizik motoru gerçek bir diferansiyel sürüş simüle ediyor:
- tekerler kayıyor,
- gövde dönüşlerde yalpalıyor,
- sensörler ayrı bir thread'de örnekleniyor.

Hata bütçesi bu yüzden Python'dakinden farklı.

- **Nominal koşulda iki platform aynı tabloyu veriyor:** filtre metre mertebesinde drift
  ediyor, loop closure hatayı santimetreye indiriyor.
- **Arıza senaryolarında Gazebo belirgin şekilde daha kötü:**
  - Daha az loop closure doğrulanıyor (6–8'e karşı 10–18).
  - Filtre daha aşırı güvenli (NEES 25–28).
  - Gerçek kayma ve gövde dinamiği, ideal 2D gürültü modelinin hesaba katmadığı hatalar
    ekliyor. Bu, "neden füzyon başarısız olur" başlığı için iyi bir tartışma malzemesi.

## Karşılaşılan sorunlar ve çözümler

1. **Tek adımlık hız gecikmesi.** Pozu bir önceki adımın ω'sıyla ilerletmek her dönüşte
   yaklaşık ω·dt kadar yaw hatası bırakıyordu. Kovaryans bu hatayı bilmediği için NEES
   patlıyordu (kenar χ² ortalaması 151). Ölçüm-sonra-ilerlet sıralamasıyla bu değer 1.9'a
   indi.
2. **Korelasyonlu ölçümü bağımsız saymak.** Her taramada aynı keyframe'e ICP yapmak aynı
   bilgiyi defalarca saymak demekti ve filtre aşırı güvenli hale geliyordu. Çözüm, keyframe
   başına tek bir ölçüm.
3. **Modellenmemiş sistematik teker hatası.** Teker yarıçapı hatası tekerin ω ölçümünü
   saptırıyor, bu sapma da gyro bias kestirimine sızıyor. Tekere fazladan ölçüm
   belirsizliği eklemek gerekti.
4. **Robust kernel tek başına yetmiyor.**
   - Cauchy kernel yanlış loop closure'ları bastırıyor (aliasing'de ATE 43 → 1.2 m).
   - DCS (Φ = 1…50) doğru kenarları da bastırdı.
   - Tutarsız (aşırı güvenli) bir ön uç, *gerçek* büyük düzeltmeleri de aykırı gibi
     gösterir. Bu yüzden ön uçta adaptif kovaryans gerekti.
5. **Adaptif filtrenin riski.** Kovaryansı çarpımsal olarak büyütmek tozlu bölgede filtreyi
   ıraksattı. Model hatası ile ölçüm hatasını ayırmak için adaptasyonu yalnızca yüksek
   kaliteli eşleşmelerle sınırladık.
6. **Koridor dejenerasyonu.** Gürültülü yüzey normalleri koridor ekseninde sahte bilgi
   üretiyor. ICP'nin belirsizliği ideal durumdakinden küçük çıkıyor.

Gazebo'ya taşırken çıkanlar:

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
      (`trusted_max_std: 0.08`). Dejenere bir eşleşme tahmini ezemiyor.

## İlerleme günlüğü

| Tarih | Ne yapıldı? | Mevcut durum | Sonraki adım |
|---|---|---|---|
| 2026-12-17 | Kayıt formu ve Konu 14 isterleri incelendi.<br>Python 2D simülatörü yazıldı: 110×40 m endüstriyel yapı, 18 özdeş raf, 40 m koridor, teker / gyro / 2D LiDAR modelleri, arıza enjeksiyonu.<br>Kestirim çekirdeği: EKF + ICP ön uç, pose graph arka uç, loop closure, occupancy grid, metrikler.<br>6 senaryo koşuldu; çıktılar `results/<senaryo>/`. | Çalışan: simülatör, kestirici, 6 senaryo, birim testleri.<br>İlk sonuç (baseline): filtre ATE 3.16 m, SLAM 0.06 m.<br>Karar: hibrit yaklaşım (Python + ROS 2 / Gazebo); ground truth yalnızca değerlendirmede kullanılır; yanlış eşleşmelere karşı Cauchy robust kernel (aliasing 41.4 m → 1.2 m). | Aynı çekirdeği ROS 2 / Gazebo'da çalıştırmak. |
| 2026-12-18 | ROS 2 Humble + Gazebo Classic 11 paketi `gdslam_ros`: estimator, fault_injector, route_follower düğümleri; dünya Python'dan üretiliyor (`export_world.py`).<br>`compare:=true` ile robot_localization ve slam_toolbox aynı koşuda.<br>baseline, sensor_loss, degraded Gazebo'da koşuldu. | Çalışan: Gazebo simülasyonu, RViz görselleştirmesi, karşılaştırma.<br>Sorunlar: LiDAR'ın robotun kendi gövdesini görmesi ve zaman damgası sırası; ikisi de çözüldü.<br>İlk Gazebo filtre ATE: 4.21 / 10.97 / 7.60 m; online SLAM 2.19 m, slam_toolbox 0.66 m. | Teorik raporu yazmak. |
| 2026-12-18 | Teorik rapor `docs/teorik_rapor.md`: Bayes filtresi, EKF / UKF / PF, teker / görsel / LiDAR odometrisi, gözlemlenebilirlik, factor graph, filtering ve smoothing, loop closure, NEES / NIS, füzyonun başarısızlık nedenleri. | Rapor tamamlandı.<br>Açık soru: tek koşudaki NEES testi tutarlılığı kanıtlamaya yetiyor mu? | Monte Carlo tutarlılık testi. |

## Klasör düzeni

```
src/gdsim/        simülatör: dünya, robot, sensörler ve arızalar
src/gdslam/       kestirim: EKF, ICP, pose graph, loop closure, harita, metrikler
simulation/       çalıştırıcı, görselleştirme, senaryolar (YAML)
results/          senaryo çıktıları (grafikler, metrics.json)
tests/            birim ve uçtan uca testler
docs/             teorik rapor (teorik_rapor.md)
cv/ assets/ references/
```
