# GNSS-Denied Localization with Multi-Sensor Fusion and SLAM

**Robot Tasarımı ve Uygulamaları 2026–2027 · Konu 14 · Localization, SLAM & Sensor Fusion**

> Teorik rapor daha sonra eklenecek.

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
| `aliasing` | 62.7 | 3.45 | 41.40 | 4.8 (99%) | 28 / 18 | 0.11 |
| `aliasing_robust` | 62.7 | 3.45 | 1.21 | 4.8 (99%) | 28 / 18 | 0.35 |

NEES için beklenen değer 3, %95 χ² bandı ise 0.22–9.35. Bunlar tek bir seed'in sonuçları;
Monte Carlo istatistikleri sonraki adımda eklenecek.

## Geliştirme sırasında öğrendiklerimiz (rapor için notlar)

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
   - Cauchy kernel yanlış loop closure'ları bastırıyor (aliasing'de ATE 41 → 1.2 m).
   - DCS (Φ = 1…50) doğru kenarları da bastırdı.
   - Tutarsız (aşırı güvenli) bir ön uç, *gerçek* büyük düzeltmeleri de aykırı gibi
     gösterir. Bu yüzden ön uçta adaptif kovaryans gerekti.
5. **Adaptif filtrenin riski.** Kovaryansı çarpımsal olarak büyütmek tozlu bölgede filtreyi
   ıraksattı. Model hatası ile ölçüm hatasını ayırmak için adaptasyonu yalnızca yüksek
   kaliteli eşleşmelerle sınırladık.
6. **Koridor dejenerasyonu.** Gürültülü yüzey normalleri koridor ekseninde sahte bilgi
   üretiyor. ICP'nin belirsizliği ideal durumdakinden küçük çıkıyor.

## İlerleme günlüğü

Kayıt formunun GitHub rehberindeki "Sürekli ilerleme kaydı" düzeniyle tutulur. Her çalışma
sonunda tabloya yeni bir satır eklenir:

- **Tarih:** Çalışma güncellemesinin yapıldığı tarih.
- **Ne yapıldı?** O gün/hafta tamamlanan görevler, deneyler, alınan çıktılar.
- **Mevcut durum:** Çalışan bileşenler, karşılaşılan sorunlar, alınan kararlar.
- **Sonraki adım:** Planlanan görevler, hedefler ve bir sonraki çalışma.

| Tarih | Ne yapıldı? | Mevcut durum | Sonraki adım |
|---|---|---|---|
| 2026-12-17 | Kayıt formu ve Konu 14 isterleri incelendi.<br>Python 2D simülatörü yazıldı: 110×40 m endüstriyel yapı, 18 özdeş raf, 40 m koridor, teker / gyro / 2D LiDAR modelleri, arıza enjeksiyonu.<br>Kestirim çekirdeği: EKF + ICP ön uç, pose graph arka uç, loop closure, occupancy grid, metrikler.<br>6 senaryo koşuldu; çıktılar `results/<senaryo>/`. | Çalışan: simülatör, kestirici, 6 senaryo, birim testleri.<br>İlk sonuç (baseline): filtre ATE 3.16 m, SLAM 0.06 m.<br>Karar: hibrit yaklaşım (Python + ROS 2 / Gazebo); ground truth yalnızca değerlendirmede kullanılır; yanlış eşleşmelere karşı Cauchy robust kernel (aliasing 41.4 m → 1.2 m). | Aynı çekirdeği ROS 2 / Gazebo'da çalıştırmak. |

## Klasör düzeni

```
src/gdsim/        simülatör: dünya, robot, sensörler ve arızalar
src/gdslam/       kestirim: EKF, ICP, pose graph, loop closure, harita, metrikler
simulation/       çalıştırıcı, görselleştirme, senaryolar (YAML)
results/          senaryo çıktıları (grafikler, metrics.json)
tests/            birim ve uçtan uca testler
docs/ cv/ assets/ references/
```
