# GNSS'siz Ortamda Çok Sensörlü Füzyon ve SLAM ile Konumlandırma: Teorik Rapor

**Ders:** Robot Tasarımı ve Uygulamaları 2026–2027 · **Konu 14:** GNSS-Denied Localization with
Multi-Sensor Fusion and SLAM

Bu rapor, projedeki kestiricinin dayandığı teoriyi anlatır. Her başlıkta ilgili teori, bizim
uygulamadaki karşılığı ve simülasyonda ölçtüğümüz sonuçla birlikte verilir. Sayılar aksi
belirtilmedikçe Python simülatöründeki seed 1 koşularından alınmıştır (`results/<senaryo>/`);
Gazebo sonuçları ayrıca işaretlenmiştir. Kod referansları repo köküne göredir.

## İçindekiler

1. [Problem tanımı](#1-problem-tanımı)
2. [Olasılıksal durum kestirimi ve Bayes filtresi](#2-olasılıksal-durum-kestirimi-ve-bayes-filtresi)
3. [Sensörler ve gürültü modelleri](#3-sensörler-ve-gürültü-modelleri)
4. [Kalman filtresi ailesi: KF, EKF, UKF](#4-kalman-filtresi-ailesi-kf-ekf-ukf)
5. [Parçacık filtresi](#5-parçacık-filtresi)
6. [Odometri ön ucu: teker, görsel ve LiDAR odometrisi](#6-odometri-ön-ucu-teker-görsel-ve-lidar-odometrisi)
7. [Gözlemlenebilirlik](#7-gözlemlenebilirlik)
8. [Factor graph ve pose graph optimizasyonu](#8-factor-graph-ve-pose-graph-optimizasyonu)
9. [Filtering ve smoothing](#9-filtering-ve-smoothing)
10. [Loop closure ve veri eşleştirme](#10-loop-closure-ve-veri-eşleştirme)
11. [Tutarlılık ve doğruluk metrikleri](#11-tutarlılık-ve-doğruluk-metrikleri)
12. [Füzyon neden başarısız olur?](#12-füzyon-neden-başarısız-olur)
13. [Sonuç ve açık konular](#13-sonuç-ve-açık-konular)
14. [Kaynakça](#14-kaynakça)

---

## 1. Problem tanımı

Kapalı bir endüstriyel yapıda (fabrika, depo, tünel) GNSS sinyali ya hiç yoktur ya da çok
yollu yansıma (multipath) yüzünden güvenilmezdir. Robotun konumunu yalnızca kendi
sensörleriyle kestirmesi gerekir:

- **Propriyoseptif sensörler** robotun kendi hareketini ölçer: teker enkoderleri ve IMU.
  Yüksek frekanslıdır ve ortamdan bağımsızdır, ama yalnızca *göreli* bilgi verirler. Hataları
  integral alınarak birikir.
- **Eksteroseptif sensörler** ortamı ölçer: LiDAR, kamera. Ortamda ayırt edici yapı olduğu
  sürece hatayı sınırlayabilirler. Ancak tekrarlı yapılarda (özdeş raf sıraları, uzun
  koridorlar) yanlış eşleşmeye açıktırlar.

Vaka çalışmasının istediği beş olgu, raporun omurgasını oluşturur:

| Olgu | Raporda | Simülasyonda |
|---|---|---|
| Farklı hata karakterli sensörlerin bütünleşik kestirimi | §3, §4 | `baseline` |
| Tekrarlı koridorlarda yanlış veri eşleştirme | §10 | `aliasing`, `aliasing_robust` |
| Geçici sensör kaybı | §12 | `sensor_loss` |
| Drift ve global poz düzeltmesi | §8, §9 | `baseline` ve `no_loop_closure` |
| Kestirilen belirsizlik ile gerçek hata ilişkisi | §11 | tüm senaryolarda NEES |

**Simülasyon ortamı.** 60 × 40 m'lik bir hal ve buna bağlı 40 m'lik koridor kullanıldı. Halde
3 × 6 özdeş raf (10 × 1.2 m), kolonlar ve makineler var. Rota 492 m uzunluğunda ve her bölgeyi
birden fazla kez ziyaret ediyor (`src/gdsim/world.py`).

---

## 2. Olasılıksal durum kestirimi ve Bayes filtresi

Konumlandırma, gürültülü ölçümlerden gizli bir durumu ($x_t$: konum, yönelim, hız, sensör
bias'ları) kestirme problemidir. Olasılıksal yaklaşım tek bir tahmin yerine durumun
**olasılık dağılımını** (inanç, *belief*) taşır:

$$\mathrm{bel}(x_t) = p(x_t \mid z_{1:t}, u_{1:t})$$

Burada $z$ ölçümleri, $u$ kontrol girdilerini gösterir.

**Markov varsayımı.** Durum geçmişi özetler; bugünkü ölçüm yalnızca bugünkü duruma bağlıdır.
Bu varsayımla inanç özyinelemeli olarak güncellenebilir (Thrun vd., 2005):

$$\overline{\mathrm{bel}}(x_t) = \int p(x_t \mid x_{t-1}, u_t)\, \mathrm{bel}(x_{t-1})\, dx_{t-1} \qquad \text{(tahmin)}$$

$$\mathrm{bel}(x_t) = \eta\, p(z_t \mid x_t)\, \overline{\mathrm{bel}}(x_t) \qquad \text{(ölçüm güncellemesi)}$$

Burada:

- $p(x_t \mid x_{t-1}, u_t)$ **hareket modeli**dir. Tahmin adımı belirsizliği büyütür.
- $p(z_t \mid x_t)$ **ölçüm modeli**dir (olabilirlik). Güncelleme adımı belirsizliği küçültür.
- $\eta$ normalizasyon sabitidir.

Bayes filtresi genel ve kesin bir çerçevedir, ama integral sürekli uzayda genellikle kapalı
biçimde çözülemez. Kestiricilerin farkı bu integrali nasıl yaklaştırdıklarındadır:

| Kestirici | İnancın temsili | Varsayım | Maliyet |
|---|---|---|---|
| Kalman filtresi (KF) | Gauss: $(\mu, \Sigma)$ | Doğrusal model, Gauss gürültü | $O(n^3)$, düşük |
| Genişletilmiş KF (EKF) | Gauss | Model yerel olarak doğrusallaştırılabilir | düşük |
| Unscented KF (UKF) | Gauss, sigma noktalarıyla | Dağılım tek tepeli | EKF'nin ~2–3 katı |
| Parçacık filtresi (PF) | Ağırlıklı örnekler | Yok (keyfi dağılım) | parçacık sayısıyla doğrusal, durum boyutuyla üstel |
| Factor graph / smoothing | Tüm yörünge üzerinde Gauss (MAP) | Tek tepeli, iyi başlangıç | seyrek yapı sayesinde ölçeklenir |

**Bizim uygulamada.**

- Ön uçta bir EKF çalışıyor (`src/gdslam/ekf.py`).
- Arka uçta keyframe'ler üzerinde bir pose graph optimize ediliyor (`src/gdslam/posegraph.py`).
- Bu, modern SLAM sistemlerinin "ön uç filtre / odometri + arka uç smoothing" ayrımının
  sadeleştirilmiş bir örneği.

---

## 3. Sensörler ve gürültü modelleri

Füzyonun başarısı, her sensörün hatasının *doğru* modellenmesine bağlıdır. Model, hatayı
olduğundan küçük gösterirse filtre aşırı güvenli olur. Büyük gösterirse bilgi boşa gider.
İki hata türünü ayırmak gerekir:

- **Rastgele (beyaz) hata:** ölçümden ölçüme bağımsızdır. Ortalama almakla azalır.
- **Sistematik (renkli) hata:** zamanla ilişkilidir; bias, ölçek hatası ve kayma bu türdendir.
  Ortalama almak işe yaramaz. Ya duruma eklenip kestirilmeli ya da ölçüm kovaryansına
  "modellenmemiş hata" olarak katılmalıdır.

### 3.1 Teker odometrisi

Diferansiyel sürüşlü bir robotta sol ve sağ tekerin kat ettiği yollardan ($d_l$, $d_r$) hız ve
açısal hız hesaplanır. $b$ iz genişliğidir:

$$v = \frac{d_l + d_r}{2\,\Delta t}, \qquad \omega = \frac{d_r - d_l}{b\,\Delta t}$$

Hata kaynakları:

- **Teker yarıçapı ve iz genişliği kalibrasyon hatası:** sistematik. Düz giderken bile yön
  hatası üretir (Borenstein ve Feng, 1996).
- **Enkoder kuantizasyonu:** ölçüm adımı başına düzgün dağılımlı hata.
- **Teker kayması:** zemine ve ivmelenmeye bağlıdır, sistematiktir ve sınırsızdır.

Rastgele kısım genellikle kat edilen yolla orantılı bir varyansla modellenir
($\sigma^2 = k\,|d|$).

**Bizim uygulamada.**

- Simülatör:
  - Teker ölçek hataları 0.998 ve 1.003.
  - Yola orantılı gürültü: $k = 10^{-5}\,\text{m}^2/\text{m}$.
  - 2000 tik/devir kuantizasyon.
  - `degraded` senaryosunda bir bölgede %25'e kadar kayma.
- Kestirici ölçek hatasını bilmiyor. Bu yüzden ölçüm kovaryansına ayrıca
  $\sigma_v = 0.01$ m/s ve $\sigma_\omega = 0.05$ rad/s "modellenmemiş hata" ekledik (§12, madde 3).

### 3.2 IMU (jiroskop)

Düzlemsel bir robot için en önemli IMU ölçümü dikey eksendeki açısal hızdır:

$$\omega_{\text{ölçülen}} = \omega + b_g + n_g, \qquad \dot b_g = n_b$$

- $n_g$ beyaz gürültüdür (*angle random walk*).
- Bias $b_g$ yavaşça değişir ve rastgele yürüyüşle modellenir (*bias instability /
  rate random walk*).
- Bu parametreler gerçek sensörlerde Allan varyansı analiziyle belirlenir (Woodman, 2007).

Bias kestirilmezse yön hatası zamanla doğrusal, konum hatası ise yaklaşık karesel büyür.

İvmeölçerin düzlemsel robotta konum için faydası sınırlıdır. Çift integral ve yerçekimi
izdüşümü hataları yüzünden saniyeler içinde metrelerce hata birikir. Bu nedenle yalnızca
jiroskop kullanıldı.

**Bizim uygulamada.**

- Gyro gürültüsü 0.003 rad/s, başlangıç bias'ı 0.004 rad/s, bias rastgele yürüyüşü
  0.0003 rad/s/√s.
- `sensor_loss` senaryosunda t = 150 s'de +0.02 rad/s'lik ani bias sıçraması var.
- Bias durum vektörüne eklendi; baseline sonunda kestirim 0.0057, gerçek değer 0.0063 rad/s.

### 3.3 2D LiDAR

LiDAR her ışın için bir mesafe ölçer. Hata kaynakları:

- **Menzil gürültüsü:** yaklaşık Gauss, birkaç cm.
- **Açısal çözünürlük:** uzak yüzeylerde seyrek örnekleme.
- **Dropout:** yansıtıcı veya siyah yüzey, menzil dışı.
- **Ortam kaynaklı bozulma:** toz, buhar.
- **Robotun kendi gövdesinden yansıma:** §12, madde 7.

LiDAR'ın asıl katkısı tek tek ışınlardan değil, taramalar arası **eşleştirmeden** gelir (§6.3).

**Bizim uygulamada.**

- 360 ışın, 15 m menzil, 0.02 m gürültü, %1 dropout.
- `degraded` senaryosunda tozlu bölgede gürültü 0.12 m'ye, dropout %50'ye çıkıyor.

---

## 4. Kalman filtresi ailesi: KF, EKF, UKF

### 4.1 Kalman filtresi

Doğrusal sistem ve Gauss gürültü varsayımıyla Bayes filtresi kapalı biçimde çözülür:

$$x_t = F x_{t-1} + B u_t + w_t,\quad w_t \sim \mathcal N(0, Q); \qquad z_t = H x_t + v_t,\quad v_t \sim \mathcal N(0, R)$$

Tahmin adımı:

$$\bar x = F x + B u, \qquad \bar P = F P F^\top + Q$$

Güncelleme adımı:

$$y = z - H\bar x,\quad S = H \bar P H^\top + R,\quad K = \bar P H^\top S^{-1}$$

$$x = \bar x + K y,\qquad P = (I - KH)\,\bar P\,(I-KH)^\top + K R K^\top$$

Son ifade **Joseph formu**dur. Sayısal hatalarda bile $P$'nin simetrik ve pozitif tanımlı
kalmasını sağlar.

**İnovasyon** $y$ ve kovaryansı $S$ önemli bir tanı aracıdır. Model doğruysa
$\mathrm{NIS} = y^\top S^{-1} y$ büyüklüğü $\chi^2_m$ dağılımına uyar (§11). Bu, aykırı ölçüm
eleme (*gating*) ve adaptif filtreleme için kullanılır.

### 4.2 Genişletilmiş Kalman filtresi (EKF)

Robot kinematiği doğrusal değildir (yönelime bağlı sinüs ve kosinüs terimleri). EKF modeli,
o anki kestirim etrafında birinci dereceden Taylor açılımıyla doğrusallaştırır:

$$F = \left.\frac{\partial f}{\partial x}\right|_{\hat x}, \qquad H = \left.\frac{\partial h}{\partial x}\right|_{\hat x}$$

Zayıf yanları:

- Doğrusallaştırma hatası belirsizlik büyüdükçe artar.
- Jacobian'ların farklı noktalarda değerlendirilmesi, **gözlemlenemeyen yönlerde sahte bilgi**
  üretebilir. Bu, filtreyi aşırı güvenli yapar (Huang vd., 2010; §7).

**Bizim EKF'miz** (`src/gdslam/ekf.py`) 14 boyutlu bir durum taşır:

$$x = [\,x,\ y,\ \theta,\ v,\ \omega,\ b_g,\ s_l,\ s_r \mid n_x,\ n_y,\ n_\theta \mid x_c,\ y_c,\ \theta_c\,]$$

$n$ bir önceki ICP ölçümünün gürültüsüdür; neden gerektiği §11.7'de.

$s_l, s_r$ teker ölçek faktörleridir: teker, gerçek yolunun $s$ katını ölçer (yarıçap hatası;
Borenstein ve Feng, 1996). Teker ölçüm modeli doğrusal değildir:

$$h(x) = \begin{bmatrix} \tfrac12 (s_l u_l + s_r u_r) \\ (s_r u_r - s_l u_l)/b \end{bmatrix},
\qquad u_{l,r} = v \mp \tfrac12 \omega b$$

Burada $u_{l,r}$ gerçek teker hızları, $b$ teker açıklığıdır. Ölçek faktörleri tek başına
teker ölçümünden gözlemlenemez; gyro $\omega$'yı, LiDAR göreli pozu ölçtüğü için
gözlemlenebilir olurlar. İlk sürümde $s$ ve $n$ durumları yoktu; neden eklendikleri
§11.5–11.7'de.

Tasarım kararları:

1. **Hız durumda.** Teker ve gyro ölçümleri $v$ ve $\omega$'yı ölçer. Bias, iki sensör aynı
   $\omega$'yı ölçtüğü için gözlemlenebilir hale gelir (§7).
2. **Ölçüm önce, ilerletme sonra.** Her adımda önce yaklaşan aralığın $v$ ve $\omega$'sı
   tahmin edilir (rastgele yürüyüş). Ardından teker ve gyro ile güncellenir, en son poz bu
   *güncellenmiş* hızlarla ilerletilir. Aksi halde poz bir önceki adımın hızıyla ilerler ve her
   dönüşte yaklaşık $\omega\,\Delta t$ kadar, kovaryansın bilmediği bir hata kalır (§12, madde 1).
3. **Stochastic cloning** (Roumeliotis ve Burdick, 2002). LiDAR eşleştirmesi iki keyframe
   arasındaki *göreli* pozu ölçer. Son keyframe pozu, korelasyonlarıyla birlikte durumun
   sonuna kopyalanır ($x_c$). Ölçüm modeli
   $h(x) = \ominus(x_c) \oplus (x, y, \theta)$ olur. Böylece göreli ölçüm, mutlak bir ölçüm
   gibi davranıp çift sayılmaz.
4. **Joseph formu** ve her güncellemeden sonra $P$'nin simetrikleştirilmesi.

### 4.3 Unscented Kalman filtresi (UKF)

UKF, Jacobian yerine dağılımı temsil eden $2n+1$ deterministik **sigma noktası** seçer ve
bunları doğrusal olmayan fonksiyondan geçirir (Julier ve Uhlmann, 2004):

$$\mathcal X_0 = \hat x,\qquad \mathcal X_{\pm i} = \hat x \pm \left(\sqrt{(n+\lambda)P}\right)_i,\qquad \lambda = \alpha^2(n+\kappa) - n$$

Çıkan noktaların ağırlıklı ortalaması ve kovaryansı yeni Gauss tahminini verir.

- **Avantajlar:**
  - Ortalamayı ikinci dereceden doğru yakalar.
  - Jacobian türetmeyi gerektirmez.
  - Güçlü doğrusal olmayan durumlarda EKF'den daha tutarlıdır (örneğin büyük yönelim
    belirsizliğinde "muz" şeklindeki dağılım).
- **Dezavantajlar:**
  - Yaklaşık 2–3 kat hesap yükü.
  - Açılar gibi manifold üzerindeki değişkenlerde dikkatli ortalama alınması gerekir.
  - Dağılım tek tepeli olmak zorunda; çok tepeli belirsizliği yine temsil edemez.

**Bizim uygulamamız** (`src/gdslam/filters.py`, `PoseUKF`). EKF ile aynı durumu, gürültü
modelini ve güncelleme mantığını kullanır; yalnızca doğrusal olmayan fonksiyonların nasıl
taşındığı farklıdır. Her güncelleme "yenilik → kazanç" diye iki adıma ayrıldı. EKF yeniliği
Jacobian'la, UKF sigma noktalarıyla hesaplıyor; kazanç adımı ortak. Simetrik $2n$ noktalık
küme kullanıldı ($\alpha = 1$, $\kappa = 0$; bütün ağırlıklar $1/2n$, pozitif). Açılar
dairesel ortalamayla birleştiriliyor. Doğrusal bir ölçümde UKF'nin EKF ile birebir aynı sonucu
verdiği test ediliyor.

**Sonuç** (§11.8): Nominal koşulda UKF ile EKF ayırt edilemiyor. Yönelim belirsizliği küçük
olduğu için doğrusallaştırma hatası ihmal edilebilir. Beklentinin aksine, uzun LiDAR
kesintisinden sonra UKF daha kötü çıktı.

---

## 5. Parçacık filtresi

Parçacık filtresi (PF), inancı ağırlıklı örneklerle temsil eder: $\{x^{[i]}, w^{[i]}\}_{i=1}^{M}$.
Gauss varsayımı yapmaz, bu yüzden **çok tepeli** dağılımları taşıyabilir. Örneğin robotun
"özdeş iki raf sırasından birinde" olduğu durumu temsil edebilir. Döngü üç adımdan oluşur:

1. **Örnekleme:** Her parçacık hareket modelinden örneklenir:
   $x_t^{[i]} \sim p(x_t \mid x_{t-1}^{[i]}, u_t)$.
2. **Ağırlıklandırma:** Her parçacık ölçüm olabilirliğiyle ağırlıklandırılır:
   $w^{[i]} \propto p(z_t \mid x_t^{[i]})$.
3. **Yeniden örnekleme:** Ağırlıklarla orantılı olarak yeniden örneklenir.

Yeniden örnekleme, etkin parçacık sayısı $N_{\text{eff}} = 1/\sum (w^{[i]})^2$ belirli bir
eşiğin altına düştüğünde yapılır.

**Kullanım alanları:**

- **Monte Carlo Localization (MCL)** (Dellaert vd., 1999): bilinen bir haritada global
  konumlandırma ve "kaçırılmış robot" problemi. ROS'taki AMCL bunun uyarlamalı sürümüdür.
- **FastSLAM / Rao-Blackwellized PF** (Montemerlo vd., 2002): yörünge parçacıklarla, harita
  her parçacıkta analitik olarak (EKF veya occupancy grid) tutulur. GMapping bu yaklaşımı
  kullanır.

**Sınırlar:**

- **Boyut laneti:** Gereken parçacık sayısı durum boyutuyla üstel büyür. 14 boyutlu durumumuz
  (bias ve hızlar dahil) için saf PF verimsizdir.
- **Parçacık tükenmesi:** Yeniden örnekleme çeşitliliği azaltır. Tekrarlı ortamda doğru
  hipotez erken elenebilir.
- **Kesin ölçümlerde dejenerasyon:** Olabilirlik çok dar olduğunda birkaç parçacık hariç
  hepsi sıfır ağırlık alır.

**Bizim uygulamamız** (`src/gdslam/filters.py`, `PosePF`). Düzenlenmiş (*regularised*) bir
bootstrap PF (Gordon vd., 1993; Musso vd., 2001); 2000 parçacık.

- Her parçacık poz, gyro bias'ı, iki teker ölçeği ve keyframe pozunun bir kopyasını
  (parçacık başına "klon") taşır.
- Teker ileri hızı, gyro dönüş hızını verir. Tekerin dönüş hızıyla gyro'nunki arasındaki
  uyum parçacıkları ağırlıklandırır; bias ve ölçekler böylece EKF'deki gibi gözlemlenebilir
  olur.
- ICP ölçümü her parçacığın klonundan pozuna göreli pozla karşılaştırılır.
- ICP mm hassasiyetinde olduğu için olabilirlik, bulutun kovaryansıyla orantılı bir çekirdekle
  yumuşatılır (Silverman bant genişliği). Aksi halde tüm ağırlık tek parçacığa gider.
- Yeniden örneklemeden sonra eklenen titreşim, Liu ve West (2001) büzmesiyle yapılır. İlk
  denemede bu büzme yoktu: her yeniden örnekleme bulutu $(1 + h^2)$ kat büyüttü ve koridorda
  hiçbir ölçümün kısıtlamadığı ölçek parametreleri 1.0'dan 25'e ıraksadı.

**Sonuç** (§11.8): PF hem daha az doğru hem aşırı güvenli. Projemizdeki problem haritasız
(SLAM) ve başlangıç pozu biliniyor. Çok tepeli belirsizlik yalnızca loop closure aşamasında,
yani yanlış eşleşmede ortaya çıkıyor; bunu PF yerine arka uçta robust kernel ile ele aldık
(§8.3). PF, aynı ortamda haritası verilmiş global konumlandırma için doğal seçim olurdu.

---

## 6. Odometri ön ucu: teker, görsel ve LiDAR odometrisi

### 6.1 Teker ve atalet odometrisi

Teker ve gyro birlikte kısa vadede iyi bir göreli hareket kestirimi verir, ama hata sınırsız
birikir.

**Bizim ölçümlerimiz.**

- Yalnızca tekerle (dead reckoning) 492 m'lik rotada ATE 62.7 m, RPE %4.7 / 10 m.
- Gyro ve bias kestirimi eklenince filtre drift'i %0.24 / 10 m'ye iniyor (LiDAR göreli
  ölçümleri dahil).
- Gazebo'daki LiDAR'sız `robot_localization` EKF'si (teker + gyro): ATE 30.2 m.

Bu sayılar tek başına propriyoseptif füzyonun GNSS'siz ortamda yetmediğini gösteriyor.

### 6.2 Görsel odometri (VO)

Kameradan ardışık görüntüler arasındaki hareket kestirilir. İki ana yaklaşım vardır:

- **Öznitelik tabanlı:** Köşe ve tanımlayıcılar (ORB, SIFT) çıkarılır, eşleştirilir, RANSAC ile
  aykırılar atılır. Hareket epipolar geometri ile ya da 3D–2D PnP ile bulunur.
  Örnekler: Nistér vd., 2004; ORB-SLAM (Mur-Artal vd., 2015).
- **Doğrudan (direct):** Piksel parlaklık farkı (fotometrik hata) doğrudan minimize edilir.
  Dokusuz ama kenarlı bölgelerde daha iyidir. Örnek: DSO (Engel vd., 2018).

**Özel sorunlar:**

- **Monoküler kamerada ölçek gözlemlenemez.** Stereo, derinlik kamerası veya IMU ile
  çözülür. Görsel-atalet odometrisi bu yüzden yaygındır (MSCKF: Mourikis ve Roumeliotis, 2007;
  IMU ön integrasyonu: Forster vd., 2017).
- **Işığa duyarlılık:** Aydınlatma değişimi, hareket bulanıklığı ve dokusuz yüzeyler
  (boyalı duvar, beton) başarısızlık kaynağıdır.
- **Endüstriyel ortamda:** Tekrarlı raf görüntüleri yanlış eşleşme üretir; görsel aliasing,
  LiDAR'daki geometrik aliasing'in karşılığıdır.

Projede kamera kullanılmadı. Endüstriyel yapıda değişken aydınlatma, toz ve dokusuz yüzeyler
nedeniyle 2D LiDAR daha güvenilir bir eksteroseptif kaynak olarak seçildi. VO, LiDAR'ın
dejenere olduğu uzun düz koridorlarda tamamlayıcı olabilir (§7).

### 6.3 LiDAR odometrisi ve scan matching

İki tarama arasındaki rijit dönüşüm $T = (R, t)$, noktaları hizalayarak bulunur.

**ICP (Iterative Closest Point)** (Besl ve McKay, 1992; 2D için Lu ve Milios, 1997) iki adımı
tekrarlar:

1. Her kaynak noktası için hedefte en yakın noktayı bul (k-d ağacı ile).
2. Eşleşmeler üzerinden hatayı minimize eden dönüşümü çöz.

Hata fonksiyonunun seçimi yakınsamayı belirler:

| Varyant | Hata | Özellik |
|---|---|---|
| Point-to-point | $\sum \lVert R p_k + t - q_k\rVert^2$ | Basit; düz yüzeylerde kayma eğilimli, yavaş yakınsar |
| Point-to-line / plane (Censi, 2008) | $\sum \left(n_k^\top (R p_k + t - q_k)\right)^2$ | Yüzey normali boyunca hata; hızlı yakınsar |
| Generalized-ICP (Segal vd., 2009) | İki tarafın yerel kovaryanslarıyla Mahalanobis | Point-to-plane'in olasılıksal genellemesi |
| NDT (Biber ve Straßer, 2003) | Hücre başına Gauss dağılımlarına olabilirlik | Eşleşme aramaz; düzgün maliyet yüzeyi |
| LOAM (Zhang ve Singh, 2014) | Kenar ve düzlem öznitelikleri | 3D'de gerçek zamanlı, yüksek doğruluk |

**Bizim uygulamada** (`src/gdslam/icp.py`):

- Point-to-line ICP.
- Normaller k-en yakın komşu üzerinde PCA ile hesaplanıyor.
- Aykırı eşleşmelere karşı Huber ağırlıklandırma.
- Mesafe eşiği iterasyonlar boyunca 1.0 m'den 0.3 m'ye daralıyor.

**Kabul kriterleri:**

- Inlier oranı ≥ 0.5 ve RMSE ≤ 0.1 m.
- Daha sıkı eşik (inlier ≥ 0.6, RMSE ≤ 0.035 m ve iyi koşullanmışlık) "güvenilir" eşleşmeyi
  tanımlar (§12, madde 11).

**ICP kovaryansı.** Bir ölçümü filtreye katmak için kovaryansı gerekir. Point-to-line
problemin Jacobian'ı $J$ ve nokta gürültüsü $\sigma$ ile birinci derece yaklaşım:

$$\Sigma_{\text{ICP}} \approx \sigma^2 (J^\top J)^{-1}$$

Bu yaklaşım bilinen biçimde iyimserdir (Censi, 2007). Eşleşme yanlışlığını, normal tahmin
hatasını ve nokta korelasyonlarını yok sayar. Biz şunları yaptık:

- **Dejenere yönü ölçümden çıkardık** (Zhang vd., 2016). Bir öteleme yönündeki bilgi en güçlü
  yönün %5'inin altındaysa (koridor), o yöne çok büyük bir varyans eklenir; ICP o yönde
  filtreye hiçbir şey söylemez. İyimserliğin asıl kaynağı bu yöndü.
- Varyansa küçük bir alt sınır koyduk (1 mm, 0.01°).
- İlk sürümde kovaryansı 10 kat şişiriyorduk. Dejenere yön çıkarılıp teker kalibrasyonu
  kestirilince şişirmeye gerek kalmadı; çarpan 1 iken filtre temkinliydi (§11.6). Kalan
  temkinliliğin kaynağı ölçümler arası korelasyondu (§11.7).
- **Her keyframe'e yalnızca bir ICP ölçümü** uyguladık. Aynı keyframe'e her taramada eşleştirme
  yapmak aynı bilgiyi defalarca saymak demekti (§12, madde 2).

---

## 7. Gözlemlenebilirlik

Bir sistemde durumun bir bileşeni, ölçümler o bileşen hakkında bilgi taşıyorsa
**gözlemlenebilir**dir. Doğrusal sistemde bu, gözlemlenebilirlik matrisinin rankıyla
belirlenir:

$$\mathcal O = \begin{bmatrix} H \\ HF \\ \vdots \\ HF^{n-1} \end{bmatrix}$$

Doğrusal olmayan sistemlerde aynı fikir Lie türevleriyle genellenir.

**GNSS'siz konumlandırmada temel sonuçlar:**

1. **Mutlak poz gözlemlenemez.** Yalnızca göreli ölçümler (odometri, scan matching) varsa,
   global $(x, y, \theta)$ üç boyutlu bir *gauge özgürlüğü*dür. Tüm yörüngeyi aynı rijit
   dönüşümle kaydırmak hiçbir ölçümü değiştirmez. Sonuçları:
   - Belirsizlik zamanla sınırsız büyür.
   - Bu büyüme ancak daha önce görülmüş bir yere dönüldüğünde (loop closure) ya da bilinen
     bir harita veya işaretle sınırlanır.
   - Pose graph'ta bu özgürlük ilk düğümü sabitleyerek (*anchor*) giderilir.
2. **Gyro bias'ı gözlemlenebilir**, ama ancak başka bir sensör de açısal hızı ölçüyorsa (teker
   farkı veya ardışık LiDAR eşleşmeleri). Yalnızca gyro ile bias ve gerçek dönüş birbirinden
   ayrılamaz.
3. **Geometrik dejenerasyon.** Paralel duvarlı uzun bir koridorda scan matching yalnızca koridora
   dik konumu ve yönelimi belirler; koridor boyunca öteleme gözlemlenmez. $J^\top J$ matrisinin
   en küçük özdeğeri sıfıra yaklaşır (Zhang vd., 2016). Hesaplanan kovaryans bu yönü büyük
   gösterir, bu doğru davranıştır. Ancak:
   - Gürültülü normaller sahte bilgi üreterek bu belirsizliği küçük gösterebilir.
   - Tekrarlı yapı, bu yönde "kusursuz görünen" ama yanlış çözümler üretebilir (§12, madde 11).

**EKF tutarsızlığı ve gözlemlenebilirlik.** Huang vd. (2010), standart EKF-SLAM'in Jacobian'ları
farklı kestirimlerde değerlendirdiği için gözlemlenemeyen yön sayısının sistemdekinden *az*
göründüğünü gösterdi. Filtre olmayan bilgiyi var sanıyor ve aşırı güvenli hale geliyor. Çözüm
önerileri:

- **First-Estimates Jacobian (FEJ):** Jacobian'lar ilk kestirimlerde sabitlenir.
- **Gözlemlenebilirlik kısıtlı EKF.**

**Simülasyonda gözlem.** `errors.png` panel (d), her ICP eşleşmesinin en belirsiz ve en kesin
yöndeki standart sapmasını gösteriyor:

- Hal içinde iki yön de ~1–2 cm.
- 60–100 m arasındaki düz koridorda belirsiz yön ~10 cm'ye çıkıyor ve kesin yönden bir mertebe
  ayrışıyor.
- Sensörün kendisi değişmediği halde gözlemlenebilirlik ortamın geometrisine bağlı.

![Baseline hata analizi: (a) konum hatası, (b) filtre hatası ve 3σ zarfı, (c) NEES, (d) ICP belirsizliği](../results/baseline/errors.png)

---

## 8. Factor graph ve pose graph optimizasyonu

### 8.1 Formülasyon

SLAM'i tüm yörünge üzerinde bir **maksimum sonsal (MAP)** kestirim problemi olarak yazmak
mümkündür (Dellaert ve Kaess, 2017):

$$X^* = \arg\max_X\, p(X \mid Z) = \arg\max_X \prod_i \phi_i(X_i)$$

Her **faktör** $\phi_i$ bir ölçümü temsil eder ve yalnızca ilgili birkaç değişkene bağlıdır.
Gauss gürültü altında faktörler $\phi_i \propto \exp\left(-\tfrac12 \lVert r_i(X)\rVert^2_{\Sigma_i}\right)$
biçimindedir ve MAP, doğrusal olmayan en küçük kareler problemine dönüşür:

$$X^* = \arg\min_X \sum_i r_i(X)^\top\, \Sigma_i^{-1}\, r_i(X)$$

**Pose graph** bunun özel halidir (Grisetti vd., 2010):

- Değişkenler yalnızca keyframe pozlarıdır.
- Kenarlar göreli poz ölçümleridir: odometri kenarları ardışık keyframe'ler arasında, loop
  closure kenarları uzak keyframe'ler arasındadır.
- SE(2)'de bir kenarın hatası şöyledir:

$$e_{ij} = \mathrm{t2v}\left(Z_{ij}^{-1}\,(X_i^{-1} X_j)\right)$$

### 8.2 Çözüm

Gauss-Newton yöntemi her iterasyonda hatayı doğrusallaştırır ve normal denklemleri çözer:

$$\underbrace{J^\top \Sigma^{-1} J}_{H}\, \Delta x = -J^\top \Sigma^{-1} r$$

Levenberg-Marquardt (LM) $H$'ye bir sönüm terimi ($\lambda I$) ekleyerek kötü başlangıçlarda
kararlılık sağlar.

**Seyreklik.** $H$ seyrektir, çünkü her kenar yalnızca iki düğümü bağlar. Bu yüzden binlerce
düğümlü grafikler seyrek Cholesky ile milisaniyeler içinde çözülebilir. Endüstri
kütüphaneleri g2o (Kümmerle vd., 2011), GTSAM/iSAM2 (Kaess vd., 2012) ve Ceres'tir. iSAM2,
yeni ölçüm geldiğinde yalnızca etkilenen değişkenleri yeniden doğrusallaştırır (artımlı
smoothing).

**Marjinal kovaryans.** Çözümdeki her pozun kovaryansı $H^{-1}$'in ilgili blokudur. Bunu
"smoothed NEES" hesabında ve loop closure arama yarıçapında kullanıyoruz.

**Bizim uygulamada** (`src/gdslam/posegraph.py`):

- Seyrek LM.
- İlk düğüm $10^9$ ağırlıkla sabitleniyor.
- Yalnızca maliyeti gerçekten azaltan adımlar kabul ediliyor.
- Kenar kovaryansları EKF'nin stochastic clone kovaryansından geliyor
  ($\Sigma = J P J^\top$, `relative_pose`).
- Optimizasyon sonucu EKF'ye global düzeltme olarak geri besleniyor (`apply_correction`).

### 8.3 Robust kernel'ler

Tek bir yanlış loop closure, karesel maliyette karesi alındığı için tüm haritayı bozabilir.
Robust kernel'ler büyük hatalı kenarların etkisini sınırlar. Bunlar yeniden ağırlıklı en küçük
kareler (IRLS) ile uygulanır; $s = e^\top \Sigma^{-1} e$ kenarın $\chi^2$ hatasıdır:

| Kernel | Ağırlık $w(s)$ | Davranış |
|---|---|---|
| Huber | $1$ ($s \le k^2$), $k/\sqrt{s}$ (aksi) | Büyük hatalar doğrusal büyür; tamamen bastırmaz |
| Cauchy | $\dfrac{1}{1 + s/c^2}$ | Büyük hatalar giderek yok sayılır |
| DCS (Agarwal vd., 2013) | $\min\left(1,\ \dfrac{2\Phi}{\Phi + s}\right)^2$ | Switchable constraints'in (Sünderhauf ve Protzel, 2012) kapalı biçimi |

Bunlara alternatif olarak max-mixtures (Olson ve Agarwal, 2013) yaklaşımı da vardır.

**Bizim sonuçlarımız** (`aliasing` senaryosu):

- Görünüş tabanlı loop closure 28 eşleşme kabul etti; 18'i yanlış.
- Robust kernel olmadan smoothed ATE **56.4 m**.
- Cauchy ($c = 5$) ile **0.10 m**, yani neredeyse hiç yanlış eşleşme yokmuş gibi. Yanlış kenarların son
  ağırlığı $10^{-6}$ mertebesine indi; doğru kenarlarınki 0.98.

![Aliasing: robust kernel olmadan yanlış loop closure'lar haritayı bozuyor](../results/aliasing/trajectories.png)

Robust kernel her derde deva değildir:

- DCS'yi $\Phi = 1 \ldots 50$ aralığında denediğimizde doğru kenarları da bastırdı.
- Daha önemlisi, ön uç aşırı güvenliyse *gerçek* büyük düzeltmeler de aykırı görünür ve kernel
  bunları reddeder (§12, madde 4).

---

## 9. Filtering ve smoothing

| | Filtering | Smoothing |
|---|---|---|
| Kestirilen | $p(x_t \mid z_{1:t})$: yalnızca şimdiki durum | $p(x_{0:t} \mid z_{1:t})$: tüm yörünge |
| Geçmiş | Marjinalleştirilir (bilgi kovaryansa gömülür) | Değişken olarak tutulur |
| Doğrusallaştırma | Geçmiş noktalarda donmuş; düzeltilemez | Her iterasyonda yeniden doğrusallaştırılır |
| Loop closure | Yalnızca şimdiki pozu (ve korelasyonla haritayı) düzeltir | Tüm yörüngeyi tutarlı biçimde düzeltir |
| Maliyet | Sabit (EKF-SLAM'de haritayla $O(n^2)$, yoğun) | Seyrek; artımlı çözücülerle gerçek zamanlı |
| Gecikme | Yok | Tam smoothing gecikmeli; sabit gecikmeli (*fixed-lag*) ara çözüm |

Filtreleme, smoothing'in "geçmişi her adımda marjinalleştiren" özel halidir. Marjinalleştirme,
seyrek bilgi matrisini yoğunlaştırır ve geçmişteki doğrusallaştırma hatalarını kalıcı hale
getirir. Modern sistemlerin çoğu bu yüzden hibrittir: hızlı bir filtre veya odometri ön ucu,
keyframe'ler üzerinde smoothing yapan bir arka uç. Bizim mimarimiz de bu.

**Bizim sonuçlarımız** (`sensor_loss`: 60 s'lik LiDAR kesintisi; aynı ölçümler, seed 1):

| | Sadece filtre | SLAM (smoothed, loop closure'lı) | SLAM (smoothed, loop closure'sız) |
|---|---|---|---|
| ATE [m] | 1.13 | **0.11** | 1.70 |
| Harita precision | 0.69 | **1.00** | 0.73 |

- Loop closure'sız smoothing, filtreden daha iyi değil. Yeni bilgi olmadan geçmişi yeniden
  düzenlemek drift'i ortadan kaldırmıyor.
- Farkı yaratan, smoothing'in loop closure bilgisini **tüm yörüngeye** dağıtabilmesi.
- Online SLAM tahmini (1.10 m), smoothed olandan (0.11 m) kötü. Robot loop closure anında
  düzeltilene kadar drift ediyor; geçmiş keyframe'ler ise sonradan düzeltiliyor.
- Kesintisiz `baseline`'da fark yok: filtre 0.08 m, smoothed 0.08 m. Kalibre edilmiş teker
  ve dejenerasyona duyarlı ICP ile simülasyondaki drift yalnızca %0.1. Bu simülasyonun
  idealliğidir: kusursuz duvarlar, Gauss gürültüsü, hareket bozulması yok. Gerçek LiDAR
  odometrisinde %0.5–1 drift tipiktir ve loop closure'ın değeri orada `sensor_loss`'takine
  yakındır. İlk sürümde (ölçek kestirimi yokken) baseline filtresi 3.16 m drift ediyordu ve
  loop closure onu 0.06 m'ye indiriyordu.

![Aynı taramalarla üç harita: gerçek pozlarla, sadece filtreyle, SLAM ile](../results/sensor_loss/maps.png)

---

## 10. Loop closure ve veri eşleştirme

Loop closure, robotun daha önce bulunduğu bir yeri tanıması ve bunu bir kısıt olarak eklemesidir.
Üç aşamadan oluşur:

1. **Aday üretme (yer tanıma):**
   - *Geometrik:* Mevcut poz tahmininin yakınındaki eski keyframe'ler. Belirsizlik büyüdükçe
     arama yarıçapı da büyümelidir.
   - *Görünüş tabanlı:* Konumdan bağımsız bir imza karşılaştırılır. Örnekler: LiDAR için
     Scan Context (Kim ve Kim, 2018), kamera için bag-of-words (Gálvez-López ve Tardós, 2012).
     Drift'ten bağımsızdır, ama tekrarlı ortamda yanlış adaylar üretir.
2. **Doğrulama:**
   - Adayla ICP yapılır; inlier oranı, RMSE ve koşullanmışlık kontrol edilir.
   - Sonuç, mevcut tahminle $\chi^2$ testi ile tutarlılık açısından kontrol edilir (*gating*).
3. **Arka uçta dayanıklılık:** Robust kernel (§8.3).

**Veri eşleştirme ve perceptual aliasing.** Özdeş raf sıraları, aynı koridor kesitleri ve
simetrik odalar, farklı yerlerin sensöre aynı görünmesine yol açar. Bu yüzden bir eşleşmenin
geometrik olarak *mükemmel* olması doğru olduğunu göstermez. Düşük RMSE yalnızca "bu iki tarama
birbirine benziyor" der. "Bunlar aynı yer" demez.

**Bizim uygulamada** (`src/gdslam/loopclosure.py`):

- **Geometrik modun arama yarıçapı:**
  - 4 m'den başlıyor ve son loop closure'dan beri gidilen yolla büyüyor.
  - Büyüme oranı: drift %3.
  - Üst sınır 15 m.
- **$\chi^2$ kapısı:** Eşleşmenin önerdiği poz, EKF'nin marjinal kovaryansıyla tutarlı değilse
  reddediliyor.
- **Görünüş modu:**
  - İmza olarak menzil histogramı kullanılıyor.
  - Yönelim tahmini, dairesel kaydırmalı SSD ile yapılıyor.
  - `aliasing` senaryosunda bilerek açıldı: menzil 8 m'ye düşürüldü ve kapı kapatıldı.

**Sonuçlar:**

| Senaryo | Kabul edilen | Yanlış | Smoothed ATE |
|---|---|---|---|
| `baseline` (geometrik + kapı + Cauchy) | 26 | 1 | 0.08 m |
| `aliasing` (görünüş, kapısız, kernel yok) | 28 | 18 | 56.4 m |
| `aliasing_robust` (aynı + Cauchy) | 28 | 18 | 0.10 m |
| Gazebo `baseline` | 22 | 0 | 0.04 m |

---

## 11. Tutarlılık ve doğruluk metrikleri

İki farklı soru sorulur:

- **Doğruluk:** Tahmin gerçeğe ne kadar yakın?
- **Tutarlılık:** Kestiricinin kendi belirsizliği gerçek hatayı doğru tarif ediyor mu?

Tutarlılık güvenlik için kritiktir. Belirsizliğini küçük gösteren bir robot, yanlış bir veri
eşleşmesini kabul eder ve dar bir koridora "eminim" diyerek girer.

### 11.1 Doğruluk: ATE ve RPE

- **ATE (Absolute Trajectory Error):** Yörünge gerçek yörüngeye hizalandıktan sonra konum
  hatalarının RMS'i (Sturm vd., 2012; Zhang ve Scaramuzza, 2018). Global tutarlılığı ölçer;
  tek bir erken yönelim hatası tüm değeri domine edebilir.
- **RPE (Relative Pose Error):** Sabit mesafe (bizde 10 m) aralıklı göreli poz hatası. Yerel
  drift'i ölçer, global hatalardan etkilenmez. Odometri kalitesi için uygundur.

### 11.2 Tutarlılık: NEES ve NIS

**NEES (Normalized Estimation Error Squared):** gerçek hata $e = x - \hat x$ ve kestirilen
kovaryans $P$ ile:

$$\epsilon = e^\top P^{-1} e$$

Kestirici tutarlıysa (hata sıfır ortalamalı ve kovaryansı $P$ ise) $\epsilon \sim \chi^2_n$
olur; burada $n$ durum boyutudur (Bar-Shalom vd., 2001).

- Poz için ($n = 3$) beklenen değer 3.
- %95 iki taraflı güven bandı $[0.216,\ 9.348]$.
- Bandın üstü aşırı güven, altı aşırı temkin demektir.

**Monte Carlo ile ANEES.** $N$ bağımsız koşuda ortalama NEES $\bar\epsilon$ ise
$N \bar\epsilon \sim \chi^2_{Nn}$. Bant $N$ arttıkça daralır ve test güçlenir. Tek koşuda ise
yalnızca bantta kalan zaman oranına bakılabilir.

**NIS (Normalized Innovation Squared):** aynı fikir, gerçek durum bilinmeden inovasyon
üzerinden uygulanır: $y^\top S^{-1} y \sim \chi^2_m$. Gerçek robotta kullanılabilen tek
tutarlılık testidir. Bizde gating ve adaptif kovaryans şişirmenin temeli budur.

### 11.3 Harita kalitesi

Occupancy grid haritası (log-odds, Elfes, 1989) iki referansla karşılaştırılıyor:

- **Gerçek duvar rasterı:** Duvarları 0.2 m toleransla eşleşen işgal hücrelerinin oranı
  (precision) ve bulunan duvarların oranı (recall).
- **Gerçek pozlarla aynı taramalardan kurulan referans harita:** Sensör gürültüsünü
  kestirim hatasından ayırır.

### 11.4 Sonuçlar

Tek koşu (seed 1), son kestirici:

| Senaryo | Sadece filtre ATE | SLAM smoothed ATE | Filtre NEES ort. | Bantta % | Yorum |
|---|---|---|---|---|---|
| `baseline` | 0.08 m | 0.08 m | 0.93 | 78 | Hafif temkinli (§11.7) |
| `sensor_loss` | 1.13 m | 0.11 m | 1.28 | 85 | Kesintide de tutarlı |
| `degraded` | 1.11 m | 4.45 m | 23.3 | 38 | Kayma ve tozda aşırı güven |
| Gazebo `baseline` | 0.30 m | 0.04 m | 2.9 | 78 | Tutarlı |
| Gazebo `sensor_loss` | 0.68 m | 0.05 m | 5.1 | 90 | |
| Gazebo `degraded` | 3.00 m | 2.31 m | 62.0 | 33 | |

İlk sürüm kestiricinin (ölçek kestirimi yok) sonuçları karşılaştırma için:

| Senaryo | Sadece filtre ATE | SLAM smoothed ATE | Filtre NEES ort. | Bantta % |
|---|---|---|---|---|
| `baseline` | 3.16 m | 0.06 m | 4.8 | 98 |
| `sensor_loss` | 7.71 m | 4.16 m | 14.2 | 62 |
| `degraded` | 5.50 m | 0.79 m | 15.2 | 40 |
| Gazebo `baseline` | 4.21 m | 0.03 m | 7.0 | 67 |


İki yan not:

- Smoothed NEES'in **ortalaması** birkaç uç değer yüzünden yanıltıcı olabilir. Baseline'da
  ortalama 16.3 iken noktaların %96'sı bant içinde. Bu yüzden bantta kalma oranı ve medyan
  birlikte raporlanmalı.
- Doğruluk ile tutarlılık bağımsızdır. Gazebo `sensor_loss`'ta filtre Python'dakinden daha
  doğru (0.68'e karşı 1.13 m) ama daha az tutarlı (NEES 5.1'e karşı 1.3).

### 11.5 Monte Carlo testi: tek koşu neyi gizliyor?

Tek koşuda NEES'in %95 bandı $[0.22,\ 9.35]$ çok geniştir. Filtre belirsizliğini *3 kat*
küçük gösterse bile NEES ~9 olur ve test geçer. $N = 20$ bağımsız koşunun ortalamasında bant
$[2.02,\ 4.16]$'ya daralır. Testi `simulation/monte_carlo.py` çalıştırır; sonuçlar
`results/monte_carlo/` altındadır.

Aşağıdaki sonuçlar **ilk sürüm kestiriciye** aittir: teker ölçek hatası durumda değil, teker
ölçümüne eklenen beyaz gürültüyle ($\sigma_v = 0.01$ m/s, $\sigma_\omega = 0.05$ rad/s)
"örtülüyor". İki deney yapıldı:

- **Aynı robot:** Teker ölçek hataları (0.998 / 1.003) ve başlangıç gyro bias'ı her koşuda
  aynı, yalnızca gürültü değişiyor. Soru: "Filtre *bu* robot için tutarlı mı?"
- **Farklı robotlar** (`--randomize-systematic`): Her koşu kendi teker ölçek hatasını
  ($\sigma = 0.002$) ve başlangıç bias'ını filtrenin kendi önselinden ($\sigma = 0.02$ rad/s)
  çekiyor. Soru: "Filtre bir robot *popülasyonu* üzerinde tutarlı mı?"

| Deney (20 koşu) | Tek koşu NEES bantta | ANEES bantta | ANEES üstünde | ANEES altında | Filtre ATE | SLAM smoothed ATE |
|---|---|---|---|---|---|---|
| `baseline`, aynı robot | %94 | %25 | %56 | %20 | 3.15 ± 0.15 m | 0.11 ± 0.05 m |
| `baseline`, farklı robotlar | %78 | %45 | %7 | %48 | 1.66 ± 1.01 m | 0.15 ± 0.08 m |
| `sensor_loss`, aynı robot | %61 | %28 | %53 | %20 | 8.13 ± 1.08 m | 5.77 ± 2.47 m |
| `degraded`, aynı robot | %39 | %19 | %69 | %12 | 6.69 ± 1.60 m | 3.76 ± 1.65 m |


**Yorum:**

1. **Tek koşu testi yanıltıcıydı.** Baseline'da tek tek koşulara bakınca NEES zamanın %94'ünde
   bantta. Ortalama ise rota boyunca 0.3'ten 10'a tırmanıyor ve ikinci yarıda sürekli bandın
   üstünde.
2. **Aynı robotta filtre giderek aşırı güvenli.** Teker ölçek hatası *sabit* bir bias'tır;
   etkisi her adımda aynı yönde birikir, yani hata yolla *doğrusal* büyür. Filtre ise bunu ek
   beyaz gürültü olarak modelliyor; beyaz gürültünün etkisi yolun *karekökü* ile büyür. Kısa
   vadede ek varyans hatayı kapsıyor, uzun vadede kapsayamıyor.
3. **Farklı robotlar üzerinde ise filtre çoğunlukla aşırı temkinli.** ANEES zamanın %48'inde
   bandın altında. Aynı ek varyans, ölçek hatası küçük olan robotlar için gereğinden büyük.
   İlk dönüşteki (t ≈ 50 s) tepe ise bias'ı büyük çekilmiş robotlarda bias henüz
   yakınsamadan dönüşe girilmesinden geliyor.
4. **Sonuç: sistematik bir hatayı beyaz gürültüyle "örtmek" hem bu robot için hem de
   popülasyon için aynı anda tutarlı olamaz.** Doğru çözüm, teker ölçek faktörlerini durum
   vektörüne ekleyip kestirmektir; gyro bias'ı için yaptığımız gibi (§13).
5. **Doğruluk sonuçları sağlam.** Baseline'da tek seed'in verdiği 0.06 m smoothed ATE iyimser
   bir örnekti; 20 koşuda 0.11 ± 0.05 m, en kötü 0.22 m. 20 koşunun 8'inde birer yanlış loop
   closure kabul edildi, ama hiçbirinde harita bozulmadı.
6. **Arıza senaryolarında aşırı güven baskın.** `degraded`'da ANEES zamanın %69'unda bandın
   üstünde. 20 koşunun 19'unda en az bir yanlış loop closure var; smoothed ATE 3.8 ± 1.7 m.
   Tek seed'in 0.79 m'si şanslı bir koşuydu.

### 11.6 Düzeltme: teker ölçeğini kestirmek

§11.5'in önerisi uygulandı: $s_l, s_r$ duruma eklendi (§4.2). Kalibrasyon artık kestirildiği
için teker ölçümüne eklenen ek varyans $\sigma_v = 0.003$ m/s, $\sigma_\omega = 0.01$ rad/s'ye
(kayma, teker açıklığı) indirildi. Aynı adımda iki değişiklik daha yapıldı:

- ICP'nin dejenere yönü ölçümden çıkarıldı ve 10 katlık şişirme kaldırıldı (§7).
- Başlangıç pozunun belirsizliği 1 mm ve 0.006°'ye indirildi. Harita çerçevesini başlangıç pozu
  tanımlar (*gauge*). Gerçek hata o noktada sıfırken filtrenin 1 cm ve 0.3° belirsizlik
  taşıması NEES'i yapay olarak düşürüyordu.

Kestirim yakınsıyor: Seed 1'de gerçek ölçekler 0.998 / 1.003, kestirim 0.9979 / 1.0028 ± 0.0003.
Testler (`tests/test_core.py`) ölçüm Jacobian'ını sonlu farkla, ölçeklerin 120 s'de ±0.002
içine yakınsadığını da kontrol ediyor.

| Deney (20 koşu) | Tek koşu NEES bantta | ANEES bantta | ANEES altında | Filtre ATE | SLAM smoothed ATE |
|---|---|---|---|---|---|
| `baseline`, aynı robot | %83 | %0 | %100 | 0.14 ± 0.06 m | 0.05 ± 0.03 m |
| `baseline`, farklı robotlar | %83 | %0 | %100 | 0.14 ± 0.06 m | 0.08 ± 0.05 m |
| `sensor_loss`, aynı robot | %88 | %0 | %100 | 0.86 ± 0.48 m | 0.08 ± 0.04 m |
| `degraded`, aynı robot | %35 | %1 | %36 (%63 üstünde) | 2.85 ± 1.77 m | 2.14 ± 1.40 m |

![Son kestirici, aynı robot, 20 koşu: ANEES tüm rota boyunca bandın altında; filtre temkinli](../results/monte_carlo/baseline/anees.png)

**Yorum:**

1. **Doğruluk 20 kat arttı.** Baseline filtre ATE'si 3.15'ten 0.14 m'ye, `sensor_loss`
   smoothed ATE'si 5.8'den 0.08 m'ye indi. Drift'in büyük kısmı kalibrasyon hatasıymış.
2. **Aynı robot ile farklı robotlar artık aynı sonucu veriyor** (ANEES 0.60 ve 0.59). Sistematik
   hata kestirildiği için robotun kendi kalibrasyonu sonucu etkilemiyor; §11.5'teki ikilem
   ortadan kalktı.
3. **Aşırı güven kayboldu, filtre artık temkinli.** ANEES 0.6 civarında sabit: filtre
   belirsizliğini yaklaşık $3/0.6 = 5$ kat (std'de ~2.2 kat) büyük gösteriyor. Ek varyanslar
   ve süreç gürültüsü sıfırlansa bile bu değişmedi; yani sebep ayar değil yapı. Olası sebep
   ardışık ICP ölçümlerinin korelasyonu: keyframe $k$'nın tarama gürültüsü $(k-1, k)$ ve
   $(k, k+1)$ eşleşmelerine ters işaretle girer. Toplamda bu hatalar birbirini götürür
   (*telescoping*), oysa filtre onları bağımsız sayıp varyanslarını toplar. Bu hipotez
   §11.7'de doğrulandı ve giderildi.
4. **Temkinli olmak, aşırı güvenli olmaktan daha az tehlikeli.** Kapı ve robust kernel'ler
   doğru ölçümleri reddetmez, sadece biraz daha az bilgi çıkarılır.
5. **`degraded` hâlâ aşırı güvenli.** Teker kayması ve toz modelde yok; bunlar kalibrasyonla
   değil, ancak ölçüm reddi ya da kayma tespitiyle çözülebilir. Tekerlere $\chi^2$ kapısı
   koymayı denedik: kayma anında doğru teker ölçümlerini de reddetti, ATE 1.1 → 4.4 m'ye
   kötüleşti.

### 11.7 Korelasyonlu ölçümler: temkinliliğin kaynağı

Hipotezi test etmek için her ICP ölçümünün *gerçek* hatası, ground truth keyframe pozlarıyla
hesaplandı (3 seed, ~490 eşleşme/koşu):

- **Tek tek ölçümler tutarlı.** Eşleşme başına NEES ortalaması 2.73 (beklenen 3). ICP
  kovaryansı doğru.
- **Ardışık ölçümler korelasyonlu.** Dejenere olmayan eşleşmelerde hata korelasyonu bir adım
  arayla x, y, θ için −0.36 / −0.38 / −0.37; iki adım arayla ~0 (−0.10…+0.08).

Bu tam olarak bir MA(1) süreci:

$$e_k = w_k + \vartheta\, w_{k-1}, \qquad \rho_1 = \frac{\vartheta}{1 + \vartheta^2} = -0.38
\quad\Rightarrow\quad \vartheta = -0.46$$

Fiziksel anlamı: keyframe $k$'nın taraması bir eşleşmede kaynak, bir sonrakinde hedef. Gürültüsü
iki ölçüme ters işaretle girer ve toplamda birbirini götürür. Bağımsız saydığımızda filtre bu
hataların varyansını toplar; oysa toplamın gerçek varyansı $(1 + 2\rho_1) \approx 0.24$ kat
daha küçüktür.

**Çözüm: renkli ölçüm gürültüsünü durumda tutmak** (Bryson ve Henrikson, 1968). Önceki ölçümün
gürültüsü $w_{k-1}$ durumda tutulur ($n$). Her ICP güncellemesinde:

1. Durum yeni gürültü $w_k \sim \mathcal N(0, R_w)$ ile genişletilir,
   $R_w = R / (1 + \vartheta^2)$. Böylece $e_k$'nın marjinal varyansı yine $R$ olur.
2. Ölçüm modeli $z = h(x) + \vartheta\, n + w_k$ olur.
3. Güncellemeden sonra $w_k$, $n$'nin yerine geçer; eski $n$ marjinalleştirilir.

Bir eşleşme yapılamaz ya da reddedilirse $n$ sıfırlanır (ilişkilendirilecek bir önceki ölçüm
yok). ICP kovaryansının dejenere yönden gelen kısmı tarama gürültüsü değildir, bu yüzden
bağımsız kabul edilir.

| Deney (20 koşu) | Tek koşu NEES bantta | ANEES ort. | Bantta | Üstünde | Altında | Filtre ATE |
|---|---|---|---|---|---|---|
| `baseline`, aynı robot | %97 | 1.98 | %38 | %0 | %62 | 0.14 ± 0.06 m |
| `baseline`, farklı robotlar | %97 | 1.99 | %37 | %0 | %63 | 0.14 ± 0.06 m |
| `sensor_loss`, aynı robot | %97 | 1.92 | %33 | %0 | %67 | 0.86 ± 0.49 m |
| `degraded`, aynı robot | %37 | 53.9 | %9 | %64 | %27 | 2.86 ± 1.76 m |

- ANEES 0.6'dan **1.98'e** çıktı (beklenen 3). Bant alt sınırının (2.02) hemen altında; filtre
  artık yalnızca hafif temkinli (std'de ~%20).
- Doğruluk değişmedi; değişen yalnızca filtrenin kendi hatası hakkındaki bilgisi.
- **`degraded`'da aşırı güven arttı** (ANEES 36 → 54). Korelasyonu modellemek gereksiz
  varyansı kaldırdı. Modelde olmayan kayma artık hiçbir "emniyet payıyla" örtülmüyor. Doğru
  bir model, modelin dışındaki hatalara karşı daha savunmasızdır.

### 11.8 EKF, UKF ve PF karşılaştırması

Üç filtre aynı durumu, gürültü modelini ve ölçümleri kullanıyor (`estimator.ekf.filter`).
Aynı 20 seed, aynı arka uç. Komut: `monte_carlo.py ... --filter ukf|pf`, figür:
`plot_filters.py`.

| Senaryo | Filtre | ANEES ort. (medyan) | Bantta / üstünde / altında | Filtre ATE | SLAM smoothed ATE | Süre / koşu |
|---|---|---|---|---|---|---|
| `baseline` | EKF | 1.98 (1.95) | %38 / %0 / %62 | 0.14 ± 0.06 m | 0.05 ± 0.03 m | 26 s |
| `baseline` | UKF | 1.98 (1.95) | %37 / %0 / %63 | 0.14 ± 0.06 m | 0.05 ± 0.03 m | 34 s |
| `baseline` | PF (2000) | 62.9 (23.9) | %8 / %89 / %3 | 0.36 ± 0.23 m | 0.05 ± 0.03 m | 40 s |
| `sensor_loss` | EKF | 1.92 (1.93) | %33 / %0 / %67 | 0.86 ± 0.49 m | 0.07 ± 0.04 m | 21 s |
| `sensor_loss` | UKF | 5.21 (2.05) | %23 / %30 / %48 | 1.12 ± 0.74 m | 0.08 ± 0.04 m | 29 s |
| `sensor_loss` | PF (2000) | 38.2 (28.4) | %8 / %89 / %3 | 1.35 ± 0.59 m | 0.20 ± 0.16 m | 34 s |

![EKF, UKF ve PF: sensor_loss'ta tutarlılık (solda) ve doğruluk (sağda)](../results/monte_carlo/filters_sensor_loss.png)

**Yorum:**

1. **Nominal koşulda UKF = EKF.** Ölçüm ve hareket modelleri ilgili belirsizlik ölçeğinde
   neredeyse doğrusal. UKF %30 daha yavaş, karşılığında hiçbir şey vermiyor.
2. **Uzun kesintiden sonra UKF daha kötü** (beklentinin tersine). ANEES, LiDAR'ın döndüğü
   t = 290 s'de bandın üstüne sıçrıyor. Olası sebep sigma noktalarının yayılımı: 17 boyutlu
   artırılmış durumda simetrik küme noktaları $\pm\sqrt{17}\,\sigma \approx \pm 4\sigma$'ya
   koyar. Yönelim belirsizliği büyüyünce bu noktalar dağılımın kuyruklarını, dördüncü
   momentini yanlış temsil edecek kadar uzaktan örnekler. Daha küçük $\alpha$'lı ölçekli UT
   (Wan ve van der Merwe, 2000) bunu azaltabilir. Ders: UKF'nin "daha tutarlı" olduğu genel
   kabulü, parametre seçimine bağlıdır.
3. **PF hem daha az doğru hem aşırı güvenli.**
   - ICP olabilirliği bulutun genişliğinden çok dar. Çekirdek yumuşatması ağırlık çöküşünü
     önlüyor ama tahmini bulanıklaştırıyor; filtre ATE'si EKF'nin 2.5 katı.
   - Her yeniden örnekleme çeşitliliği azaltıyor; bulut gerçek belirsizlikten dar kalıyor.
   - Gyro bias sıçramasında (t = 150 s) bias parçacıkları yeni değeri kapsamıyor; ANEES
     sıçrıyor ve bir daha toparlanamıyor.
   - Teorinin öngördüğü gibi (§5): ~11 boyutlu, tek tepeli ve sürekli bir durum için
     Kalman ailesi hem daha doğru hem daha ucuz.
4. **Arka uç farkı kapatıyor.** Smoothed ATE üç filtrede de neredeyse aynı. Pose graph, ön ucun
   tutarsızlığını büyük ölçüde telafi ediyor; yalnızca PF'nin kesinti sonrası zayıf ön ucu
   (0.20 m) fark ediliyor.

---

## 12. Füzyon neden başarısız olur?

Füzyon teorisi "her ölçüm doğru modellenmişse ekledikçe tahmin iyileşir" der. Pratikte füzyon
en çok modelin yanlış olduğu yerde başarısız olur. Aşağıdaki maddelerin her biri bu projede
**karşılaştığımız** ve ölçtüğümüz bir hatadır. 1–6 Python simülatöründe, 7–11 Gazebo'ya geçişte
ortaya çıktı. 12. madde Monte Carlo testiyle bulundu.

1. **Zaman sırası hatası (tek adımlık hız gecikmesi).**
   - Belirti: Poz bir önceki adımın açısal hızıyla ilerletildiğinde her dönüşün başında ve
     sonunda $\omega\,\Delta t$ kadar hata oluşuyordu. Kovaryans bunu bilmediği için graf kenar
     $\chi^2$ ortalaması 151'e çıktı (beklenen 3).
   - Çözüm: Ölçüm-sonra-ilerlet sırası. Sonrasında 1.9.
   - Ders: Modelin *matematiksel* doğruluğu kadar ölçümlerin *hangi aralığı* tarif ettiği de
     önemli.
2. **Korelasyonlu ölçümleri bağımsız saymak.**
   - Belirti: Her taramayı aynı keyframe'e eşleştirip ayrı ayrı güncellemek, aynı bilgiyi on
     kez saymaktı; filtre aşırı güvenli hale geldi.
   - Genel ilke: Kalman filtresi ölçüm hatalarının *zamanda bağımsız* olduğunu varsayar.
     Bağımlı ölçümler ya birleştirilmeli ya da bilgisi bölünmeli (covariance intersection
     gibi yöntemler).
3. **Modellenmemiş sistematik hata.**
   - Belirti: Teker yarıçapı hatası tekerin $\omega$ ölçümünü sistematik saptırıyor. Filtre bu
     farkı gyro bias'ına yükleyerek bias kestirimini bozuyordu.
   - Çözüm: Teker ölçümüne ek varyans ekleyerek "bu sensörün sistematik hatası var" demek.
4. **Robust kernel ile tutarsız ön ucun çatışması.**
   - Belirti: Ön uç aşırı güvenliyse, uzun bir kesintiden sonra gelen *doğru* ama büyük loop
     closure düzeltmesi $\chi^2$ açısından aykırı görünür ve kernel bunu reddeder.
   - Ders: Arka ucun dayanıklılığı, ön ucun tutarlılığına bağlıdır.
5. **Adaptif filtrenin riski.**
   - Belirti: Kovaryansı NIS'e göre çarpımsal büyütmek, tozlu bölgede filtreyi ıraksattı
     (hata 252 m).
   - Neden: Kötü ölçüm ile kötü model birbirinden ayırt edilemiyordu.
   - Çözüm: Şişirmeyi toplamsal yapmak ve yalnızca yüksek kaliteli eşleşmelere izin vermek.
6. **Dejenere geometride sahte kesinlik.**
   - Belirti: Gürültülü yüzey normalleri koridor ekseninde var olmayan bilgi üretiyor; ICP
     kovaryansı ideal durumdakinden küçük çıkıyor (§7).
7. **Sensör robotun kendisini görüyor.**
   - Belirti: Gazebo'da hareket halindeyken arka sektördeki ışınların bir kısmı 0.2–0.4 m'de
     robot gövdesine çarpıyordu. Bu noktalar robotla birlikte hareket ettiği için ICP'yi
     "hareket yok" yönüne çekti: kabul oranı %57, filtre ATE 12–15 m.
   - Çözüm: Gerçek sürücülerde de bulunan bir self-filter (0.45 m altını at).
8. **Zaman damgası hizalaması.**
   - Belirti: Tarama 10 Hz, teker 20 Hz geliyor. Kestirici tekerle ilerledikten sonra taramayı
     işlediğinde, tarama 0.05–0.1 s sonraki pozla eşleşiyordu. 1 rad/s'lik dönüşte bu, ICP
     kenarı başına 3–6° demek.
   - Çözüm: Teker aralığını tarama anında bölmek. SLAM ATE 4.9 m'den 1.8 m'ye indi.
9. **Simülasyon/donanım zamanlaması.**
   - Belirti: Gazebo'yu gerçek zamanın 3 katı hızda koşturmak sensör thread'iyle fizik arasında
     kaymaya yol açtı. Dönüş başına yaw hatası 0.23°'den 1.12°'ye, smoothed NEES 2.4'ten
     154'e çıktı.
   - Ders: Gerçek robotta da sensörlerin zaman damgası kalitesi (donanım tetikleme, PTP saat
     senkronu) füzyonun ön koşuludur.
10. **Fiziksel varsayımların bozulması.**
    - Belirti: Pasif tekerlekler yükü taşıyınca tahrik tekerleri kaydı ve robot 11 s boyunca
      tekerleri dönerken yerinde kaldı.
    - Ders: Teker odometrisi, "teker zemine yapışık" varsayımı bozulduğunda yalnızca gürültülü
      değil, tamamen yanlış olur.
11. **Kusursuz görünen yanlış eşleşme.**
    - Belirti: Arızasız bir anda ICP, özdeş raf sıraları boyunca 1.2 m kaydı. Bütün kalite
      testlerini geçti; filtre büyük NIS'i model hatası sanıp kabul etti. Tehlike yalnızca
      ICP kovaryansının en zayıf yönündeydi: std 0.13 m, en iyi yönde 0.011 m.
    - İlk denenen çözüm ("iki ardışık ihlal görmeden adapte olma") gerçek gyro arızalarında
      tepkiyi geciktirdi ve `sensor_loss` ATE'sini 4.2'den 8.0 m'ye kötüleştirdi.
    - Kalıcı çözüm: Adaptasyon hakkını yalnızca *iyi koşullanmış* eşleşmelere tanımak.
12. **Sistematik hatayı beyaz gürültü saymak.**
    - Belirti: Madde 3'teki "ek varyans" çözümü tek koşuda tutarlı görünüyordu (%94 bantta).
      20 koşuluk Monte Carlo, aynı robot için filtrenin rota sonunda ~3 kat aşırı güvenli
      olduğunu gösterdi (ANEES 10, bant üst sınırı 4.16). Farklı robotlar üzerinde ise
      çoğunlukla aşırı temkinliydi.
    - Ders: Sabit bir bias'ın etkisi zamanla doğrusal, beyaz gürültününki karekökle büyür.
      Hiçbir sabit ek varyans ikisini birden karşılayamaz; bias durum olarak kestirilmeli.
    - Daha genel ders: Tek koşuluk NEES testi zayıftır. Tutarlılık iddiası Monte Carlo
      gerektirir.
    - Uygulanan çözüm: Teker ölçek faktörlerini durum olarak kestirmek. Filtre ATE'si 3.15'ten
      0.14 m'ye indi ve aşırı güven kayboldu (§11.6).
13. **Ölçümler tek tek tutarlı, toplamda değil.**
    - Belirti: Ölçekler kestirilince filtre ~5 kat temkinli çıktı. Ek varyansları ve süreç
      gürültüsünü sıfırlamak bunu değiştirmedi.
    - Teşhis: Her ICP ölçümü tek başına tutarlıydı (NEES 2.7). Ama ardışık ölçümlerin
      hataları −0.38 korelasyonluydu.
    - Ders: Madde 2'nin ayna görüntüsü. Bağımsız sayılan korelasyonlu ölçümler, korelasyon
      pozitifse aşırı güven, negatifse aşırı temkin üretir.
    - Çözüm: Önceki ölçümün gürültüsünü durumda tutmak (§11.7). ANEES 0.6 → 2.0.

**Ortak tema.** Maddelerin çoğu "gürültü" değil, *modelin dünyaya uymaması*dır: yanlış zaman,
yanlış bağımsızlık varsayımı, modellenmemiş bias, yanlış eşleşme. Bunların hepsini ortaya
çıkaran ortak araç tutarlılık testleriydi (NEES, NIS, kenar $\chi^2$). Doğruluk metrikleri
(ATE) bir sorun olduğunu söyler; tutarlılık metrikleri sorunun *nerede* olduğunu gösterir.

**Kısmi sensör kaybı** (`sensor_loss`) bu dersleri birleştirir. Zaman çizelgesi:

- t = 150 s: gyro bias'ı ani sıçrama yapıyor.
- 230–290 s: LiDAR tamamen kesiliyor.
- 330–360 s: gyro düşüyor.

Gözlenenler:

- LiDAR kesintisinde yalnızca teker ve gyro kalıyor. Hata büyüyor: Python koşusunda filtre
  ATE'si kesintisiz baseline'da 0.08, burada 1.13 m.
- Filtrenin belirsizliği de büyüyor, ama gerçek hata kadar değil; NEES bandın üstüne çıkıyor.
- LiDAR döndüğünde NIS tabanlı adaptasyon bias'ı yeniden yakınsatıyor. Python koşusunda
  koşu sonu kestirimi 0.0283, gerçek değer 0.0281 rad/s.
- Loop closure'lar haritayı tamamen onarıyor (precision 0.69 → 1.00); Gazebo'da da 1.00.

![Kısmi sensör kaybı: durum şeridi kesintileri, NEES ise tutarlılığın nerede bozulduğunu gösteriyor](../results/sensor_loss/errors.png)

---

## 13. Sonuç ve açık konular

**Bulgular:**

- GNSS'siz bir ortamda **yalnızca propriyoseptif füzyon yetmez**. Doğru modellenmiş bir EKF
  bile mutlak pozu gözlemleyemez ve hata sınırsız büyür: teker odometrisi 63 m,
  robot_localization 30 m.
- **Kalibrasyonu kestirmek en büyük kazancı verdi.** Teker ölçek faktörleri duruma eklenince
  scan matching'li filtrenin drift'i 3.2 m'den 0.14 m'ye indi (20 koşu). Gazebo'da modelde
  kalibrasyon hatası olmamasına rağmen filtre etkin yarıçapları %0.2–0.3 farklı kestirdi ve
  filtre ATE'si 4.2'den 0.30 m'ye indi.
- Loop closure ve smoothing drift'i sınırlar. 60 s'lik LiDAR kesintisinden sonra smoothed ATE
  0.08 ± 0.04 m (20 koşu); loop closure'sız 1.6 m.
- Sistemin değeri yalnızca doğruluğunda değil, **kendi belirsizliğini doğru bilmesinde**dir.
  Bu yüzden tutarlılık metrikleri raporlamanın merkezinde olmalıdır.
  Monte Carlo testi bunun tek koşuyla ölçülemeyeceğini gösterdi: tek koşuda tutarlı görünen
  ilk sürüm filtre, 20 koşunun ortalamasında rota sonunda ~3 kat aşırı güvenliydi (§11.5).
  Sebep kestirilmeyen bir sistematik hataydı; düzeltilince filtre temkinli tarafa geçti
  (§11.6). Bunun sebebi de ölçümler arası korelasyondu; modellenince ANEES 2.0'a geldi (§11.7).
- **Yöntem seçimi, modelden daha az önemli.** Aynı modelle EKF ve UKF nominal koşulda aynı
  sonucu verdi; PF daha kötüydü (§11.8). Doğruluğu ve tutarlılığı asıl değiştiren
  kalibrasyon ve korelasyon modellemesiydi.
- Son sürümde online tahminimiz hazır `slam_toolbox`'tan daha iyi (0.17'ye karşı 0.57 m;
  ilk sürümde 2.19'a karşı 0.66 m). slam_toolbox bir belirsizlik tahmini vermediği için
  tutarlılığı ölçülemiyor.

**Açık konular:**

1. **UKF'nin kesinti sonrası tutarsızlığı:** Ölçekli UT ($\alpha < 1$) ya da yalnızca
   doğrusal olmayan alt durum üzerinde sigma noktaları ile tekrar denemek (§11.8).
2. **PF'yi doğru probleme uygulamak:** Haritası verilmiş global konumlandırma ve kaçırılmış
   robot senaryosu; özdeş raf sıraları burada gerçekten çok tepeli bir dağılım üretir.
3. **Scan-to-map eşleştirme:** Ön uca yerel alt harita eklemek. Ardışık ölçüm korelasyonunu da
   doğal olarak azaltır.
4. **FEJ / gözlemlenebilirlik kısıtlı EKF:** Kesinti sonrası aşırı güvenin bir kısmı
   doğrusallaştırma kaynaklı olabilir.
5. **Kayma tespiti:** `degraded`'daki aşırı güvenin kaynağı. Teker ile gyro/ICP arasındaki
   tutarsızlıktan kaymayı tespit edip o aralıkta teker ölçümünü bırakmak. Basit bir
   $\chi^2$ kapısı yetmedi (§11.6).

---

## 14. Kaynakça

- Agarwal, P., Tipaldi, G. D., Spinello, L., Stachniss, C., Burgard, W. (2013). Robust map
  optimization using dynamic covariance scaling. *IEEE ICRA*.
- Bar-Shalom, Y., Li, X. R., Kirubarajan, T. (2001). *Estimation with Applications to Tracking
  and Navigation*. Wiley.
- Barfoot, T. D. (2017). *State Estimation for Robotics*. Cambridge University Press.
- Besl, P. J., McKay, N. D. (1992). A method for registration of 3-D shapes. *IEEE TPAMI*, 14(2).
- Biber, P., Straßer, W. (2003). The normal distributions transform: A new approach to laser scan
  matching. *IEEE/RSJ IROS*.
- Borenstein, J., Feng, L. (1996). Measurement and correction of systematic odometry errors in
  mobile robots. *IEEE Transactions on Robotics and Automation*, 12(6).
- Bryson, A. E., Henrikson, L. J. (1968). Estimation using sampled data containing sequentially
  correlated noise. *Journal of Spacecraft and Rockets*, 5(6).
- Cadena, C. vd. (2016). Past, present, and future of simultaneous localization and mapping:
  Toward the robust-perception age. *IEEE Transactions on Robotics*, 32(6).
- Censi, A. (2007). An accurate closed-form estimate of ICP's covariance. *IEEE ICRA*.
- Censi, A. (2008). An ICP variant using a point-to-line metric. *IEEE ICRA*.
- Dellaert, F., Fox, D., Burgard, W., Thrun, S. (1999). Monte Carlo localization for mobile robots.
  *IEEE ICRA*.
- Dellaert, F., Kaess, M. (2017). Factor graphs for robot perception. *Foundations and Trends in
  Robotics*, 6(1–2).
- Elfes, A. (1989). Using occupancy grids for mobile robot perception and navigation.
  *Computer*, 22(6).
- Engel, J., Koltun, V., Cremers, D. (2018). Direct sparse odometry. *IEEE TPAMI*, 40(3).
- Forster, C., Carlone, L., Dellaert, F., Scaramuzza, D. (2017). On-manifold preintegration for
  real-time visual-inertial odometry. *IEEE Transactions on Robotics*, 33(1).
- Gordon, N. J., Salmond, D. J., Smith, A. F. M. (1993). Novel approach to nonlinear/non-Gaussian
  Bayesian state estimation. *IEE Proceedings F*, 140(2).
- Grisetti, G., Kümmerle, R., Stachniss, C., Burgard, W. (2010). A tutorial on graph-based SLAM.
  *IEEE Intelligent Transportation Systems Magazine*, 2(4).
- Gálvez-López, D., Tardós, J. D. (2012). Bags of binary words for fast place recognition in image
  sequences. *IEEE Transactions on Robotics*, 28(5).
- Huang, G. P., Mourikis, A. I., Roumeliotis, S. I. (2010). Observability-based rules for designing
  consistent EKF SLAM estimators. *International Journal of Robotics Research*, 29(5).
- Julier, S. J., Uhlmann, J. K. (2004). Unscented filtering and nonlinear estimation.
  *Proceedings of the IEEE*, 92(3).
- Kaess, M., Johannsson, H., Roberts, R., Ila, V., Leonard, J. J., Dellaert, F. (2012). iSAM2:
  Incremental smoothing and mapping using the Bayes tree. *IJRR*, 31(2).
- Kim, G., Kim, A. (2018). Scan Context: Egocentric spatial descriptor for place recognition within
  3D point cloud map. *IEEE/RSJ IROS*.
- Kümmerle, R., Grisetti, G., Strasdat, H., Konolige, K., Burgard, W. (2011). g2o: A general
  framework for graph optimization. *IEEE ICRA*.
- Liu, J., West, M. (2001). Combined parameter and state estimation in simulation-based
  filtering. *Sequential Monte Carlo Methods in Practice*, Springer.
- Lu, F., Milios, E. (1997). Globally consistent range scan alignment for environment mapping.
  *Autonomous Robots*, 4.
- Macenski, S., Jambrecic, I. (2021). SLAM Toolbox: SLAM for the dynamic world. *Journal of Open
  Source Software*, 6(61).
- Montemerlo, M., Thrun, S., Koller, D., Wegbreit, B. (2002). FastSLAM: A factored solution to the
  simultaneous localization and mapping problem. *AAAI*.
- Moore, T., Stouch, D. (2014). A generalized extended Kalman filter implementation for the Robot
  Operating System. *Intelligent Autonomous Systems 13 (IAS-13)*.
- Mourikis, A. I., Roumeliotis, S. I. (2007). A multi-state constraint Kalman filter for
  vision-aided inertial navigation. *IEEE ICRA*.
- Mur-Artal, R., Montiel, J. M. M., Tardós, J. D. (2015). ORB-SLAM: A versatile and accurate
  monocular SLAM system. *IEEE Transactions on Robotics*, 31(5).
- Musso, C., Oudjane, N., Le Gland, F. (2001). Improving regularised particle filters.
  *Sequential Monte Carlo Methods in Practice*, Springer.
- Nistér, D., Naroditsky, O., Bergen, J. (2004). Visual odometry. *IEEE CVPR*.
- Olson, E., Agarwal, P. (2013). Inference on networks of mixtures for robust robot mapping.
  *IJRR*, 32(7).
- Roumeliotis, S. I., Burdick, J. W. (2002). Stochastic cloning: A generalized framework for
  processing relative state measurements. *IEEE ICRA*.
- Segal, A., Haehnel, D., Thrun, S. (2009). Generalized-ICP. *Robotics: Science and Systems*.
- Sturm, J., Engelhard, N., Endres, F., Burgard, W., Cremers, D. (2012). A benchmark for the
  evaluation of RGB-D SLAM systems. *IEEE/RSJ IROS*.
- Sünderhauf, N., Protzel, P. (2012). Switchable constraints for robust pose graph SLAM.
  *IEEE/RSJ IROS*.
- Thrun, S., Burgard, W., Fox, D. (2005). *Probabilistic Robotics*. MIT Press.
- Wan, E. A., van der Merwe, R. (2000). The unscented Kalman filter for nonlinear estimation.
  *IEEE Adaptive Systems for Signal Processing, Communications, and Control Symposium*.
- Woodman, O. J. (2007). *An introduction to inertial navigation*. Technical Report
  UCAM-CL-TR-696, University of Cambridge.
- Zhang, J., Kaess, M., Singh, S. (2016). On degeneracy of optimization-based state estimation
  problems. *IEEE ICRA*.
- Zhang, J., Singh, S. (2014). LOAM: Lidar odometry and mapping in real-time. *Robotics: Science
  and Systems*.
- Zhang, Z., Scaramuzza, D. (2018). A tutorial on quantitative trajectory evaluation for
  visual(-inertial) odometry. *IEEE/RSJ IROS*.
