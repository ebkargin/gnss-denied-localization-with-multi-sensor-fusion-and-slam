# Araştırma kaynakları ve referanslar

Projede ve teorik raporda ([docs/teorik_rapor.md](../docs/teorik_rapor.md)) kullanılan
kaynaklar. Tam liste alfabetik sıradadır (43 kaynak).

## Başlangıç için temel kaynaklar

| Konu | Kaynak | Raporda |
|---|---|---|
| Olasılıksal robotik, Bayes filtresi, EKF, PF, occupancy grid | Thrun, Burgard ve Fox (2005), *Probabilistic Robotics* | §2, §4, §5 |
| Kalman filtresi, tutarlılık testleri (NEES, NIS, ANEES) | Bar-Shalom, Li ve Kirubarajan (2001) | §4, §11 |
| SLAM'in genel durumu | Cadena vd. (2016), *Past, present, and future of SLAM* | §1, §8 |
| Factor graph ve smoothing | Dellaert ve Kaess (2017), *Factor Graphs for Robot Perception* | §8, §9 |
| UKF | Julier ve Uhlmann (2004); Wan ve van der Merwe (2000) | §4.3, §11.8 |
| ICP ve kovaryansı | Censi (2007, 2008) | §6.3 |
| Dejenerasyon | Zhang, Kaess ve Singh (2016) | §6.3, §7 |
| Teker kalibrasyonu | Borenstein ve Feng (1996) | §4.2, §11.6 |
| Korelasyonlu (renkli) ölçüm gürültüsü | Bryson ve Henrikson (1968) | §11.7 |
| Yörünge değerlendirme (ATE, RPE) | Zhang ve Scaramuzza (2018); Sturm vd. (2012) | §11.1 |

## Tam liste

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
