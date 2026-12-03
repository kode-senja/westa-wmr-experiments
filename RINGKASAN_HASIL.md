# Ringkasan hasil inferensi WESTA (2 Desember 2026)

Semua eksperimen **hanya inferensi** (tanpa training), dijalankan di Mac (Apple M5, mode CPU) dengan
Python 3.12.14, PyTorch 2.7.0, Ultralytics 8.3.128 — versi yang sama dengan server lama.
Skrip ada di `scripts/`, hasil di `results/`. Folder dataset dan repo `westa-app` tidak diubah.

---

## E1. Table 1 (menjawab Reviewer 1 poin 4, Reviewer 2 poin 5)

**Sumber Table 1 dipastikan:** model **train34 (YOLO11n)** pada **195 foto validasi (395 objek)** dataset Roboflow
`sampah-jbpjr` versi 8 ("Stretch"). Hasil ujian ulang sama dengan naskah:

| | Naskah | Ujian ulang |
|---|---|---|
| Precision | 82.1% | **82.1%** |
| Recall | 85.8% | **85.7%** |
| mAP@50 | "82.0%" | **92.0%** |
| mAP@50:95 | — | **81.4%** |

**Angka 89.5% dan 82.0% adalah salah ketik.** Precision dan recall per kelas di naskah sama persis dengan hasil
ulang, tetapi setiap mAP@50 yang aslinya ≥ 90% tertulis 10 poin lebih rendah (angka 9 → 8):
99.5 → 89.5 (18 kelas), 90.7 → 80.7, 91.1 → 81.1, 92.4 → 82.4, 96.4 → 86.4, 96.8 → 86.8, dan rata-rata 92.0 → 82.0.
Nilai di bawah 90% cocok dengan hasil ulang.

- 34 dari 60 kelas bernilai mAP@50 = 99.5% (nilai maksimum Ultralytics). Banyak di antaranya hanya punya 1–3 objek di set validasi.
- Table 1 revisi untuk 60 kelas, lengkap dengan jumlah foto dan objek: `results/e1_table1/table1_revised_60_classes.csv` (juga `.md`).
- Kelas yang lemah: Aqua Gelas (P 57.8%, R 48.9%, 3 objek), Fruit Tea 500 (R 66.7%, 3 objek), Kardus Olive (P 54.5%, 4 objek).

**Hasil per kondisi foto (E1c)** (`results/e1_table1/per_session_summary.csv`; per kelas di `per_session_per_class__*.csv`):

| Kondisi pengambilan foto | Foto | Objek | Precision | Recall | mAP@50 | mAP@50:95 |
|---|---|---|---|---|---|---|
| 15 Apr 2025: kantong sampah hitam di lantai dalam ruangan, termasuk foto berisi banyak benda | 119 | 304 | 84.3% | 86.7% | 90.2% | 79.5% |
| 29 Apr 2025: benda tunggal di permukaan kerja berdebu | 76 | 91 | 87.4% | 81.6% | 92.8% | 83.3% |
| Semua (Table 1) | 195 | 395 | 82.1% | 85.7% | 92.0% | 81.4% |

**Angka dataset untuk naskah (pengganti 2,800 / 350 / 350 / 500, yang asalnya tidak bisa dipastikan):**
975 foto asli (Xiaomi 14T Pro, 3072×4096, Yogyakarta, 15 dan 29 April 2025), 60 kelas merek dan ukuran, label poligon di Roboflow, dicek ulang.
Latihan: 780 foto asli × 3 augmentasi = 2,340 foto (3,944 objek). Validasi: 195 foto (395 objek). Semua foto 640×640.

**Perbandingan 4 model merek yang ada** (dataset yang sama, `results/e1_table1/summary_brand_models_stretch_v8.csv`):

| Model | Precision | Recall | mAP@50 | mAP@50:95 | Ukuran |
|---|---|---|---|---|---|
| train34 YOLO11n (dipakai di naskah) | 82.1% | 85.7% | 92.0% | 81.4% | 5.5 MB |
| train36 YOLO11m | 90.4% | 86.7% | 94.1% | 86.2% | 40.6 MB |
| train2 YOLO11n-seg | 90.5% | 83.0% | 93.0% | 81.9% | 6.1 MB |
| train4 YOLO12n-seg | 80.8% | 86.2% | 91.6% | 81.3% | 6.1 MB |

---

## E6. Uji ketahanan model merek terhadap foto yang dirusak (pengganti foto lapangan baru)

195 foto validasi dirusak secara sintetis, lalu diuji dengan train34 di CPU. Skrip: `scripts/e6_robustness.py`. Hasil: `results/e6_robustness/robustness_summary.csv`. Contoh gambar: `examples.jpg`.

| Kondisi | Precision | Recall | mAP@50 | mAP@50:95 | Perubahan mAP@50 |
|---|---|---|---|---|---|
| Asli | 82.1% | 85.7% | 92.0% | 81.4% | — |
| Gelap ×0.5 | 85.5% | 82.4% | 89.9% | 78.6% | −2.1 poin |
| Gelap ×0.3 | 83.4% | 77.5% | 86.2% | 71.6% | −5.8 poin |
| Buram ringan (kernel 7) | 89.0% | 78.0% | 87.6% | 75.9% | −4.4 poin |
| Buram berat (kernel 15) | 69.5% | 58.6% | 65.6% | 52.3% | −26.3 poin |
| Kompresi JPEG kualitas 20 | 84.7% | 81.6% | 88.9% | 75.0% | −3.1 poin |
| Kompresi JPEG kualitas 10 | 63.6% | 75.3% | 80.0% | 61.3% | −12.0 poin |
| Resolusi rendah (320 px) | 75.8% | 90.3% | 91.6% | 80.4% | −0.4 poin |
| Oklusi 30% tiap objek | 51.2% | 46.0% | 52.4% | 43.5% | −39.6 poin |

**Artinya:**
- Model merek cukup tahan terhadap kondisi foto yang sedang: agak gelap, buram ringan, kompresi sedang, dan resolusi rendah, dengan penurunan mAP@50 0.4–5.8 poin.
- Penurunannya besar pada foto yang sangat buram (−26 poin) dan **bila 30% tiap benda tertutup (−40 poin)**.
- Klaim naskah lama bahwa sistem "menangani oklusi" tidak didukung data. Oklusi perlu ditulis sebagai keterbatasan.

## E2. 1 model vs 2 model (menjawab Reviewer 1 poin 3, Reviewer 2 poin 3)

195 foto validasi, 395 objek. Ensemble memakai logika backend (keyakinan ≥ 0.5, kelas → kategori EPA lewat
JSON proyek, NMS per kategori IoU 0.5). "Ditemukan" = kotak cocok dengan label (IoU ≥ 0.5).
File: `results/e2_ensemble/ablation_summary.csv`.

| Konfigurasi | Objek ditemukan (recall, conf 0.5) | Precision (conf 0.5) | mAP@50 per jenis benda |
|---|---|---|---|
| YOLOv8n-OIv7 saja | 5.6% (22) | 100% | 25.6% |
| YOLO11n-Obj365 saja | 15.7% (62) | 80.5% | 14.2% |
| **Ensemble v8 + v11** | **16.7% (66)** | 81.5% | 18.1% |
| Model merek train34 | 90.4% (357) | 92.5% | 94.0% |
| train34 + ensemble | 90.9% (359) | 88.0% | 91.7% |

**Artinya:**
- Ensemble memang menemukan sedikit lebih banyak dibanding model tunggal terbaik (+4 objek, +1 poin recall). Jadi gabungan dua model saling melengkapi, tetapi tambahannya kecil.
- Model pretrained, termasuk ensemble, hanya menemukan sekitar **1 dari 6** sampah di dataset ini (botol penyok, kantong hitam). **Kemampuan mendeteksi sampah penyok dan mengenali merek berasal dari model merek train34**, bukan dari ensemble.
- Kalimat di naskah bahwa "ensemble menangani deformasi dan oklusi" tidak didukung data ini.
- Tabel padanan merek → jenis benda: `results/e2_ensemble/brand_to_type_mapping.csv`, dicek dengan contoh foto di `class_sheet_part1.jpg` dan `class_sheet_part2.jpg`.

---

## E7. Uji pada dataset publik eksternal (permintaan Pak Faris, 3 Desember 2026)

Data Roboflow `sampah-jbpjr` berasal dari sesi foto yang sama dengan data latihan, jadi tidak bisa membuktikan
kinerja pada foto baru. E7 menguji model **tanpa training apa pun** pada dua dataset publik yang punya artikel ilmiah.
Skrip: `scripts/e7_public_dataset.py`. **Hasil Excel: `results/e7_public/e7_public_results.xlsx`**
(sheet "data sources" berisi sitasi, DOI, lisensi, dan jumlah data).

| Dataset | Artikel | Data | Isi |
|---|---|---|---|
| TACO v1.0 | Proença & Simões (2020), arXiv:2003.06975; dipakai di Majchrowska dkk. (2022), *Waste Management* 138:274–284 | Zenodo 10.5281/zenodo.3587843, CC BY 4.0 | 1.500 foto sampah di lingkungan nyata, 4.784 objek, 60 kategori |
| PlastOPol 1.0 | Córdova dkk. (2022), *Sensors* 22(2):548, doi:10.3390/s22020548 | Zenodo 10.5281/zenodo.5829156, CC BY 4.0 | 2.418 foto sampah di lingkungan nyata, 5.300 objek, 1 kelas |

**Masalah label yang berbeda:** merek Indonesia tidak ada di dataset ini, jadi penilaiannya dilakukan di tingkat yang
sama-sama dimiliki: **jenis benda** (botol, kaleng, gelas, kardus/karton, bungkus) dan **ada/tidaknya sampah** (tanpa
kelas). Padanan kategori TACO → jenis ada di `data/public_mapping/taco_to_type.csv` (1.494 objek kemasan). Kategori
tanpa padanan (puntung rokok, tutup botol, kertas, dll.) diabaikan: deteksi di atasnya tidak dihitung benar atau salah.

**Hasil pada ambang aplikasi (keyakinan 0,5, IoU 0,5):**

| Model | Validasi sendiri: recall / precision kemasan | TACO: recall / precision kemasan | TACO: mAP@50 per jenis | PlastOPol: recall / precision semua sampah |
|---|---|---|---|---|
| YOLOv8n-OIv7 | 5,7% / 100% | 1,9% / 18,3% | 23,7% | 1,2% / 27,3% |
| YOLO11n-Obj365 | 15,6% / 81,1% | 6,0% / 66,2% | 16,8% | 3,2% / 87,9% |
| Ensemble v8 + v11 (aplikasi) | 16,6% / 82,1% | 6,8% / 37,6% | 19,2% | 3,9% / 51,7% |
| **Model merek train34** | **90,1% / 92,3%** | **3,5% / 7,4%** | **0,4%** | **4,9% / 9,6%** |
| Model merek + ensemble | 90,6% / 88,1% | 9,6% / 15,5% | 7,1% | 8,5% / 15,6% |

**Artinya:**
- **Model merek tidak bekerja di luar data dan kondisi fotonya sendiri.** Recall turun dari 90% menjadi 3–5%.
  Model ini juga banyak salah deteksi: dari 699 deteksi di TACO, hanya 7% yang mengenai kemasan. Di contoh
  `examples_taco_brand_model.jpg`, tiga kaleng yang jelas terlihat pun tidak terdeteksi.
- Hasilnya sama ketika foto di-*stretch* ke 640×640 seperti data latihan (recall 3,7%), jadi penurunan ini bukan
  karena prapemrosesan.
- Model pretrained (dan ensemble) juga hanya menemukan 1–7% sampah, tetapi bila mendeteksi, jenisnya sering benar
  (precision tingkat jenis 88–95% di TACO).
- Kesimpulan untuk diskusi/keterbatasan: akurasi tinggi di Table 1 berlaku untuk 60 merek dan kondisi foto
  pengumpulan data (Yogyakarta, April 2025), **belum** untuk sampah umum di lingkungan lain.

**Catatan teknis (berlaku juga untuk E2):** fungsi `match` memasangkan objek ke prediksi berindeks terkecil, jadi
prediksi harus urut dari keyakinan tertinggi. Di E2, prediksi model pretrained keluar dalam urutan acak (urutan `set`
Python), sehingga **mAP tingkat objek** (kolom `mAP50`/`mAP50_95` baris `object` di `ablation_summary.csv`) berubah
setiap kali dijalankan. Recall, precision, dan mAP per jenis E2 (yang dipakai di ringkasan dan naskah) **tidak
terpengaruh** dan cocok persis dengan E7. E7 sudah mengurutkan prediksi.

---

## E3. Kecepatan dan biaya komputasi (menjawab Reviewer 1 poin 7, Reviewer 2 poin 8)

CPU saja, foto HP ukuran penuh (3072×4096). File: `results/e3_speed/`.

| Model | Ukuran | Parameter | GFLOPs (640) | Waktu per foto (median, 4 thread) |
|---|---|---|---|---|
| YOLOv8n-OIv7 | 7.2 MB | 3.50 M | 10.6 | 44.6 ms |
| YOLO11n-Obj365 | 5.8 MB | 2.74 M | 7.2 | 43.6 ms |
| Model merek train34 | 5.5 MB | 2.60 M | 6.5 | 41.7 ms |
| Ensemble v8 + v11 (berurutan) | — | — | 17.8 | 88.7 ms |

- Jumlah thread CPU (1, 2, atau 4) hampir tidak mengubah waktu. Waktu per foto sudah termasuk membaca dan mengecilkan foto 4 MB.
- **Kode backend apa adanya: median 1.45 detik per foto** (rentang 1.41–1.95 detik, 10 permintaan). Sebagian besar karena backend membuat proses baru dan memuat ulang kedua model di setiap permintaan.
- **Perkiraan waktu unggah** (median ukuran foto 3.6 MB): 14.4 detik (2 Mbps), 5.8 detik (5 Mbps), 2.9 detik (10 Mbps), 1.4 detik (20 Mbps). Ini dihitung dari ukuran file, bukan diukur.
- Versi software server lama (dari salinan lingkungan server): Python 3.12.7, PyTorch 2.7.0, Ultralytics 8.3.128. Server tanpa GPU.

---

## E4. Pengganti Figure 5–6 (menjawab Reviewer 2 poin 9)

599 foto mentah (`data-collection-1`, 15 April 2025, semua ber-GPS). File: `results/e4_audit/`.

- **Model merek:** 1,370 benda dari 35 merek/ukuran → `fig_brands_top20.png`.
- **Peta lokasi:** semua foto berada di satu lokasi di Yogyakarta (sebaran sekitar 83 m) → `fig_gps_map.png`.
- **Alur aplikasi apa adanya (ensemble):** hanya 108 benda, 51.5 kg, 30.6 kg CO2e. **Sebanyak 30 kg berasal dari 1 deteksi "Bed"** dan 8.8 kg dari 11 "Sneakers", padahal 63 botol yang terdeteksi hanya 1.9 kg. Masalahnya sama dengan Figure 5 di naskah. → `fig_categories_emissions.png`, `summary_by_object.csv`.
- Catatan: sebagian besar foto ini juga dipakai untuk membuat dataset latihan dan validasi, jadi grafik ini **ilustrasi keluaran audit**, bukan uji akurasi.

---

## E5b. Karbon dengan berat literatur dan skenario (versi terbaru, dipakai untuk naskah)

Hitungan saja, memakai deteksi merek dari E4. Skrip: `scripts/e5b_carbon_literature.py`. Hasil di `results/e5_carbon/`.

**Sumber faktor emisi di proyek (diverifikasi):** **EPA GHG Emission Factors Hub, Tabel 9, kolom Landfilled**.
Semua nilai di `ghg_emission_factors_kg.json` adalah nilai 2 desimal (MTCO2e per short ton) × 1.1023. Plastik/logam 0.02 → 0.022 kg/kg; karton 1.00 → 1.102 kg/kg (WARM: 0.18).

**Berat kemasan** (`mass_per_brand_class_literature.csv`):
- Botol PET per kapasitas: 330 mL 10.7 g, 600 mL 14.3 g, 1500 mL 27.5 g (data produsen preform). Ukuran lain diinterpolasi (ditandai "interpolated"). Botol tanpa kapasitas memakai nilai 600 mL.
- Kaleng aluminium: 13.34 g (WARM v16).
- Gelas, kardus, pouch, dan lainnya: belum ada sumber, jadi memakai tabel proyek dengan rentang ±50% (asumsi).

| Hasil untuk 1,370 benda (599 foto) | Berat | CO2e |
|---|---|---|
| Tabel berat proyek lama | 58.1 kg | 3.33 kg |
| **Berat literatur + EPA Hub landfill (seperti aplikasi)** | **39.9 kg** (24.8–56.2) | **2.93 kg** (1.57–4.32) |
| WARM v16 landfill | 39.9 kg | 1.21 kg |
| WARM v16 pembakaran | 39.9 kg | 51.5 kg |
| WARM v16 daur ulang | 39.9 kg | −47.3 kg |

- **Contoh hitungan** (`worked_example_v2.txt`): botol PET 600 mL 14.3 g → landfill 0.31 g CO2e, pembakaran 19.5 g, daur ulang −16.4 g. Kaleng 13.34 g → landfill 0.29 g, daur ulang −134 g. Sama dengan hasil deep research.
- **Transport tidak ditambahkan**, karena faktor landfill sudah memuat transport ke TPA. Suku transport di naskah sebaiknya dihapus.
- **Ketidakpastian terbesar:** berat gelas plastik (100 g × 185 benda = 18.5 kg) belum ada sumbernya; faktor landfill karton juga berbeda jauh antara EPA Hub (1.10) dan WARM (0.20).

## E5. Berat, karbon, dan sensitivitas (versi awal, memakai tabel berat proyek lama)

File: `results/e5_carbon/`.

**Contoh hitungan** (`worked_example.txt`):
> 1 botol → berat dari tabel proyek "Bottle" = 30 g = 0.030 kg → faktor "Mixed Plastics" = 0.022046 kg CO2e/kg
> (EPA WARM, landfill: 0.02 MTCO2e per short ton) → E = 0.030 × 0.022046 = **0.00066 kg CO2e**

**Dua cara menghitung total untuk 599 foto** (`mass_co2_method_comparison.csv`):

| Cara | Benda | Berat | CO2e |
|---|---|---|---|
| Alur aplikasi apa adanya (ensemble → berat benda umum) | 108 | 51.5 kg | 30.6 kg |
| Model merek → jenis benda → tabel berat proyek | 1,370 | 58.1 kg | 3.3 kg |

- Dengan cara kedua, emisi terbesar berasal dari **kardus** (19 benda, 2.1 kg CO2e), karena faktor landfill kardus (1.10) jauh lebih besar dari plastik (0.022).
- **Sensitivitas:** rumusnya perkalian biasa (berat × faktor emisi), jadi perubahan ±25% atau ±50% pada berat **atau** faktor emisi mengubah total CO2e dengan persentase yang sama (`sensitivity_one_at_a_time.csv`).
- Tabel berat proyek perlu dicek sumbernya lewat deep research. Contohnya "Cup" = 100 g terlihat terlalu besar untuk gelas plastik air mineral.

---

## Status keputusan

1. **Klaim ensemble:** disesuaikan. Model merek (train34) yang melakukan hampir semua deteksi.
2. **Berat dan karbon:** memakai E5b (berat literatur + faktor EPA Hub Tabel 9 landfill), dengan skenario WARM sebagai pembanding.
3. **Emisi transport:** dihapus dari rumus naskah (berdasarkan deep research: dihitung dua kali, angka dan satuannya salah, tidak ada di kode).
4. **Angka dataset:** asal 2,800 / 350 / 350 / 500 tidak bisa dipastikan, jadi diganti dengan angka asli (lihat E1) dan hasil per kondisi foto (E1c).
5. **Koreksi terhadap deep research saat menulis naskah:**
   - pakai metrik uji ulang (R 0.857, mAP@50:95 0.814);
   - sumber faktor emisi = EPA Hub Tabel 9;
   - kontribusi "skenario pembakaran/daur ulang" hanya boleh disebut sebagai analisis di laporan (aplikasi hanya landfill);
   - tulis "validation split", bukan "held-out".
