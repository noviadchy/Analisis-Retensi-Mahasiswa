# Proyek Akhir: Menyelesaikan Permasalahan Perusahaan Edutech

## Business Understanding

**Jaya Jaya Institut** merupakan institusi pendidikan tinggi yang berdiri sejak tahun 2000 dan telah mencetak banyak lulusan dengan reputasi baik di berbagai bidang. Meskipun demikian, institusi ini masih menghadapi tantangan dalam mempertahankan mahasiswa agar dapat menyelesaikan studinya tepat waktu. Data historis terkait demografi, jalur pendaftaran, performa akademik, serta status pembayaran UKT dan beasiswa sebenarnya sudah tercatat, tetapi tim akademik dan manajemen belum memiliki alat pemantauan terpusat maupun sistem peringatan dini terpadu untuk membaca pola *dropout* secara menyeluruh dan mengidentifikasi mahasiswa yang memerlukan pendampingan lebih awal.

**Dampak apabila permasalahan ini tidak segera ditangani:**
- Tingginya mahasiswa yang putus studi berpotensi menurunkan kepercayaan calon mahasiswa, orang tua, serta pemangku kepentingan terhadap kualitas pendidikan dan capaian akreditasi.
- Institusi kehilangan potensi pemasukan biaya kuliah sekaligus biaya akuisisi dan layanan akademik yang telah dikeluarkan pada awal masa studi.
- Tanpa pemetaan pola putus studi antarprogram studi dan kelompok mahasiswa, pengelola jurusan kesulitan merancang perbaikan kurikulum maupun metode pembelajaran yang tepat sasaran.
- Tanpa prioritas berbasis data, tim akademik terpaksa bertindak reaktif saat masalah akademik atau tunggakan sudah terlambat ditangani.

### Permasalahan Bisnis

Permasalahan bisnis utama yang ingin diselesaikan dalam proyek ini meliputi:
1. Tingginya angka *dropout* mahasiswa yang perlu ditekan agar keberhasilan studi dan tingkat kelulusan tetap terjaga.
2. Belum terpetakannya faktor-faktor utama yang berkaitan dengan risiko *dropout*, seperti kondisi finansial, performa akademik semester awal, jadwal kuliah, usia saat mendaftar, serta perbedaan antarprogram studi.
3. Belum tersedianya visibilitas pemantauan terpusat (*dashboard* interaktif) agar manajemen dan program studi dapat mengevaluasi tren serta distribusi risiko mahasiswa secara cepat.
4. Belum adanya mekanisme deteksi dini (*early-warning system*) berbasis *machine learning* untuk memetakan tingkat risiko pada mahasiswa aktif maupun angkatan baru.

### Cakupan Proyek

1. **Pemeriksaan Kualitas Data dan Analisis Eksploratif (EDA):** mengaudit struktur, kebersihan, dan potensi anomali data historis, mengubah kode kategori menjadi label yang mudah dipahami, serta mengidentifikasi pola yang berkaitan dengan *dropout*.
2. **Persiapan Data dan Pemodelan Machine Learning:** melakukan rekayasa fitur, membagi data latih dan data uji secara terstratifikasi, membandingkan kandidat algoritma pada data mahasiswa berlabel akhir (`Dropout` dan `Graduate`), serta memilih model terbaik untuk di-*deploy*.
3. **Pemetaan Risiko Mahasiswa Aktif:** menerapkan model terpilih untuk mengestimasi skor probabilitas dan kategori risiko *dropout* pada mahasiswa berstatus `Enrolled`.
4. **Pembuatan Business Dashboard:** membangun *dashboard* pemantauan interaktif menggunakan **Looker Studio** untuk mendukung evaluasi manajemen dan program studi.
5. **Pengembangan dan Deployment Prototype:** membangun aplikasi web interaktif berbasis **Streamlit** yang menyediakan simulasi individu, prediksi massal melalui CSV, dan ringkasan keandalan model di Streamlit Community Cloud.
6. **Kesimpulan dan Rekomendasi:** merangkum temuan analitik untuk menjawab permasalahan bisnis serta menyusun rekomendasi tindakan (*action items*) bagi institusi.

### Persiapan

**Sumber data:** [Jaya Jaya Institut Students' Performance](https://github.com/dicodingacademy/dicoding_dataset/tree/main/students_performance)

**Setup environment lokal:**

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Struktur berkas dan alur kerja proyek:**
1. Pastikan seluruh berkas submission berada dalam satu folder proyek: `notebook.ipynb`, `app.py`, `data.csv`, `student_data_clean.csv`, `requirements.txt`, folder `model/` (`model_dropout.joblib`, `model_sem1_early.joblib`, `model_metadata.json`), `noviaaa-dashboard.jpg`, `noviaaa-video.mp4`, dan `Link Dashboard, GitHub, dan Streamlit.txt`.
2. **Menjalankan notebook (tahap EDA & pelatihan model):**
   - Jika menggunakan **Google Colab**, unggah (`upload`) file `data.csv` terlebih dahulu ke root direktori sesi Colab (atau ke folder `data/data.csv`). Jika menggunakan **Jupyter lokal**, pastikan `data.csv` berada sejajar dengan `notebook.ipynb` di dalam `.venv` yang sudah aktif.
   - Jalankan seluruh sel `notebook.ipynb` dari awal hingga akhir untuk memproses alur EDA, evaluasi model, serta menghasilkan ulang file berikut:
     - `model/model_dropout.joblib`: *pipeline* model utama (data pendaftaran + Semester 1 & 2).
     - `model/model_sem1_early.joblib`: *pipeline* model deteksi dini (data pendaftaran + Semester 1 saja).
     - `model/model_metadata.json`: metadata fitur, pemetaan label kategori, dan ringkasan metrik evaluasi.
     - `data/student_data_clean.csv`: dataset bersih lengkap dengan hasil segmentasi risiko mahasiswa aktif.
3. **Membangun Business Dashboard:** menggunakan `student_data_clean.csv` sebagai sumber data di **Looker Studio**.
4. **Deployment Prototype:** setelah artefak di folder `model/` tersedia, unggah `app.py`, `requirements.txt`, `data.csv`, dan folder `model/` ke repositori GitHub, lalu hubungkan ke **Streamlit Community Cloud** (atau jalankan secara lokal dengan langkah pada bagian **Menjalankan Sistem Machine Learning**). Aplikasi `app.py` sudah dilengkapi deteksi otomatis untuk mencari berkas model di subfolder `model/` terlebih dahulu, lalu di root folder.

---

## Business Dashboard

Dashboard **JAYA JAYA INSTITUT - Monitoring Retensi & Risiko Dropout** dibangun menggunakan **Looker Studio** (berbasis dataset `student_data_clean.csv`) untuk membantu manajemen dan pengelola program studi memantau performa akademik serta faktor yang berkaitan dengan *dropout* secara terpusat.

- **Tautan Dashboard Looker Studio:** [Jaya Jaya Institut - Monitoring Retensi & Risiko Dropout](https://datastudio.google.com/reporting/11fed808-deb7-46bd-b68d-db424c71d9ed).

**Komponen dashboard dan insight utama:**
- **KPI Utama:** menampilkan total **4.424 mahasiswa**, beserta proporsi per status yaitu **Graduate (49,93%)**, **Dropout (32,12%)**, dan **Enrolled (17,95%)**, serta jumlah mahasiswa aktif berisiko tinggi sebanyak **318 mahasiswa (40,05%)**.
- **Tingkat Dropout per Program Studi:** menampilkan 8 program studi dengan tingkat *dropout* tertinggi pada visualisasi utama, yaitu *Biofuel Production Technologies* (`66,7%`), *Equinculture* (`55,3%`), *Informatics Engineering* (`54,1%`), *Management (evening attendance)* (`50,7%`), *Basic Education* (`44,3%`), *Agronomy* (`41,0%`), *Oral Hygiene* (`38,4%`), dan *Animation and Multimedia Design* (`38,1%`). *(Catatan dari hasil EDA pada `notebook.ipynb`: Biofuel Production Technologies hanya memiliki sampel kecil sebanyak 12 mahasiswa, program studi dengan dropout terendah adalah Nursing sebesar `15,4%`, dan kelas malam mencatat dropout lebih tinggi dibanding kelas reguler pada Management `50,7%` vs `35,3%` serta Social Service `33,0%` vs `18,3%`.)*
- **Distribusi Risiko Mahasiswa Aktif (`Enrolled`):** memetakan hasil prediksi model utama terhadap **794 mahasiswa aktif**, yaitu **318 mahasiswa risiko tinggi (`>=60%`, 40,05%)**, **203 risiko sedang (`30–60%`, 25,57%)**, dan **273 risiko rendah (`<30%`, 34,38%)**.
- **Proporsi Status Berdasarkan Faktor Finansial & Jadwal Kuliah:** menunjukkan bahwa mahasiswa dengan pembayaran UKT menunggak mencatat *dropout* **86,6%** dibandingkan lancar **24,7%**, status utang (*Debtor*) **62,0%** vs bukan *debtor* **28,3%**, non-beasiswa **38,7%** vs penerima beasiswa **12,2%**, dan kelas malam **42,9%** vs kelas siang **30,8%**.
- **Dropout Rate per Kelompok Usia:** mengungkap kecenderungan kenaikan tajam pada usia masuk yang lebih tua. Kelompok usia **17–19 tahun** mencatat *dropout* **21,0%** dan **20–22 tahun** sebesar **25,9%**, lalu meningkat ke **43,4%** pada usia **23–25 tahun**, mencapai puncak **59,8%** pada usia **26–30 tahun**, dan tetap di atas **50%** untuk seluruh kelompok usia `>= 26` tahun.
- **Rata-Rata Performa Akademik (Sem 1 & 2):** membandingkan capaian Semester 1 dan Semester 2 antarstatus. Rata-rata mata kuliah lulus mahasiswa `Graduate` stabil tinggi (**6,23** di Sem 1 dan **6,18** di Sem 2) dengan nilai rata-rata **12,64** dan **12,70**, sementara mahasiswa `Enrolled` berada di **4,32** dan **4,06** (nilai **11,13** dan **11,12**). Sebaliknya, mahasiswa `Dropout` hanya lulus rata-rata **2,55** MK (Sem 1) dan **1,94** MK (Sem 2) dengan penurunan nilai rata-rata dari **7,26** ke **5,90**.
- **Filter Interaktif:** memudahkan manajemen menyaring tampilan berdasarkan **Program Studi**, **Status**, **Jadwal** (*Kelas Siang* / *Kelas Malam*), dan **Kelompok Usia** untuk mengevaluasi segmen spesifik.

---

## Menjalankan Sistem Machine Learning

Prototype sistem deteksi dini berbasis **Streamlit** dapat langsung diakses secara online:

- **Tautan Aplikasi:** https://deteksi-dini-dropout-mahasiswa.streamlit.app/

**Menjalankan secara lokal (dari folder submission):**

```bash
source .venv/bin/activate        # Windows: .venv\Scripts\activate
streamlit run app.py
```

**Fitur utama aplikasi:**
- **Simulasi Mahasiswa (1 orang):** isi data finansial, nilai Semester 1 atau 2 untuk mode lengkap, serta profil pendaftaran. Selain itu, ada 3 tombol contoh profil cepat. Hasilnya berupa skor risiko *dropout* (`0%–100%`), label risiko (**Rendah `<30%`**, **Sedang `30%–59%`**, **Tinggi `>=60%`**), faktor paling berpengaruh, simulasi *what-if*, dan saran tindak lanjut.
- **Analisis Batch (CSV):** unggah file `.csv` berformat `data.csv` atau klik **Gunakan data.csv bawaan** untuk memprediksi banyak mahasiswa sekaligus. Menampilkan ringkasan KPI, grafik, tabel prioritas tindak lanjut, dan tombol unduh hasil CSV.
- **Insight Model:** menampilkan perbandingan kinerja model, faktor utama risiko *dropout*, panduan tindak lanjut, serta detail teknis (*confusion matrix*).

### Ringkasan Model dan Evaluasi

Sistem memakai model **Logistic Regression (L2, `C=0.5`)** yang dipilih dari 7 kandidat algoritma karena hasilnya paling stabil, mudah dijelaskan, dan tepercaya dalam memperkirakan peluang risiko. Data mahasiswa berlabel akhir ada `3.630` orang `Dropout` dan `Graduate` yang dibagi 80:20 menjadi `2.904` data latih dan `726` data uji (`442` Graduate, `284` Dropout). Sementara `794` mahasiswa `Enrolled` (masih aktif) tidak ikut dilatih karena status akhirnya belum pasti.

Tersedia dua versi model sesuai ketersediaan data:
- **Evaluasi Lengkap (`model/model_dropout.joblib`):** dipakai setelah nilai **Semester 1 dan 2** keluar.
- **Deteksi Dini (`model/model_sem1_early.joblib`):** dipakai setelah nilai **Semester 1** keluar.

**Performa pada data uji (`726` mahasiswa, ambang standar `0,50`):**

| Metrik (Kelas Dropout) | Evaluasi Lengkap (Sem 1 & 2) | Deteksi Dini (Sem 1) |
| :--- | :---: | :---: |
| **5-Fold CV ROC-AUC (Data Latih)** | 0,9462 ± 0,0097 | 0,9319 ± 0,0068 |
| **ROC-AUC / PR-AUC** | 0,9767 / 0,9752 | 0,9503 / 0,9453 |
| **Accuracy** | 93,39% | 89,26% |
| **Precision / Recall / F1-Score** | 0,9155 | 0,8627 |
| **Brier Score** *(semakin kecil semakin baik)* | 0,0513 | 0,0786 |
| **Confusion Matrix (`TN, FP / FN, TP`)** | `418, 24 / 24, 260` | `403, 39 / 39, 245` |
| **Recall / Precision (Ambang `0,30`)** | 0,9613 / 0,8223 | 0,9085 / 0,7771 |
| **Recall / Precision (Ambang `0,60`)** | 0,8803 / 0,9470 | — |

**Artinya bagi kampus:**
- Pada ambang **50%**, model utama menangkap **260 dari 284 mahasiswa *dropout*** (~9 dari 10 kasus). Saat diturunkan ke ambang **30%** untuk skrining awal, model utama memperoleh **~96%** kasus *dropout* dan model Semester 1 sudah mendapat **~91%**.
- Dari prediksi terhadap **794 mahasiswa aktif (`Enrolled`)**, ditemukan **318 mahasiswa risiko tinggi (`40,05%`)**, **203 risiko sedang (`25,57%`)**, dan **273 risiko rendah (`34,38%`)**—total **521 mahasiswa (`65,62%`)** perlu diprioritaskan.

---

## Conclusion

Dari analisis **4.424 data historis mahasiswa**, dashboard **Looker Studio**, dan model *machine learning*, berikut ringkasan jawaban untuk 4 permasalahan bisnis Jaya Jaya Institut:

1. **Tingkat *dropout* tinggi:** terdapat **1.421 mahasiswa *dropout* (`32,12%`)**, **2.209 lulus (`49,93%`)**, dan **794 masih aktif (`17,95%`)**. Artinya, hampir 1 dari 3 mahasiswa putus studi.
2. **Faktor utama yang berkaitan dengan risiko *dropout*:**
   - **Finansial:** UKT menunggak (`86,6%` vs `24,7%` lancar), berstatus *debtor* (`62,0%` vs `28,3%`), dan non-beasiswa (`38,7%` vs `12,2%` penerima beasiswa).
   - **Performa akademik awal:** mahasiswa yang hanya lulus `0–30%` MK di Semester 1 mencatat *dropout* **88,3%** dibanding **8,7%** pada kelulusan `86–100%`. Rata-rata MK lulus mahasiswa `Dropout` pun jauh lebih rendah dari `Graduate` (`2,55` vs `6,23` di Sem 1 dan `1,94` vs `6,18` di Sem 2).
   - **Program studi dan jadwal kuliah:** pada prodi bersampel cukup besar, *dropout* tertinggi ada di *Equinculture* (`55,3%`), *Informatics Engineering* (`54,1%`), dan *Management (evening attendance)* (`50,7%`), jauh di atas *Nursing* (`15,4%`). Kelas malam juga cenderung lebih tinggi daripada kelas siang (*Biofuel Production Technologies* `66,7%`, tetapi hanya `n = 12`).
   - **Usia saat mendaftar:** risiko naik tajam mulai usia `23–25` tahun (`43,4%`) dan memuncak di usia `26–30` tahun (`59,8%`) dibanding `21,0%` pada usia `17–19` tahun, dan bertahan di atas `50%` untuk semua usia `>= 26` tahun.
3. **Pemantauan sudah terpusat:** dashboard **JAYA JAYA INSTITUT - Monitoring Retensi & Risiko Dropout** di Looker Studio memudahkan manajemen melihat KPI, risiko mahasiswa aktif, serta perbandingan per prodi, finansial, jadwal, usia, dan nilai akademik.
4. **Sistem deteksi dini siap dipakai:** model `Logistic Regression` mencapai `ROC-AUC` **0,9767** (`CV AUC` **0,9462**) pada evaluasi lengkap dan memperoleh **90,85%** kasus *dropout* sejak Semester 1 (ambang `0,30`). Sebanyak **521 mahasiswa aktif** berisiko tinggi/sedang kini dapat langsung dipantau lewat aplikasi Streamlit.

### Rekomendasi Action Items

- **Bantu mahasiswa bermasalah finansial lebih awal:** koordinasikan bagian keuangan dan dosen wali untuk mahasiswa menunggak UKT, berstatus *debtor*, atau non-beasiswa berisiko tinggi melalui opsi cicilan, penundaan, atau evaluasi bantuan biaya studi.
- **Lakukan skrining rutin setiap akhir Semester 1:** jalankan tab **Analisis Batch (CSV)** dengan model **Deteksi Dini (Sem 1)** pada ambang `30%` agar mahasiswa dengan kelulusan MK `<= 60%` langsung mendapat pendampingan sebelum masuk Semester 2.
- **Prioritaskan program studi & kelompok rentan:** berikan dukungan belajar tambahan dan jadwal yang lebih fleksibel untuk *Equinculture*, *Informatics Engineering*, *Management (evening)*, mahasiswa kelas malam, serta usia `>= 26` tahun.
- **Terapkan tindak lanjut 3 tingkat risiko:** pemantauan rutin untuk **Rendah (`<30%`)**, *mentoring* preventif dan cek biaya untuk **Sedang (`30%–59%`)**, serta konseling intensif, remedial, dan bantuan finansial untuk **Tinggi (`>=60%`)**.
