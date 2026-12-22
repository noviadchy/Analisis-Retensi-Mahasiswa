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
   - Jalankan seluruh sel `notebook.ipynb` dari awal hingga akhir untuk mereproduksi proses EDA, evaluasi model, serta menghasilkan ulang artefak berikut:
     - `model/model_dropout.joblib` — *pipeline* model utama (data pendaftaran + Semester 1 & 2).
     - `model/model_sem1_early.joblib` — *pipeline* model deteksi dini (data pendaftaran + Semester 1 saja).
     - `model/model_metadata.json` — metadata fitur, pemetaan label kategori, dan ringkasan metrik evaluasi.
     - `data/student_data_clean.csv` — dataset bersih lengkap dengan hasil segmentasi risiko mahasiswa aktif (pada folder submission diletakkan di root sebagai `student_data_clean.csv`).
3. **Membangun Business Dashboard:** gunakan `student_data_clean.csv` sebagai sumber data di **Looker Studio**, lalu atur akses berbagi menjadi publik (*Anyone with the link can view*).
4. **Deployment Prototype:** setelah artefak di folder `model/` tersedia, unggah `app.py`, `requirements.txt`, `data.csv`, dan folder `model/` ke repositori GitHub, lalu hubungkan ke **Streamlit Community Cloud** (atau jalankan secara lokal dengan langkah pada bagian **Menjalankan Sistem Machine Learning**). Aplikasi `app.py` sudah dilengkapi deteksi otomatis untuk mencari berkas model di subfolder `model/` terlebih dahulu, lalu di root folder.

---

## Business Dashboard

Dashboard **JAYA JAYA INSTITUT - Monitoring Retensi & Risiko Dropout** dibangun menggunakan **Looker Studio** (berbasis dataset `student_data_clean.csv`) untuk membantu manajemen dan pengelola program studi memantau performa akademik serta faktor yang berkaitan dengan *dropout* secara terpusat.

- **Tautan Dashboard Looker Studio:** [Jaya Jaya Institut - Monitoring Retensi & Risiko Dropout]([TEMPEL_LINK_PUBLIK_LOOKER_STUDIO_DI_SINI](https://datastudio.google.com/reporting/11fed808-deb7-46bd-b68d-db424c71d9ed))

**Komponen dashboard dan insight utama:**
- **KPI Utama:** menampilkan total **4.424 mahasiswa**, beserta jumlah dan proporsi per status yaitu **Graduate 2.209 (49,93%)**, **Dropout 1.421 (32,12%)**, dan **Enrolled 794 (17,95%)**, serta jumlah mahasiswa aktif berisiko tinggi sebanyak **318 mahasiswa (40,05%)**.
- **Tingkat Dropout per Program Studi:** memperlihatkan perbedaan yang lebar antarprodi. Di luar *Biofuel Production Technologies* yang memiliki sampel sangat kecil (`66,7%`, `n = 12`), tingkat *dropout* tertinggi terdapat pada **Equinculture (`55,3%`, `n = 141`)**, **Informatics Engineering (`54,1%`, `n = 170`)**, dan **Management (evening attendance) (`50,7%`, `n = 268`)**, jauh dibandingkan **Nursing (`15,4%`, `n = 766`)**. Pada prodi sejenis, kelas malam juga mencatat *dropout* lebih tinggi dibanding kelas reguler (*Management*: `50,7%` vs `35,3%`; *Social Service*: `33,0%` vs `18,3%`).
- **Distribusi Risiko Mahasiswa Aktif (`Enrolled`):** memetakan hasil prediksi model utama terhadap **794 mahasiswa aktif**, yaitu **318 mahasiswa risiko tinggi (`>=60%`, 40,05%)**, **203 risiko sedang (`30–60%`, 25,57%)**, dan **273 risiko rendah (`<30%`, 34,38%)**.
- **Proporsi Status Berdasarkan Faktor Finansial & Jadwal Kuliah:** menunjukkan bahwa mahasiswa dengan pembayaran UKT menunggak mencatat *dropout* **86,6%** (vs lancar **24,7%**), status utang (*Debtor*) **62,0%** (vs bukan *debtor* **28,3%**), non-beasiswa **38,7%** (vs penerima beasiswa **12,2%**), dan kelas malam **42,9%** (vs kelas siang **30,8%**).
- **Dropout Rate per Kelompok Usia:** mengungkap kecenderungan kenaikan tajam pada usia masuk yang lebih tua. Kelompok usia **17–19 tahun** mencatat *dropout* **21,0%** dan **20–22 tahun** sebesar **25,9%**, lalu meningkat ke **43,4%** pada usia **23–25 tahun**, mencapai puncak **59,8%** pada usia **26–30 tahun**, dan tetap di atas **50%** untuk seluruh kelompok usia `>= 26` tahun.
- **Rata-Rata Performa Akademik (Sem 1 & 2):** membandingkan capaian Semester 1 dan Semester 2 antarstatus. Rata-rata mata kuliah lulus mahasiswa `Graduate` stabil tinggi (**6,23** di Sem 1; **6,18** di Sem 2) dengan nilai rata-rata **12,64** dan **12,70**, sementara mahasiswa `Enrolled` berada di **4,32** dan **4,06** (nilai **11,13** dan **11,12**). Sebaliknya, mahasiswa `Dropout` hanya lulus rata-rata **2,55** MK (Sem 1) dan **1,94** MK (Sem 2) dengan penurunan nilai rata-rata dari **7,26** ke **5,90**.
- **Filter Interaktif:** memudahkan manajemen menyaring tampilan berdasarkan **Program Studi**, **Status**, **Jadwal** (*Kelas Siang* / *Kelas Malam*), dan **Kelompok Usia** untuk mengevaluasi segmen spesifik.

---

## Menjalankan Sistem Machine Learning

Prototype sistem peringatan dini berbasis **Streamlit** telah dipublikasikan dan dapat diakses langsung secara daring:

- **Tautan Aplikasi (Live):** https://deteksi-dini-dropout-mahasiswa.streamlit.app/

**Menjalankan prototype secara lokal dari folder submission:**

```bash
source .venv/bin/activate        # Windows: .venv\Scripts\activate
streamlit run app.py
```

**Format input dan output:**
- **Tab Simulasi Mahasiswa (Input Individu):** form interaktif berisi status finansial/beasiswa, performa akademik Semester 1 (dan Semester 2 untuk mode lengkap), serta profil/pendaftaran (tersedia 3 tombol contoh profil cepat: *Risiko Tinggi*, *Risiko Sedang*, dan *Risiko Rendah*). Input kategorikal memakai *dropdown* berlabel mudah dibaca, sedangkan kesesuaian nama dan urutan kolom divalidasi otomatis terhadap `model.feature_names_in_`. Output berupa *gauge* skor probabilitas *dropout* (`0%–100%`), kategori risiko (**Rendah `<30%`**, **Sedang `30%–59%`**, **Tinggi `>=60%`**), rekomendasi tindak lanjut kontekstual, simulasi perubahan *what-if*, serta grafik kontribusi faktor terkuat pada profil tersebut.
- **Tab Analisis Batch (Input Massal CSV):** menerima unggahan file `.csv` berformat `data.csv` (pemisah `;` atau `,` terdeteksi otomatis) atau menggunakan tombol **Gunakan data.csv bawaan**. Output berupa 5 kartu KPI, 3 kartu ringkasan cepat, 4 grafik interaktif, tabel daftar prioritas tindak lanjut (hingga 200 baris teratas di layar dengan kotak pencarian), serta tombol **Download CSV Hasil** (`hasil_prediksi_dropout_jaya_jaya_institut.csv`).
- **Tab Insight Model:** menyajikan ringkasan kinerja model, perbandingan mode deteksi dini vs evaluasi lengkap, grafik faktor finansial dan kelulusan MK Semester 1, grafik koefisien utama model, panduan tindak lanjut 3 tingkat risiko, serta panel detail teknis dan *confusion matrix*.

**Ringkasan deployment Streamlit Community Cloud:**
Aplikasi di-deploy melalui GitHub repositori `analisis-retensi-mahasiswa` (branch `main`, *main file path* `app.py`) dengan versi library dipin di `requirements.txt` (termasuk `scikit-learn==1.6.1` agar sesuai dengan berkas `.joblib`). Pembaruan dilakukan dengan mengunggah perubahan ke branch `main`, lalu memilih *Reboot app* di Streamlit Community Cloud jika diperlukan.

### Model Machine Learning dan Evaluation

**Model terpilih:** `Logistic Regression` (regularisasi L2, `C=0.5`) dalam satu `Pipeline` (`ColumnTransformer` dengan `StandardScaler` untuk fitur numerik dan `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` untuk fitur kategorikal `Marital_status`, `Application_mode`, dan `Course`).

- **Alasan pemilihan:** dibandingkan terhadap 7 kandidat (3 varian `Logistic Regression`, `Extra Trees`, `Random Forest`, dan 2 varian `Gradient Boosting`) menggunakan `5-fold Stratified Cross-Validation` pada `2.904` data latih berlabel. `Logistic Regression (C=0.5)` dipilih karena memiliki keseimbangan terbaik antara performa data uji (`Test AUC` **0,9767**), kalibrasi probabilitas (`Brier Score` **0,0513**, setara `C=0.2`), interpretabilitas koefisien, dan stabilitas generalisasi (`CV AUC` **0,9462 ± 0,0097**, selisih `Train–CV AUC` hanya **0,0086**). Sebagai pembanding, `Extra Trees (300, leaf=2)` mencatat `CV AUC` tertinggi (**0,9527**), tetapi memiliki selisih `Train–CV AUC` jauh lebih besar (**0,0451**), sedangkan `Logistic Regression (C=1.0)` hanya unggul tipis **0,0003** pada `F1-Score` (**0,9158** vs **0,9155**).
- **Pendekatan biner vs 3-kelas:** pada *benchmark* 3-kelas menggunakan `Gradient Boosting` (885 data uji), akurasi hanya mencapai **76,61%** (`Macro F1` **0,6946**) dengan performa terendah pada kelas `Enrolled` (`F1` **0,4523** dibanding `Dropout` **0,7756** dan `Graduate` **0,8559**). Oleh karena itu, `794` mahasiswa `Enrolled` dikeluarkan dari pelatihan karena status akhirnya belum final, lalu diprediksi menggunakan model biner (`3.630` data berlabel: `2.904` latih, `726` uji, *stratified split* 80:20).
- **Lokasi berkas model:** `model/model_dropout.joblib` (Evaluasi Lengkap Sem 1 & 2) dan `model/model_sem1_early.joblib` (Deteksi Dini Sem 1 saja), dilengkapi `model/model_metadata.json`.

**Hasil evaluasi pada data uji asli (`726` mahasiswa: `442` Graduate, `284` Dropout; tanpa *resampling*), ambang `0,50`:**

| Metrik (Kelas Dropout) | Model Utama (`Sem 1 & 2`) | Model Deteksi Dini (`Sem 1`) |
| :--- | :---: | :---: |
| **5-Fold CV ROC-AUC (Data Latih)** | 0,9462 ± 0,0097 | 0,9319 ± 0,0068 |
| **Recall** | 0,9155 | 0,8627 |
| **Precision** | 0,9155 | 0,8627 |
| **F1-Score** | 0,9155 | 0,8627 |
| **ROC-AUC** | 0,9767 | 0,9503 |
| **PR-AUC** | 0,9752 | 0,9453 |
| **Accuracy** | 0,9339 | 0,8926 |
| **Brier Score** | 0,0513 | 0,0786 |
| **Confusion Matrix (`TN, FP / FN, TP`)** | `418, 24 / 24, 260` | `403, 39 / 39, 245` |
| **Recall / Precision pada Ambang `0,30`** | 0,9613 / 0,8223 | 0,9085 / 0,7771 |
| **Recall / Precision pada Ambang `0,60`** | 0,8803 / 0,9470 | — |

**Arti metrik bagi institusi:**
- Pada ambang `0,50`, model utama berhasil mendeteksi **260 dari 284 mahasiswa** yang benar-benar *dropout* (sekitar **9 dari 10 mahasiswa dropout**), sekaligus sekitar **9 dari 10 mahasiswa** yang ditandai berisiko memang mengalami *dropout* (`24` mahasiswa lulus ikut ditandai sebagai *false positive*, dan `24` mahasiswa *dropout* terlewat sebagai *false negative*).
- Bila digunakan untuk skrining awal dengan ambang `0,30`, model utama menjaring sekitar **96%** (`0,9613`) kasus *dropout* dengan konsekuensi meningkatnya jumlah mahasiswa yang perlu ditinjau (`Precision` **0,8223**). Sementara model deteksi dini Semester 1 menjaring sekitar **91%** (`0,9085`) kasus *dropout* pada ambang `0,30` (`Precision` **0,7771**).
- Skor probabilitas dipakai semata-mata sebagai **daftar prioritas bimbingan, konseling, remedial, dan evaluasi bantuan finansial**, bukan sebagai keputusan otomatis maupun sanksi akademik.

**Titik waktu penggunaan model:**
- **Model Deteksi Dini (`model_sem1_early.joblib`):** digunakan segera setelah nilai **Semester 1** tersedia (menggunakan data pendaftaran + fitur Semester 1) agar intervensi dapat dimulai sebelum mahasiswa masuk Semester 2.
- **Model Evaluasi Lengkap (`model_dropout.joblib`):** digunakan setelah nilai **Semester 1 dan Semester 2** tersedia untuk pemetaan prioritas intervensi tahun akademik berikutnya secara lebih presisi.

**Hasil prediksi mahasiswa aktif (`Enrolled`, `n = 794`, tidak ikut dilatih):**
- **Risiko Tinggi (`>=60%`):** `318` mahasiswa (`40,05%`)
- **Risiko Sedang (`30–60%`):** `203` mahasiswa (`25,57%`)
- **Risiko Rendah (`<30%`):** `273` mahasiswa (`34,38%`)
- Secara total, **521 mahasiswa (`65,62%`)** berada pada kategori risiko tinggi dan sedang yang perlu menjadi perhatian prioritas tim akademik.

**Interpretasi fitur utama:**
Fitur yang paling berkontribusi menaikkan skor prediksi *dropout* pada koefisien model mencakup kategori program studi dan jalur pendaftaran tertentu, jumlah kegagalan mata kuliah, status *debtor*, serta jumlah SKS yang dikreditkan di Semester 1. Sebaliknya, fitur yang paling berkontribusi menurunkan risiko meliputi rasio kelulusan mata kuliah, kelancaran pembayaran UKT, serta beberapa kategori program studi dan jalur pendaftaran. Nilai koefisien ini mencerminkan asosiasi statistik dalam prediksi, bukan bukti hubungan sebab-akibat.

**Batasan model:**
- **Ukuran data uji dan acuan konservatif:** evaluasi akhir dilakukan pada `726` mahasiswa data uji; karena selisih fluktuasi sampel, `CV AUC` sekitar `0,946` digunakan sebagai acuan konservatif performa model utama pada data baru.
- **Status `Enrolled` belum final:** prediksi pada `794` mahasiswa aktif belum dapat diverifikasi terhadap hasil akhir kelulusan hingga masa studi mereka selesai.
- **Anomali kurikulum Prodi 171:** seluruh **180 mahasiswa (4,07%)** dengan `0` MK diambil pada kedua semester berasal dari *Animation and Multimedia Design* (`Course 171`: `77` *Dropout* / `42,78%`, `75` *Graduate* / `41,67%`, `28` *Enrolled* / `15,56%`). Aplikasi memunculkan peringatan khusus agar kondisi ini diverifikasi manual ke bagian akademik.
- **Kalibrasi ambang dan evaluasi berkala:** perbandingan ambang alternatif (`0,30` dan `0,60`) pada notebook dievaluasi di data uji, sehingga untuk penerapan operasional disarankan memvalidasi ulang ambang menggunakan validasi silang atau data angkatan baru. Model juga perlu dievaluasi dan dilatih ulang secara berkala mengikuti perubahan kurikulum maupun karakteristik mahasiswa.

---

## Conclusion

Berdasarkan analisis terhadap **4.424 data historis mahasiswa**, visualisasi **Looker Studio**, dan pemodelan *machine learning*, berikut jawaban atas keempat permasalahan bisnis Jaya Jaya Institut:

1. **Tingkat Dropout Mahasiswa:** tercatat sebanyak **1.421 mahasiswa *dropout* (`32,12%`)**, **2.209 mahasiswa lulus (`49,93%`)**, dan **794 mahasiswa masih aktif (`17,95%`)**. Artinya, hampir 1 dari 3 mahasiswa dalam dataset historis mengalami putus studi.
2. **Faktor Utama yang Berkaitan dengan Risiko Dropout:**
   - **Kondisi Finansial:** mahasiswa dengan UKT menunggak mencatat tingkat *dropout* **86,6%** (vs **24,7%** pada UKT lancar; sekitar **3,5×** lebih tinggi), mahasiswa berstatus *debtor* mencatat **62,0%** (vs **28,3%** pada bukan *debtor*; **2,19×**), dan mahasiswa non-beasiswa mencatat **38,7%** (vs **12,2%** pada penerima beasiswa; **3,18×** lebih tinggi).
   - **Performa Akademik Semester Awal:** rasio kelulusan MK Semester 1 berkaitan erat dengan retensi. Mahasiswa yang hanya lulus `0–30%` MK mencatat *dropout* **88,3%** (`n = 674`), turun menjadi **58,8%** pada rentang `31–60%` (`n = 480`), **30,7%** pada rentang `61–85%` (`n = 907`), dan hanya **8,7%** pada rentang `86–100%` (`n = 2.183`). Rata-rata mata kuliah lulus mahasiswa `Dropout` pun jauh lebih rendah dari `Graduate` (`2,55` vs `6,23` di Sem 1; `1,94` vs `6,18` di Sem 2), disertai penurunan rata-rata nilai dari `7,26` ke `5,90`.
   - **Perbedaan Antarprogram Studi dan Jadwal Kuliah:** tingkat *dropout* sangat bervariasi antarprodi—tertinggi (pada sampel cukup besar) di **Equinculture (`55,3%`)**, **Informatics Engineering (`54,1%`)**, dan **Management (evening attendance) (`50,7%`)**, dibandingkan **Nursing (`15,4%`)**. Pada prodi yang memiliki dua jadwal, kelas malam mencatat tingkat *dropout* lebih tinggi (*Management*: `50,7%` vs `35,3%`; *Social Service*: `33,0%` vs `18,3%`). *Biofuel Production Technologies* mencatat `66,7%`, tetapi hanya berjumlah `12` mahasiswa sehingga perlu interpretasi hati-hati.
   - **Faktor Usia Saat Mendaftar:** risiko *dropout* meningkat tajam mulai usia `23–25` tahun (**43,4%** dibanding **25,9%** pada usia `20–22` tahun), memuncak di usia **26–30 tahun (`59,8%`, sekitar `2,85×` lebih tinggi dibanding usia `17–19` tahun sebesar `21,0%`)**, dan tetap di atas **50%** untuk seluruh kelompok usia `>= 26` tahun.
   - **Profil Risiko Tertinggi:** secara keseluruhan, risiko *dropout* tertinggi berkaitan dengan kombinasi tunggakan UKT/status *debtor*, ketiadaan beasiswa, rendahnya rasio kelulusan MK di semester awal (`<= 60%`), usia masuk `>= 26` tahun, perkuliahan kelas malam, serta program studi dengan tingkat putus studi tinggi.
3. **Visibilitas Pemantauan Terpusat:** dashboard **Looker Studio** (*JAYA JAYA INSTITUT - Monitoring Retensi & Risiko Dropout*) telah menyediakan ringkasan KPI, distribusi risiko mahasiswa aktif, perbandingan antarprodi, faktor finansial & jadwal kuliah, kelompok usia, serta performa akademik dalam satu tampilan terpadu.
4. **Kesiapan Sistem Deteksi Dini:** model terpilih `Logistic Regression (L2, C=0.5)` mencapai `PR-AUC` **0,9752**, `ROC-AUC` **0,9767**, serta `Recall` **0,9155** pada ambang `0,50` (**0,9613** pada ambang `0,30`) untuk evaluasi lengkap Semester 1 & 2, dan `Recall` **0,9085** pada ambang `0,30` (`PR-AUC` **0,9453**) untuk deteksi dini Semester 1. Melalui prediksi pada **794 mahasiswa `Enrolled`**, teridentifikasi **318 mahasiswa berisiko tinggi** dan **203 berisiko sedang** yang dapat langsung diprioritaskan menggunakan aplikasi Streamlit di https://deteksi-dini-dropout-mahasiswa.streamlit.app/.

*Catatan: Seluruh persentase dan koefisien menunjukkan keterkaitan historis pada data, bukan bukti hubungan sebab-akibat langsung.*

### Rekomendasi Action Items

- **Intervensi Finansial Proaktif:** prioritaskan koordinasi antara bagian keuangan dan dosen wali bagi mahasiswa yang menunggak UKT (`86,6%` *dropout*), berstatus *debtor* (`62,0%`), atau berstatus non-beasiswa dengan skor risiko `>= 45%` untuk menawarkan skema cicilan, penundaan, restrukturisasi tunggakan, atau peninjauan ulang bantuan biaya studi.
- **Skrining Dini Setiap Akhir Semester 1:** jalankan pemetaan massal pada tab **Analisis Batch (CSV)** menggunakan model **Deteksi Dini (Sem 1)** dengan ambang awal `30%`, agar mahasiswa dengan rasio kelulusan MK `<= 60%` atau memiliki mata kuliah tanpa evaluasi dapat segera memperoleh bimbingan sebelum memasuki Semester 2.
- **Pendampingan Terarah pada Segmen Berisiko Tinggi:** terapkan dukungan belajar tambahan, fleksibilitas penjadwalan, dan pemantauan lebih rapat pada program studi dengan *dropout* tinggi (*Equinculture*, *Informatics Engineering*, *Management evening*), kelas malam, serta mahasiswa berusia `>= 26` tahun.
- **Tindak Lanjut Berjenjang Sesuai 3 Tingkat Risiko:** gunakan skor risiko dari aplikasi Streamlit untuk mengatur prioritas layanan—pemantauan rutin untuk risiko **Rendah (`<30%`)**, *mentoring* preventif dan cek kesiapan biaya untuk risiko **Sedang (`30%–59%`)**, serta konseling intensif, remedial, dan opsi bantuan finansial untuk risiko **Tinggi (`>=60%`)**.
- **Verifikasi Manual Prodi 171 & Evaluasi Ulang Berkala:** konfirmasi secara manual ke bagian akademik sebelum menindaklanjuti mahasiswa *Animation and Multimedia Design* (`Course 171`) atau data dengan `0` MK diambil, perbarui data dashboard Looker Studio secara rutin, serta jadwalkan validasi ulang ambang dan pelatihan ulang model saat hasil akhir kelulusan angkatan baru tersedia.
