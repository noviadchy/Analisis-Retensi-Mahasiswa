# Proyek Akhir: Menyelesaikan Permasalahan Perusahaan Edutech

## Business Understanding

**Jaya Jaya Institut** merupakan perguruan tinggi yang berdiri sejak tahun 2000 dan telah mencetak banyak lulusan bereputasi baik. Meski demikian, institusi ini masih menghadapi tantangan dalam mempertahankan mahasiswa hingga lulus. Tingkat *dropout* mahasiswa tercatat tinggi, yakni mencapai **32,12%** (**1.421** dari **4.424** mahasiswa pada dataset historis). Meskipun institusi telah memiliki data demografi, jalur pendaftaran, performa akademik semester 1 dan 2, hingga status pembayaran UKT dan beasiswa, tim akademik belum memiliki alat pemantauan visual maupun sistem prediksi terpadu untuk membaca pola *dropout* secara menyeluruh dan mengidentifikasi mahasiswa berisiko lebih awal.

**Tujuan bisnis proyek ini** adalah membantu manajemen, program studi, dan tim konselor akademik untuk:
1. Mengidentifikasi faktor-faktor utama (akademik, finansial, dan demografis) yang berkaitan dengan tingginya tingkat *dropout* mahasiswa.
2. Menyediakan *dashboard* pemantauan interaktif agar distribusi risiko dan segmen mahasiswa bermasalah dapat dievaluasi dengan cepat.
3. Membangun sistem peringatan dini (*early-warning system*) berbasis *machine learning* agar konseling, remedial, dan bantuan finansial dapat diberikan secara proaktif dan tepat sasaran.

### Permasalahan Bisnis

Permasalahan bisnis utama yang perlu diselesaikan dalam proyek ini meliputi:

1. **Tingginya angka *dropout* mahasiswa** yang mencapai **32,12%** (**1.421** dari **4.424** mahasiswa) pada dataset sehingga perlu segera ditekan agar keberhasilan studi tetap terjaga.
2. **Belum terpetakannya faktor utama yang berkaitan dengan risiko *dropout***, seperti keterlambatan pembayaran UKT, status tunggakan (*debtor*), kepemilikan beasiswa, rasio kelulusan mata kuliah pada semester pertama, serta perbedaan antarprogram studi.
3. **Belum tersedianya visibilitas pemantauan terpusat** yang memudahkan manajemen dan program studi mengevaluasi tren risiko dari berbagai sudut pandang secara interaktif.
4. **Belum adanya mekanisme deteksi dini** untuk memetakan tingkat risiko pada **794 mahasiswa aktif (`Enrolled`)** maupun data angkatan baru sehingga tim akademik kesulitan menentukan prioritas bimbingan.

**Dampak apabila permasalahan terus berlanjut:**
* **Penurunan reputasi akademik dan akreditasi:** tingginya rasio putus studi dan rendahnya tingkat kelulusan tepat waktu berpotensi melemahkan kepercayaan calon mahasiswa dan pemangku kepentingan.
* **Inefisiensi operasional dan pendapatan:** institusi kehilangan potensi pemasukan biaya kuliah sekaligus biaya akuisisi serta layanan akademik yang telah dikeluarkan di awal masa studi.
* **Beban berlebih pada dosen wali dan layanan konseling:** tanpa pemetaan prioritas, tim akademik harus menangani banyak mahasiswa secara reaktif saat masalah akademik atau tunggakan sudah terlambat ditangani.
* **Dampak langsung bagi mahasiswa:** kegagalan menyelesaikan studi menghambat prospek karier dan meningkatkan beban finansial mahasiswa beserta keluarganya.

### Cakupan Proyek

Ruang lingkup pekerjaan yang dilakukan untuk membantu menyelesaikan permasalahan bisnis tersebut mencakup:

1. **Audit Kualitas Data dan Analisis Data Eksploratif (EDA):** pemeriksaan kualitas data, pemetaan kode kategorikal (program studi, jalur pendaftaran, dan status pernikahan) menjadi label yang mudah dibaca, serta identifikasi pola *dropout* historis.
2. **Rekayasa Fitur dan Pemodelan *Machine Learning*:** pembangunan *pipeline* fitur turunan dan pelatihan model klasifikasi biner (`Dropout` vs `Graduate` pada **3.630** data berlabel akhir), lengkap dengan model **Deteksi Dini (Semester 1 saja)** serta pembanding multi-algoritma (`Logistic Regression`, `Extra Trees`, `Random Forest`, `Gradient Boosting`). Model akhir yang diintegrasikan ke aplikasi adalah **Logistic Regression (regularisasi L2, `C=0.5`)**.
3. **Pemetaan Risiko Mahasiswa Aktif:** penerapan model untuk mengidentifikasi tingkat risiko pada **794 mahasiswa aktif (`Enrolled`)** dan menyiapkan skema prediksi massal berbasis CSV.
4. **Pembuatan *Business Dashboard*:** pengembangan *dashboard* interaktif di **Looker Studio** menggunakan `data/student_data_clean.csv` untuk pemantauan manajerial dan program studi.
5. **Pengembangan & Deployment Aplikasi Web (`app.py`):** pembangunan prototipe interaktif berbasis **Streamlit** dengan fitur simulasi individual, analisis *batch* CSV, serta *insight* model yang di-deploy ke **Streamlit Community Cloud**.
6. **Perumusan Kesimpulan dan Rekomendasi:** penyusunan temuan utama dan *action items* terukur bagi Jaya Jaya Institut.

### Persiapan

**Sumber data:**

Dataset yang digunakan adalah **Students' Performance** dari UCI Machine Learning Repository (*Realinho et al., 2021* — https://doi.org/10.24432/C5MC89):

* `data.csv` — dataset awal (**4.424 baris × 37 kolom**), terdiri atas **1.421 mahasiswa `Dropout`** (**32,12%**), **±2.209 mahasiswa `Graduate`** (**49,93%**), dan **794 mahasiswa aktif `Enrolled`** (**17,95%**).
* `data/student_data_clean.csv` — dataset hasil pembersihan dan pengayaan label untuk sumber data **Looker Studio**.
* `hasil_prediksi_dropout_jaya_jaya_institut.csv` — berkas hasil unduhan prediksi *batch* dari tab **Analisis Batch (CSV)** di aplikasi Streamlit.

| File Dataset | Digunakan di | Fungsi |
| :--- | :--- | :--- |
| `data.csv` | Notebook pelatihan & tab *Analisis Batch* `app.py` | Data mentah untuk pelatihan dan input prediksi *batch* (opsional sebagai dataset bawaan) |
| `data/student_data_clean.csv` | Looker Studio | Sumber visualisasi *dashboard* pemantauan manajemen |
| `hasil_prediksi_dropout_jaya_jaya_institut.csv` | Output aplikasi Streamlit | Hasil prediksi risiko *batch* yang dapat diunduh pengguna |

**Prasyarat & Instalasi (Setup Environment):**

Pastikan **Python versi 3.11–3.13** sudah terpasang di komputermu (direkomendasikan **Python 3.12**, karena rilis terbaru Streamlit sudah menghentikan dukungan Python 3.10, `scikit-learn==1.6.1` mendukung Python 3.9–3.13, dan Python 3.12 merupakan versi default **Streamlit Community Cloud**). Cek versi Python dengan menjalankan:

```bash
python --version
```

1. **Unduh repositori atau ekstrak berkas proyek:**
   * Buka repositori GitHub `analisis-retensi-mahasiswa`, klik tombol **Code → Download ZIP**, lalu ekstrak ke lokasi pilihanmu (atau ekstrak berkas ZIP proyek secara langsung).
   * Buka folder hasil ekstraksi di **VS Code** (**File → Open Folder...**), lalu buka terminal terintegrasi melalui **Terminal → New Terminal** agar direktori aktif langsung berada di dalam folder proyek.
   * Alternatif tanpa VS Code:
     * **Windows:** buka folder proyek di File Explorer, klik *address bar*, ketik `powershell` (atau `cmd`), lalu tekan **Enter**.
     * **macOS:** klik kanan folder proyek di Finder, lalu pilih **New Terminal at Folder**.
     * **Linux:** klik kanan di dalam folder proyek, lalu pilih **Open in Terminal**.

2. ***(Opsional)* Buat dan aktifkan *virtual environment*:**

   **Menggunakan `venv` bawaan Python:**
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS/Linux:
   source .venv/bin/activate
   ```

   **Atau menggunakan Conda:**
   ```bash
   conda create --name jaya-dropout python=3.12 -y
   conda activate jaya-dropout
   ```

3. **Pasang seluruh dependensi aplikasi:**

```bash
pip install -r requirements.txt
```

Isi `requirements.txt` yang digunakan untuk menjalankan `app.py` dan deployment **Streamlit Community Cloud**:

```text
streamlit>=1.52.0
plotly>=5.18.0,<7.0.0
numpy>=1.26.0,<2.5.0
pandas>=2.0.0,<3.0.0
scipy>=1.13.0
scikit-learn==1.6.1
joblib>=1.3.2
```

Dependensi yang digunakan dalam proyek ini meliputi:
* **Aplikasi Streamlit (`app.py`):** `streamlit`, `plotly`, `numpy`, `pandas`, serta `scikit-learn`, `scipy`, dan `joblib` (dibutuhkan untuk memuat *pipeline* model dari file `.joblib`).
* **Eksplorasi & visualisasi di notebook (opsional jika dijalankan lokal):** tambahkan `matplotlib>=3.10.0` dan `seaborn>=0.13.2` *(serta `jupyter` atau ekstensi **Jupyter** di VS Code jika dijalankan di luar Google Colab)*.

#### Struktur Folder Proyek

```text
analisis-retensi-mahasiswa/
├── model/
│   ├── model_dropout.joblib          # Model Evaluasi Lengkap (Semester 1 & 2)
│   ├── model_sem1_early.joblib       # Model Deteksi Dini (Semester 1 saja)
│   └── model_metadata.json           # Metadata fitur, mapping kode, & metrik evaluasi
├── data/
│   └── student_data_clean.csv        # Dataset bersih untuk sumber data Looker Studio
├── app.py                            # Aplikasi web interaktif Streamlit (3 tab)
├── data.csv                          # (Opsional) Dataset bawaan (atau di data/data.csv)
├── requirements.txt                  # Daftar dependensi Python (wajib di root folder)
└── README.md                         # Dokumentasi proyek
```

> `app.py` mendeteksi lokasi artefak model secara otomatis, baik di dalam subfolder `model/` maupun sejajar langsung dengan `app.py`. Untuk dataset bawaan, aplikasi juga otomatis mencari `data.csv` di *root* folder maupun di `data/data.csv`.

#### Menjalankan Aplikasi Streamlit Secara Lokal (`app.py`)

Pastikan terminal aktif berada di folder utama yang berisi `app.py`, `requirements.txt`, dan artefak model, lalu jalankan:

```bash
streamlit run app.py
```

Aplikasi akan terbuka di browser pada `http://localhost:8501` dengan **2 mode prediksi** yang dapat dipilih:

| Mode Evaluasi | Model yang Digunakan | Kapan Digunakan |
| :--- | :--- | :--- |
| **Evaluasi Lengkap (Sem 1 & 2)** | `model_dropout.joblib` | Setelah nilai Semester 1 & 2 lengkap untuk pemetaan risiko paling akurat |
| **Deteksi Dini (Sem 1)** | `model_sem1_early.joblib` | Akhir Semester 1 untuk penyaringan awal sebelum nilai Semester 2 tersedia |

Pada tab **Analisis Batch (CSV)**, pengguna dapat mengunggah file CSV berformat `data.csv` (pemisah `;` atau `,` terdeteksi otomatis) atau menekan **Gunakan data.csv bawaan**. Hasil unduhan (`hasil_prediksi_dropout_jaya_jaya_institut.csv`) menambahkan kolom berikut:

| Kolom Output | Keterangan |
| :--- | :--- |
| `Program_Studi` | Nama program studi hasil pemetaan dari kode `Course` |
| `Probabilitas_Dropout` | Probabilitas mahasiswa mengalami *dropout* (`0.0000`–`1.0000`) |
| `Skor_Risiko_Pct` | Probabilitas dalam bentuk persentase (`0.0`–`100.0`) |
| `Kategori_Risiko` | `Rendah` (`< 30%`), `Sedang` (`30% – 59%`), `Tinggi` (`>= 60%`) |
| `Rasio_Lulus_MK` | Persentase mata kuliah lulus (gabungan Sem 1 & 2 atau Sem 1 saja) |
| `Status_UKT` | Label status pembayaran UKT (`Lancar` atau `Menunggak`) |

#### Deployment ke GitHub & Streamlit Community Cloud

Proyek ini di-deploy menggunakan alur **upload file langsung ke GitHub** yang terhubung ke **Streamlit Community Cloud**:

1. **Upload file proyek ke GitHub:**
   * Buka repositori `analisis-retensi-mahasiswa` di GitHub, lalu klik **Add file → Upload files**.
   * Unggah `app.py`, `requirements.txt`, `README.md`, `data.csv` (opsional), serta ketiga artefak model (`model_dropout.joblib`, `model_sem1_early.joblib`, dan `model_metadata.json` — di dalam folder `model/` atau langsung di *root* folder).
   * Pastikan **`requirements.txt`** berada di ***root* folder** repositori (sejajar dengan `app.py`) agar dependensi terinstal otomatis, lalu klik **Commit changes**.
2. **Hubungkan ke Streamlit Community Cloud:**
   * Buka [share.streamlit.io](https://share.streamlit.io/), masuk dengan akun GitHub, dan izinkan akses ke repositori `analisis-retensi-mahasiswa`.
3. **Buat dan deploy aplikasi:**
   * Klik **Create app** di pojok kanan atas → pilih **Yup, I have an app**.
   * Isi konfigurasi deployment:
     * **Repository:** repositori GitHub `analisis-retensi-mahasiswa`
     * **Branch:** `main`
     * **Main file path:** `app.py`
     * **App URL (opsional):** `deteksi-dini-dropout-mahasiswa`
   * Klik **Advanced settings** jika ingin memilih versi Python secara manual (**default Streamlit Community Cloud: Python 3.12**), lalu klik **Save**.
   * Klik **Deploy** dan tunggu proses instalasi dependensi selesai hingga aplikasi aktif di **[https://deteksi-dini-dropout-mahasiswa.streamlit.app/](https://deteksi-dini-dropout-mahasiswa.streamlit.app/)**.
4. **Memperbarui aplikasi:**
   * Setiap file yang diperbarui dan diunggah ulang ke branch `main` di GitHub akan memperbarui aplikasi secara otomatis. Log *build*, *error*, dan tombol **Reboot app** dapat diakses lewat menu **Manage app** di pojok kanan bawah aplikasi.

#### Troubleshooting

* **`ModuleNotFoundError: No module named 'plotly'` di Streamlit Cloud:** Pastikan `plotly>=5.18.0,<7.0.0` dan `streamlit>=1.52.0` sudah tercantum di `requirements.txt` yang berada di *root* folder repositori (bukan hanya daftar library notebook), lalu klik **Manage app → Reboot app**.
* **`python` tidak dikenali (Windows):** Ganti perintah dengan `py`, misalnya `py --version` atau `py -m streamlit run app.py`.
* **Kendala kompatibilitas versi Python (`3.10`):** Gunakan **Python 3.11–3.13** (direkomendasikan **3.12**) agar kompatibel dengan rilis Streamlit terbaru maupun `scikit-learn==1.6.1`. Di Streamlit Community Cloud, versi Python tidak dapat diubah di tempat setelah *deploy* — jika perlu diganti, hapus *app* lama lalu *deploy* ulang lewat **Advanced settings**.
* **Gagal memuat artefak model (`FileNotFoundError`):** Pastikan `model_dropout.joblib`, `model_sem1_early.joblib`, dan `model_metadata.json` berada dalam satu folder yang sama — baik di dalam subfolder `model/` maupun langsung sejajar dengan `app.py`.
* **`InconsistentVersionWarning` (`scikit-learn`):** Pastikan versi `scikit-learn==1.6.1` dan `joblib>=1.3.2` di `requirements.txt` sama dengan versi lingkungan saat mengekspor artefak model.

---

## Business Dashboard

Pemantauan faktor risiko *dropout* dan pemetaan prioritas mahasiswa disediakan melalui **Dashboard Looker Studio** (berbasis `data/student_data_clean.csv`) serta aplikasi web interaktif **Streamlit** yang sudah aktif secara publik.

* **Tautan aplikasi & dashboard Streamlit (Live):** [https://deteksi-dini-dropout-mahasiswa.streamlit.app/](https://deteksi-dini-dropout-mahasiswa.streamlit.app/)
* **Filter interaktif (Tab *Analisis Batch*):** mode model (`Evaluasi Lengkap` / `Deteksi Dini`), ambang prioritas intervensi (`20%–70%`, *default* `30%`), `Kategori Risiko` (`Tinggi`, `Sedang`, `Rendah`), `Program Studi`, serta kotak pencarian tabel prioritas.

### Ringkasan Komponen Aplikasi & Visualisasi

| Bagian Aplikasi | Deskripsi Komponen & Visualisasi | Nilai Acuan Data Historis (`4.424` Mahasiswa) |
| :--- | :--- | :--- |
| **Tab 1 — Simulasi Mahasiswa** | Mode evaluasi ganda, 3 tombol profil cepat (`Risiko Tinggi`, `Sedang`, `Rendah`), *gauge* skor risiko, rekomendasi intervensi kontekstual, simulasi cepat *what-if*, dan grafik faktor terkuat pada profil | Ambang risiko: `<30%` Rendah · `30%–59%` Sedang · `>=60%` Tinggi |
| **Tab 2 — Analisis Batch: KPI & Ringkasan** | 5 *KPI card* (`Total`, `Risiko Tinggi`, `Perlu Alert`, `Risiko Rendah`, `Rata-Rata Risiko`) dan 3 kartu ringkasan cepat (Prodi beban tertinggi, proporsi tunggakan UKT, catatan Prodi 171) | *Default* ambang prioritas intervensi: `>=30%` |
| **Tab 2 — Analisis Batch: 4 Grafik Interaktif** | Histogram distribusi skor risiko, batang horizontal *Top 10 Program Studi* (jumlah/persentase risiko tinggi), donat komposisi kategori risiko, dan *scatter plot* rasio kelulusan MK vs skor risiko | Dilengkapi tombol **Download CSV Hasil** dan tabel prioritas (hingga 200 baris teratas di layar) |
| **Tab 3 — Insight Model: Performa & Komparasi** | 4 *KPI card* keandalan model, grafik batang perbandingan *Deteksi Dini (Sem 1)* vs *Evaluasi Lengkap (Sem 1 & 2)*, tabel metrik lengkap, dan *confusion matrix* kedua model | Algoritma: `Logistic Regression (L2, C=0.5)` |
| **Tab 3 — Insight Model: Finansial** | Diagram batang horizontal tingkat *dropout* menurut status UKT, status *debtor*, dan penerima beasiswa | UKT menunggak `86,6%` vs lancar `24,7%` · *Debtor* `62,0%` vs `28,3%` · Beasiswa `12,2%` vs `38,7%` |
| **Tab 3 — Insight Model: Kelulusan MK Sem 1** | Diagram batang tingkat *dropout* berdasarkan rentang persentase mata kuliah lulus di Semester 1 | `0–30%`: `88,3%` · `31–60%`: `58,8%` · `61–85%`: `30,7%` · `86–100%`: `8,7%` |
| **Tab 3 — Insight Model: Faktor Global** | Grafik batang divergen koefisien utama model (*pendorong risiko* vs *faktor pelindung*) dengan pemilih mode evaluasi | Mengecualikan indikator teknis `Zero_enrolled_flag` dan `Course_171` |

**Catatan pembacaan angka:**
* Persentase status keseluruhan pada data historis (`4.424` mahasiswa) terdiri atas **32,12% `Dropout`** (`1.421`), **49,93% `Graduate`** (`±2.209`), dan **17,95% `Enrolled`** (`794`).
* Pemodelan klasifikasi biner (`Dropout` vs `Graduate`) dilatih pada **3.630** data yang sudah memiliki hasil akhir terkonfirmasi, lalu diterapkan untuk memetakan risiko pada **794** mahasiswa aktif (`Enrolled`).
* Seluruh **180 mahasiswa** (`4,07%` dari total dataset) yang tercatat mengambil **0 MK** pada Semester 1 dan Semester 2 berasal dari program studi **`Animation and Multimedia Design` (kode `171`)**, sehingga indikator teknisnya disembunyikan dari grafik faktor global agar tidak disalahartikan sebagai faktor pelindung umum.

---

## Conclusion

Dari total **4.424 data mahasiswa**, tercatat sebanyak **1.421 mahasiswa *dropout* (`32,12%`)**, sekitar **2.209 lulus (`49,93%`)**, dan **794 masih aktif (`17,95%`)**. Berdasarkan eksplorasi data historis dan integrasi model **Logistic Regression (L2, `C=0.5`)**, temuan utama yang berkaitan dengan tingginya *dropout* di Jaya Jaya Institut adalah:

1. **Kondisi Finansial (Sinyal Risiko Paling Tajam):** Mahasiswa dengan pembayaran UKT menunggak mencatat tingkat *dropout* sebesar **86,6%**, sekitar **3,5× lebih tinggi** (selisih **61,8 poin persentase**) dibandingkan mahasiswa dengan UKT lancar (**24,7%**). Mahasiswa berstatus *debtor* juga mencatat *dropout* **62,0%** dibandingkan **28,3%** pada non-debtor (**2,19× lebih tinggi**).
2. **Efek Proteksi Beasiswa:** Penerima beasiswa memiliki tingkat *dropout* sebesar **12,2%**, jauh lebih rendah dibandingkan mahasiswa non-beasiswa (**38,7%** — selisih **26,5 poin persentase** atau **3,18×** lebih rendah).
3. **Momentum Kelulusan Mata Kuliah Semester 1:** Tingkat *dropout* turun drastis sebesar **79,6 poin persentase** seiring membaiknya rasio kelulusan MK di Semester 1:
   * Lulus `0–30%` MK: **88,3%** *dropout* (`674` mahasiswa)
   * Lulus `31–60%` MK: **58,8%** *dropout* (`480` mahasiswa)
   * Lulus `61–85%` MK: **30,7%** *dropout* (`907` mahasiswa)
   * Lulus `86–100%` MK: **8,7%** *dropout* (`2.183` mahasiswa)
4. **Catatan Anomali Kurikulum Prodi 171:** Seluruh **180 mahasiswa** dengan 0 MK diambil pada Semester 1 & 2 berasal dari *Animation and Multimedia Design* (kode `171`). Aplikasi menampilkan peringatan otomatis saat kondisi ini muncul agar diverifikasi manual ke bagian akademik.
5. **Kesiapan Sistem Deteksi Dini:** Dua mode model (**Evaluasi Lengkap Sem 1 & 2** dan **Deteksi Dini Sem 1**) sudah aktif di **[https://deteksi-dini-dropout-mahasiswa.streamlit.app/](https://deteksi-dini-dropout-mahasiswa.streamlit.app/)** sehingga tim akademik dapat langsung menjalankan simulasi profil individu maupun pemetaan prioritas satu angkatan lewat unggahan CSV.

**Catatan:** Angka persentase menunjukkan keterkaitan historis pada masing-masing kelompok, bukan bukti kausalitas langsung. Skor risiko model dipakai semata-mata sebagai pendukung bimbingan, konseling, remedial, dan penyaluran bantuan finansial — bukan untuk sanksi, penilaian akhir, atau diskriminasi mahasiswa.

### Rekomendasi Action Items

1. **Intervensi Finansial Proaktif (Prioritas Utama)**
   * Prioritaskan koordinasi bagian keuangan dengan mahasiswa yang menunggak UKT (`86,6%` *dropout*) atau berstatus *debtor* (`62,0%` *dropout*) untuk menawarkan skema cicilan, penundaan pembayaran, atau restrukturisasi tunggakan.
   * Tinjau ulang kelayakan beasiswa atau bantuan biaya studi bagi mahasiswa non-beasiswa yang skor risikonya mulai menyentuh `>= 45%`.

2. **Skrining Dini di Akhir Semester 1 (*Early-Warning Workflow*)**
   * Jalankan pemindaian massal pada tab **Analisis Batch (CSV)** menggunakan mode **Deteksi Dini (Sem 1)** dan ambang prioritas awal **30%** setiap akhir semester ganjil.
   * Tandai khusus mahasiswa dengan rasio kelulusan MK `<= 60%` atau yang memiliki `>= 1` mata kuliah tanpa evaluasi untuk ditindaklanjuti lebih awal sebelum memasuki Semester 2.

3. **Tindak Lanjut Berjenjang Sesuai 3 Tingkat Risiko**
   * **Risiko Rendah (`< 30%`):** lakukan pemantauan rutin berkala dan dorong keaktifan mahasiswa dalam kegiatan kampus.
   * **Risiko Sedang (`30%–59%`):** jadwalkan *mentoring* preventif di tengah semester, pantau tren nilai, dan konfirmasi kesiapan biaya kuliah.
   * **Risiko Tinggi (`>= 60%`):** lakukan intervensi segera melalui konseling dosen wali, evaluasi beban studi atau program remedial, serta penawaran opsi cicilan/beasiswa.

4. **Verifikasi Manual Khusus Prodi 171 & Kondisi 0 MK**
   * Sebelum mengambil keputusan intervensi pada mahasiswa *Animation and Multimedia Design* (kode `171`) atau data dengan 0 MK diambil, lakukan konfirmasi manual ke bagian akademik untuk memastikan kesesuaian status registrasi dan kurikulum.

5. **Pemantauan dan Evaluasi Model secara Berkala**
   * Lakukan evaluasi ulang berkala dengan mengunggah data angkatan terbaru ke aplikasi **Analisis Batch (CSV)**, mengunduh laporan prioritas, serta memperbarui sumber data **Looker Studio** agar program retensi selalu mengacu pada kondisi terkini.
   * Jadwalkan pelatihan ulang model saat data kelulusan angkatan baru sudah tersedia agar akurasi dan kalibrasi skor tetap terjaga.
