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

Ruang lingkup pekerjaan yang dilakukan untuk membantu menyelesaikan permasalahan bisnis Jaya Jaya Institut meliputi:

1. **Pemeriksaan Kualitas Data dan Analisis Awal (EDA):** memeriksa kualitas data, mengubah kode kategori menjadi keterangan yang mudah dipahami, serta mengidentifikasi pola *dropout* mahasiswa berdasarkan data historis.
2. **Persiapan Data dan Pemodelan Machine Learning:** menyiapkan fitur yang dibutuhkan dan membangun model klasifikasi `Dropout` dan `Graduate` menggunakan **3.630 data berlabel**. Pemodelan mencakup deteksi dini berdasarkan data Semester 1 dan perbandingan empat algoritma. Model yang dipilih untuk aplikasi adalah **Logistic Regression** dengan regularisasi L2 (`C=0.5`).
3. **Pemetaan Risiko Mahasiswa Aktif:** menerapkan model untuk mengidentifikasi tingkat risiko *dropout* pada **794 mahasiswa aktif (`Enrolled`)**, termasuk menyediakan fitur prediksi massal melalui file CSV.
4. **Pembuatan Business Dashboard:** membuat *dashboard* interaktif menggunakan **Looker Studio** untuk membantu manajemen dan program studi memantau kondisi serta risiko mahasiswa.
5. **Pengembangan dan Deployment Aplikasi Web:** membangun aplikasi berbasis **Streamlit** yang menyediakan simulasi prediksi individual, prediksi massal melalui CSV, dan informasi kinerja model. Aplikasi dipublikasikan melalui **Streamlit Community Cloud**.
6. **Kesimpulan dan Rekomendasi:** merangkum hasil analisis dan menyusun rekomendasi tindakan bagi Jaya Jaya Institut untuk mengurangi risiko *dropout* dan meningkatkan retensi mahasiswa.

## Persiapan dan Deployment Aplikasi

### 1. Persiapan Data dan Pemodelan

1. Buka `notebook.ipynb` melalui Google Colab.
2. Upload dataset awal `data.csv` ke notebook sebagai input untuk proses pembersihan data, analisis, rekayasa fitur, dan pelatihan model.
3. Setelah seluruh proses dijalankan, notebook menghasilkan empat file berikut:
   - `student_data_clean.csv` — dataset hasil pembersihan untuk sumber data Looker Studio.
   - `model_dropout.joblib` — model prediksi menggunakan data Semester 1 dan 2.
   - `model_sem1_early.joblib` — model deteksi dini menggunakan data Semester 1 saja.
   - `model_metadata.json` — metadata model, pemetaan fitur, dan hasil evaluasi.

### 2. Upload File ke GitHub

Setelah proses notebook selesai, siapkan file proyek yang terdiri atas:
- `app.py` — kode aplikasi berbasis Streamlit.
- `requirements.txt` — daftar library yang dibutuhkan aplikasi.
- `data.csv` — dataset awal untuk mendukung fitur prediksi batch.
- `model_dropout.joblib`, `model_sem1_early.joblib`, dan `model_metadata.json` — file hasil pemodelan.

Selanjutnya:
1. Buka repositori GitHub `analisis-retensi-mahasiswa`.
2. Klik **Add file → Upload files**.
3. Unggah seluruh file proyek tersebut sesuai struktur folder yang digunakan aplikasi.
4. Klik **Commit changes** untuk menyimpan file ke repositori.

### 3. Deployment melalui Streamlit Community Cloud

Setelah file tersedia di GitHub, lakukan deployment aplikasi:

1. Buka https://share.streamlit.io/ dan masuk menggunakan akun GitHub.
2. Klik **Create app**.
3. Isi konfigurasi berikut:
   - **Repository:** `analisis-retensi-mahasiswa`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **App URL:** `deteksi-dini-dropout-mahasiswa` (opsional).
4. Klik **Deploy** dan tunggu hingga proses instalasi dependensi dan deployment selesai.
5. Setelah berhasil, aplikasi dapat diakses melalui:

   https://deteksi-dini-dropout-mahasiswa.streamlit.app/

### 4. Memperbarui Aplikasi

Jika terdapat perubahan pada aplikasi atau file pendukung, unggah kembali file terbaru ke repositori GitHub pada branch `main` atau edit (klik ikon pensil) pada file yang ingin diubah di repositori GitHub pada branch `main`. Kemudian pada Streamlit Community Cloud, klik reboot app dan Streamlit akan mendeteksi perubahan tersebut dan memperbarui aplikasi secara otomatis.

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

---

## Conclusion

Dari total **4.424 data mahasiswa**, tercatat sebanyak **1.421 mahasiswa *dropout* (`32,12%`)**, sekitar **2.209 lulus (`49,93%`)**, dan **794 masih aktif (`17,95%`)**. Berdasarkan eksplorasi data historis dan integrasi model **Logistic Regression (L2, `C=0.5`)**, temuan utama yang berkaitan dengan tingginya *dropout* di Jaya Jaya Institut adalah:

1. **Kondisi Finansial:** Mahasiswa dengan pembayaran UKT menunggak mencatat tingkat *dropout* sebesar **86,6%**, sekitar **3,5× lebih tinggi** (selisih **61,8 poin persentase**) dibandingkan mahasiswa dengan UKT lancar (**24,7%**). Mahasiswa berstatus *debtor* juga mencatat *dropout* **62,0%** dibandingkan **28,3%** pada non-debtor (**2,19× lebih tinggi**).
2. **Efek Proteksi Beasiswa:** Penerima beasiswa memiliki tingkat *dropout* sebesar **12,2%**, jauh lebih rendah dibandingkan mahasiswa non-beasiswa sebesar **38,7%** (selisih **26,5 poin persentase** atau **3,18×** lebih rendah).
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
   * Meninjau ulang kelayakan beasiswa atau bantuan biaya studi bagi mahasiswa non-beasiswa yang skor risikonya mulai menyentuh `>= 45%`.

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
