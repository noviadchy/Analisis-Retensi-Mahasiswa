# Proyek Akhir: Menyelesaikan Permasalahan Perusahaan Edutech

## Business Understanding
Jaya Jaya Institut merupakan perguruan tinggi yang berdiri sejak tahun 2000 dan telah mencetak banyak lulusan bereputasi baik. Meski demikian, institusi ini menghadapi tingkat dropout mahasiswa yang tinggi sehingga berpotensi memengaruhi reputasi akademik, efisiensi operasional, serta keberhasilan studi mahasiswa.

### Permasalahan Bisnis
1. Tingginya angka dropout mahasiswa (32,12% atau 1.421 dari 4.424 mahasiswa pada dataset).
2. Belum tersedianya visibilitas menyeluruh terhadap faktor akademik, finansial, dan demografis utama yang memicu dropout untuk pemantauan rutin manajemen dan program studi.
3. Dibutuhkan sistem deteksi dini berbasis machine learning agar tim akademik dan konselor dapat mengidentifikasi mahasiswa berisiko secepat mungkin serta memberikan bimbingan khusus secara tepat sasaran.

### Cakupan Proyek
- Melakukan audit kualitas data, Exploratory Data Analysis (EDA), dan pemetaan kode kategorikal menjadi label yang mudah dibaca.
- Membangun pipeline rekayasa fitur dan melatih model klasifikasi biner (`Dropout` vs `Graduate` pada 3.630 data dengan hasil akhir terkonfirmasi), lengkap dengan model **Deteksi Dini (Semester 1 saja)** serta pembanding multi-algoritma (`Logistic Regression`, `Extra Trees`, `Random Forest`, `Gradient Boosting`).
- Menerapkan model untuk memetakan tingkat risiko pada **794 mahasiswa aktif (`Enrolled`)**.
- Membangun dashboard interaktif di **Looker Studio** menggunakan `data/student_data_clean.csv`.
- Mengembangkan prototipe web interaktif berbasis **Streamlit** (`app.py`) dengan dukungan prediksi individual maupun batch CSV yang di-deploy ke **Streamlit Community Cloud**.
- Menyusun kesimpulan dan rekomendasi *action items* terukur bagi Jaya Jaya Institut.

### Persiapan

**Sumber data:** Dataset Students' Performance (`data.csv`, 4.424 baris × 37 kolom, UCI Machine Learning Repository: Realinho et al., 2021 — [https://doi.org/10.24432/C5MC89](https://doi.org/10.24432/C5MC89)).

**Struktur berkas aplikasi & repositori:**
```text
analisis-retensi-mahasiswa/
├── app.py                        # Aplikasi web interaktif Streamlit
├── requirements.txt              # Dependensi Python untuk Streamlit Cloud
├── README.md                     # Dokumentasi proyek
├── data.csv                      # (Opsional) Dataset bawaan (atau di data/data.csv)
└── model/
    ├── model_dropout.joblib      # Model Evaluasi Lengkap (Semester 1 & 2)
    ├── model_sem1_early.joblib   # Model Deteksi Dini (Semester 1 saja)
    └── model_metadata.json       # Metadata fitur, mapping kode, & metrik evaluasi
```
> `app.py` otomatis mendeteksi ketiga artefak model baik di dalam subfolder `model/` maupun langsung satu folder dengan `app.py`, serta mencari `data.csv` di root folder atau di `data/data.csv`.

**Setup environment (lokal — direkomendasikan Python 3.12):**
> Versi Python diubah dari 3.10 ke **3.12** agar kompatibel dengan rilis Streamlit terbaru (yang sudah menghentikan dukungan Python 3.10) maupun `scikit-learn==1.6.1` (mendukung Python 3.9–3.13), sekaligus sesuai dengan versi default Streamlit Community Cloud.

1. Unduh repositori melalui tombol **Code → Download ZIP** di GitHub, lalu ekstrak ke folder lokal.
2. Masuk ke folder proyek dan buat environment:

   **Opsi A — Menggunakan Conda:**
   ```bash
   cd analisis-retensi-mahasiswa
   conda create --name jaya-dropout python=3.12 -y
   conda activate jaya-dropout
   pip install -r requirements.txt
   ```

   **Opsi B — Menggunakan `venv` bawaan Python:**
   ```bash
   cd analisis-retensi-mahasiswa
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS/Linux:
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

**Isi `requirements.txt` untuk aplikasi Streamlit:**
```text
streamlit>=1.52.0
plotly>=5.18.0,<7.0.0
numpy>=1.26.0,<2.5.0
pandas>=2.0.0,<3.0.0
scipy>=1.13.0
scikit-learn==1.6.1
joblib>=1.3.2
```
> Jika ingin menjalankan ulang notebook EDA/pelatihan secara lokal, instal tambahan `matplotlib>=3.10.0` dan `seaborn>=0.13.2`.

## Business Dashboard
Monitoring faktor risiko dropout dan performa mahasiswa disediakan melalui:
1. **Dashboard Looker Studio** — dibangun dari `data/student_data_clean.csv` untuk memantau distribusi status mahasiswa, faktor akademik, kondisi finansial, dan tren per program studi.
2. **Dashboard & Aplikasi Interaktif Streamlit (Live):** [https://deteksi-dini-dropout-mahasiswa.streamlit.app/](https://deteksi-dini-dropout-mahasiswa.streamlit.app/) — memuat tab **Insight Model** dan **Analisis Batch (CSV)** dengan visualisasi interaktif berbasis Plotly untuk pemantauan langsung per angkatan.

## Menjalankan Sistem Machine Learning

### Akses Langsung (Live App)
Aplikasi sudah di-deploy dan dapat langsung digunakan tanpa instalasi di:
- **URL Aplikasi:** [https://deteksi-dini-dropout-mahasiswa.streamlit.app/](https://deteksi-dini-dropout-mahasiswa.streamlit.app/)

Aplikasi menggunakan model **Logistic Regression (L2, `C=0.5`)** dalam tiga tab utama:
1. **Simulasi Mahasiswa** — Prediksi risiko dropout individu pada dua mode (*Evaluasi Lengkap Sem 1 & 2* dan *Deteksi Dini Sem 1*), tiga tombol profil contoh cepat (Risiko Tinggi, Sedang, Rendah), gauge skor risiko, rekomendasi intervensi kontekstual, simulasi cepat *what-if*, dan grafik faktor terkuat pada profil.
2. **Analisis Batch (CSV)** — Unggah CSV berformat `data.csv` (pemisah `;` atau `,` terdeteksi otomatis) atau klik **Gunakan data.csv bawaan**. Dilengkapi slider ambang prioritas intervensi (`20%–70%`, default `30%`), filter kategori risiko & program studi, 5 kartu KPI, 3 ringkasan cepat, 4 grafik interaktif, pencarian tabel prioritas, serta tombol **Download CSV Hasil** (`hasil_prediksi_dropout_jaya_jaya_institut.csv`).
3. **Insight Model** — Ringkasan performa model pada data uji, perbandingan dua mode evaluasi, analisis historis finansial dan kelulusan MK Semester 1, faktor paling berpengaruh secara global, panduan tindak lanjut 3 tingkat risiko, serta detail teknis & *confusion matrix*.

**Kategori Risiko:**
- **Rendah (`< 30%`)** — Pantau rutin secara berkala.
- **Sedang (`30% – 59%`)** — Mentoring preventif dan konfirmasi kesiapan biaya studi.
- **Tinggi (`>= 60%`)** — Intervensi segera oleh dosen wali, evaluasi beban studi/remedial, serta opsi bantuan finansial.

### Menjalankan Secara Lokal
Setelah menyelesaikan langkah **Setup environment**, jalankan:
```bash
streamlit run app.py
```
Aplikasi akan terbuka di browser pada alamat `http://localhost:8501`.

### Alur Deployment (Upload ke GitHub & Streamlit Community Cloud)
Proyek ini di-deploy langsung melalui fitur unggah file GitHub dan terhubung ke **Streamlit Community Cloud**:

1. **Upload file ke GitHub**
   - Buka repositori `analisis-retensi-mahasiswa` di GitHub, lalu klik **Add file → Upload files**.
   - Unggah `app.py`, `requirements.txt`, `README.md`, `data.csv` (opsional), dan artefak model (`model_dropout.joblib`, `model_sem1_early.joblib`, `model_metadata.json` — di root folder atau dalam folder `model/`).
   - Pastikan `requirements.txt` berada di **root folder** repositori (sejajar dengan `app.py`), lalu klik **Commit changes**.
2. **Hubungkan ke Streamlit Community Cloud**
   - Buka [https://share.streamlit.io/](https://share.streamlit.io/), login dengan akun GitHub, dan berikan akses ke repositori `analisis-retensi-mahasiswa`.
3. **Buat dan deploy aplikasi**
   - Klik **Create app** di pojok kanan atas → pilih **Yup, I have an app**.
   - Isi konfigurasi deployment:
     - **Repository:** repositori GitHub `analisis-retensi-mahasiswa`
     - **Branch:** `main`
     - **Main file path:** `app.py`
     - **App URL:** `deteksi-dini-dropout-mahasiswa`
   - Pada menu **Advanced settings**, gunakan **Python 3.12** (default Streamlit Community Cloud).
   - Klik **Deploy** dan tunggu proses instalasi dependensi hingga aplikasi aktif di [https://deteksi-dini-dropout-mahasiswa.streamlit.app/](https://deteksi-dini-dropout-mahasiswa.streamlit.app/).
4. **Pembaruan aplikasi**
   - Setiap perubahan file yang diunggah ke branch `main` di GitHub akan otomatis diperbarui di aplikasi. Log build, instalasi dependensi, dan tombol **Reboot app** tersedia melalui menu **Manage app** di pojok kanan bawah.

## Conclusion
Berdasarkan analisis 4.424 data mahasiswa (`32,12%` Dropout / 1.421 mahasiswa, `49,93%` Lulus / ±2.209 mahasiswa, dan `17,95%` Masih Aktif / 794 mahasiswa) serta pengembangan sistem deteksi dini:

1. **Kondisi finansial menjadi sinyal risiko paling tajam.** Mahasiswa dengan pembayaran UKT menunggak mencatat tingkat dropout **86,6%**, sekitar **3,5× lebih tinggi** dibandingkan mahasiswa dengan UKT lancar (**24,7%**). Mahasiswa berstatus *debtor* juga mencatat dropout **62,0%** dibanding **28,3%** pada non-debtor (**2,19× lebih tinggi**). Sebaliknya, penerima beasiswa mencatat dropout jauh lebih rendah (**12,2%**) dibanding non-beasiswa (**38,7%**, selisih **26,5 poin persentase**).
2. **Performa akademik Semester 1 sangat menentukan retensi.** Tingkat dropout menurun tajam seiring meningkatnya persentase kelulusan mata kuliah Semester 1:
   - Lulus `0–30%` MK: **88,3%** dropout (674 mahasiswa)
   - Lulus `31–60%` MK: **58,8%** dropout (480 mahasiswa)
   - Lulus `61–85%` MK: **30,7%** dropout (907 mahasiswa)
   - Lulus `86–100%` MK: **8,7%** dropout (2.183 mahasiswa)
3. **Catatan anomali data pada Prodi 171.** Seluruh **180 mahasiswa** dengan 0 MK diambil pada Semester 1 & 2 berasal dari program studi *Animation and Multimedia Design* (kode `171`), sehingga hasil prediksi untuk kondisi ini memerlukan verifikasi manual.
4. **Solusi operasional telah siap digunakan.** Dua model **Logistic Regression (L2, `C=0.5`)** — *Evaluasi Lengkap (Sem 1 & 2)* dan *Deteksi Dini (Sem 1)* — sudah terintegrasi dalam aplikasi Streamlit yang aktif untuk simulasi individu maupun pemetaan prioritas satu angkatan via unggah CSV.

### Rekomendasi Action Items
1. **Lakukan intervensi finansial proaktif** — Prioritaskan pendampingan bagian keuangan bagi mahasiswa yang menunggak UKT atau berstatus *debtor* melalui skema cicilan, penundaan pembayaran, restrukturisasi tunggakan, dan peninjauan kelayakan beasiswa.
2. **Jalankan skrining dini di akhir Semester 1** — Gunakan tab **Analisis Batch (CSV)** dengan mode **Deteksi Dini (Sem 1)** dan ambang prioritas awal **30%** setiap akhir semester ganjil untuk menjaring mahasiswa dengan kelulusan MK `<= 60%` atau yang memiliki MK tanpa evaluasi (`>= 1`).
3. **Terapkan tindak lanjut berjenjang sesuai tingkat risiko** — *Risiko Rendah (`< 30%`)*: pemantauan rutin; *Risiko Sedang (`30%–59%`)*: mentoring preventif tengah semester dan konfirmasi kesiapan biaya; *Risiko Tinggi (`>= 60%`)*: konseling segera oleh dosen wali, remedial atau penyesuaian beban studi, serta penawaran bantuan biaya.
4. **Verifikasi manual khusus Prodi 171** — Lakukan konfirmasi langsung ke bagian akademik untuk mahasiswa *Animation and Multimedia Design* (kode `171`) atau catatan 0 MK diambil sebelum menetapkan intervensi.
5. **Gunakan skor risiko secara bertanggung jawab** — Posisikan prediksi model semata-mata sebagai alat bantu bimbingan, konseling, remedial, dan penyaluran bantuan finansial — bukan untuk sanksi atau diskriminasi mahasiswa — serta evaluasi ulang model secara berkala menggunakan data angkatan terbaru.
