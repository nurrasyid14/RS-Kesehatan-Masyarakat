# Sistem Rekomendasi Kesehatan Masyarakat Indonesia

Proyek ini adalah aplikasi analisis data kesehatan masyarakat berbasis
**Python dan Streamlit** untuk memetakan kebutuhan layanan kesehatan
antardaerah, mengelompokkan provinsi, serta memberikan rekomendasi kebijakan
atau intervensi kesehatan.

Data diproses melalui pipeline *preprocessing*, *data warehousing*, *clustering*,
profiling regional, pemetaan SDG 3, dan sistem rekomendasi. Hasilnya ditampilkan
melalui dashboard interaktif.

## Fitur Utama

- Dashboard kesehatan masyarakat interaktif untuk seluruh provinsi.
- Pemantauan fasilitas kesehatan, tenaga kesehatan, penyakit, dan jaminan
  kesehatan.
- Pemetaan defisit layanan kesehatan berdasarkan indeks fasilitas, tenaga
  kesehatan, jaminan, dan beban penyakit.
- Pengelompokan utama provinsi menggunakan **Agglomerative Clustering**
  (hierarchical clustering dengan Ward linkage).
- Profiling cluster, analisis kemiripan wilayah, dan visualisasi PCA.
- Pemetaan status capaian terhadap indikator **SDG 3**.
- Rekomendasi berbasis profil kebutuhan wilayah menggunakan pendekatan
  *content-based*, *case-based*, dan *hybrid*.

## Teknologi

- Python
- Streamlit
- pandas dan NumPy
- scikit-learn
- SciPy
- Plotly dan Matplotlib
- Seaborn
- OpenPyXL

## Struktur Proyek

```text
.
|-- main.py                 # Dashboard Streamlit
|-- preprocess.py           # Modul pipeline preprocessing
|-- warehouse.py            # Entry point dan pipeline data warehouse
|-- clustering.py           # Pipeline agglomerative clustering
|-- profiling.py            # Profiling wilayah dan pemetaan SDG 3
|-- logic.py                # Modul logika tambahan
|-- requirements.txt        # Dependensi Python
|-- data/
|   |-- geo/
|   |   `-- 38 Provinsi Indonesia - Provinsi.json
|   |-- Data Kesehatan Masyarakat (Merged).csv
|   |-- cleaned_data.csv
|   |-- engineered_data.csv
|   |-- scaled_data.csv
|   `-- warehouse/
|       |-- dimensions/
|       |-- facts/
|       `-- profiles/
`-- src/
    |-- prep/
    |-- warehousing/
    |-- clustering/
    |-- profiler/
    |-- recommender/
    `-- SDG3/
```

## Persyaratan

- Python 3.9 atau lebih baru direkomendasikan.
- `pip`.

## Instalasi

### 1. Masuk ke direktori proyek

```bash
cd RS-Kesehatan-Masyarakat
```

### 2. Buat dan aktifkan virtual environment

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows:

```powershell
py -m venv .venv
.venv\Scripts\activate
```

### 3. Instal dependensi

```bash
python -m pip install -r requirements.txt
```

## Menjalankan Dashboard

Pastikan data warehouse dan profil regional sudah tersedia, lalu jalankan:

```bash
streamlit run main.py
```

Dashboard akan terbuka melalui browser pada alamat yang ditampilkan Streamlit,
secara default `http://localhost:8501`.

### Peta Provinsi Indonesia

Dashboard menggunakan `data/geo/38 Provinsi Indonesia - Provinsi.json` untuk
menampilkan defisit layanan pada peta 38 provinsi: biru menunjukkan defisit
lebih rendah, sedangkan merah yang semakin gelap menunjukkan defisit lebih
tinggi. Dashboard nasional menampilkan sebaran provinsi pada bidang PCA:
setiap titik adalah satu provinsi, warna menunjukkan cluster, garis silang
membagi kuadran, dan detail defisit tersedia saat titik di-hover.
Data batas berasal dari Badan Informasi Geospasial (BIG); tampilkan atribusi
BIG saat menggunakan peta. Batas bersifat indikatif dan tidak dapat dijadikan
referensi hukum.

## Menjalankan Pipeline Analisis

Untuk memperbarui hasil dari data mentah, jalankan tahapan berikut dari root
proyek.

### 1. Preprocessing

Gunakan modul preprocessing dengan data mentah sebagai input:

```bash
python -c "from preprocess import run_pipeline; run_pipeline('data/Data Kesehatan Masyarakat (Merged).csv', scaling_method='minmax')"
```

Tahapan ini menghasilkan:

- `data/cleaned_data.csv`
- `data/engineered_data.csv`
- `data/scaled_data.csv`

### 2. Data warehousing

```bash
python warehouse.py
```

Tahapan ini membangun tabel dimensi dan fakta pada `data/warehouse/dimensions/`
serta `data/warehouse/facts/`.

### 3. Clustering

```bash
# Agglomerative clustering (Ward linkage, 4 cluster)
python clustering.py

# Mengatur jumlah cluster dan linkage
python clustering.py --k 4 --linkage ward

# Menjalankan pencarian parameter
python clustering.py --tune

# Melihat opsi lengkap
python clustering.py --help
```

### 4. Profiling regional

```bash
# Profiling agglomerative (default)
python profiling.py

# Profiling semua metode, termasuk pembanding lama
python profiling.py --method both

# Profiling untuk satu metode pembanding
python profiling.py --method kmeans
python profiling.py --method gmm

# Mengubah metrik kemiripan atau menonaktifkan visualisasi
python profiling.py --similarity euclidean
python profiling.py --no-viz
```

## Alur Data

```text
Data mentah
    |
    v
Pembersihan dan imputasi
    |
    v
Feature engineering dan normalisasi
    |
    v
Data warehouse
    |
+-- Agglomerative Clustering (Ward)
|
    v
Profil regional dan kemiripan wilayah
    |
    v
Pemetaan SDG 3 dan rekomendasi kebijakan
    |
    v
Dashboard Streamlit
```

## Konfigurasi Clustering

Parameter utama pipeline clustering dapat diatur melalui argumen CLI:

| Parameter | Default | Keterangan |
|---|---:|---|
| `--k` | `4` | Jumlah cluster |
| `--linkage` | `ward` | Linkage agglomerative (`ward`, `complete`, `average`, `single`) |
| `--metric` | `euclidean` | Metrik jarak; Ward mensyaratkan Euclidean |
| `--tune` | tidak aktif | Menjalankan pencarian parameter |
| `--k-min` | `2` | Jumlah cluster minimum saat pencarian parameter |
| `--k-max` | `7` | Jumlah cluster maksimum saat pencarian parameter |
| `--no-save-models` | tidak aktif | Tidak menyimpan model `.pkl` |

## Sumber Acuan

Pengembangan dan interpretasi indikator proyek ini mengacu pada kerangka acuan
berikut:

### Prioritas utama

- Indikator dan target **SDG 3: Good Health and Well-Being**
- **Rencana Strategis Kementerian Kesehatan Republik Indonesia**
- **6 Pilar Transformasi Kesehatan Indonesia**
- **RPJMN bidang kesehatan**

### Acuan pendukung

- Kerangka sistem kesehatan dari **World Health Organization (WHO Health
  Systems Framework)**.
- Charu C. Aggarwal, *Data Mining: The Textbook*, untuk prinsip *clustering*,
  pemodelan, dan rekomendasi berbasis data.

## Catatan Penggunaan

- Pastikan nama kolom dan nama provinsi pada data sumber konsisten agar seluruh
  tahap pipeline dapat digabungkan dengan benar.
- Hasil clustering bersifat analitis dan perlu dipahami bersama konteks
  regional serta kebijakan kesehatan.
- Jalankan pipeline secara berurutan jika data sumber atau output hasil
  pemrosesan mengalami perubahan.
