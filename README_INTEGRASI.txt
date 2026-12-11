STEEL FAULT AI – STREAMLIT BARU (TERPISAH DARI APLIKASI LAMA)

Folder ini adalah aplikasi baru. Tidak perlu menghapus atau menimpa aplikasi Streamlit lama.

Struktur:
- streamlit_dashboard.py       : aplikasi Streamlit baru
- run_revisi_pipeline.py      : training berdasarkan cell kode notebook revisi
- requirements.txt            : library
- data/Faults.NNA              : dataset yang harus ditambahkan oleh kelompok
- pipeline_artifacts.pkl       : dibuat setelah pipeline training berhasil

LANGKAH 1 — SIAPKAN DATA
Letakkan file Faults.NNA ke folder data/.
Catatan: file dataset tidak ikut dalam paket ini karena belum diunggah bersama notebook.

LANGKAH 2 — JALANKAN TRAINING DI KOMPUTER
Buka terminal pada folder Steel_Fault_AI_Streamlit_Baru, lalu jalankan:
  pip install -r requirements.txt
  python run_revisi_pipeline.py

Tunggu sampai file pipeline_artifacts.pkl terbentuk di folder ini.
Training GA/PSO dan model dapat memerlukan waktu dan sumber daya komputasi.

LANGKAH 3 — JALANKAN DASHBOARD LOKAL
  streamlit run streamlit_dashboard.py

LANGKAH 4 — DEPLOY SEBAGAI APLIKASI STREAMLIT BARU
Upload folder ini ke repository GitHub (sebagai repository baru atau subfolder terpisah).
Di Streamlit Community Cloud pilih New app, lalu pilih repository dan branch yang berisi folder ini.
Jika berada di subfolder repository, set Main file path ke:
  Steel_Fault_AI_Streamlit_Baru/streamlit_dashboard.py
Jika folder ini menjadi root repository baru, set Main file path ke:
  streamlit_dashboard.py

Pastikan pipeline_artifacts.pkl dan requirements.txt ikut tersedia pada deployment.
Jangan memilih file notebook .ipynb sebagai Main file path.
