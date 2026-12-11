"""
Steel Fault AI — Streamlit Dashboard (sesuai revisi.ipynb)
Jalankan: streamlit run streamlit_dashboard.py
Artefak yang dibaca: pipeline_artifacts.pkl (hasil Cell 13 notebook revisi).
Dataset opsional untuk EDA penuh: data/Faults.NNA.
"""
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix

# Nama fitur dan kelas mengikuti Cell 1 revisi.ipynb.
ALL_FEATURES = [
    "X_Minimum", "X_Maximum", "Y_Minimum", "Y_Maximum",
    "Pixels_Areas", "X_Perimeter", "Y_Perimeter",
    "Sum_of_Luminosity", "Minimum_of_Luminosity", "Maximum_of_Luminosity",
    "Length_of_Conveyer", "TypeOfSteel_A300", "TypeOfSteel_A400",
    "Steel_Plate_Thickness", "Edges_Index", "Empty_Index", "Square_Index",
    "Outside_X_Index", "Edges_X_Index", "Edges_Y_Index", "Outside_Global_Index",
    "LogOfAreas", "Log_X_Index", "Log_Y_Index", "Orientation_Index",
    "Luminosity_Index", "SigmoidOfAreas"
]
TARGET_CLASSES = [
    "Pastry", "Z_Scratch", "K_Scatch", "Stains",
    "Dirtiness", "Bumps", "Other_Faults"
]
SEVERITY_MAP = {
    "Stains": 0.35, "Dirtiness": 0.40, "Other_Faults": 0.55,
    "Bumps": 0.70, "Pastry": 0.75, "Z_Scratch": 0.88, "K_Scatch": 0.95
}

# Kelas ini harus tersedia sebelum joblib.load karena notebook menyimpan CNN
# sebagai objek __main__.CNN1DClassifier / __main__.CNN1DNet.
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    class CNN1DNet(nn.Module):
        def __init__(self, in_features, num_classes=7):
            super().__init__()
            self.conv1 = nn.Conv1d(1, 32, kernel_size=3, padding=1)
            self.bn1 = nn.BatchNorm1d(32)
            self.relu = nn.ReLU()
            self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
            self.bn2 = nn.BatchNorm1d(64)
            self.adaptive_pool = nn.AdaptiveAvgPool1d(4)
            self.fc = nn.Sequential(
                nn.Dropout(0.3), nn.Linear(64 * 4, 64), nn.ReLU(),
                nn.Dropout(0.2), nn.Linear(64, num_classes)
            )

        def forward(self, x):
            if x.dim() == 2:
                x = x.unsqueeze(1)
            x = self.relu(self.bn1(self.conv1(x)))
            x = self.relu(self.bn2(self.conv2(x)))
            x = self.adaptive_pool(x)
            x = torch.flatten(x, 1)
            return self.fc(x)

    class CNN1DClassifier:
        def __init__(self, epochs=25, batch_size=32, lr=0.003, random_state=42):
            self.epochs = epochs
            self.batch_size = batch_size
            self.lr = lr
            self.random_state = random_state
            self.model_ = None
            self.classes_ = None

        def fit(self, X, y):
            torch.manual_seed(self.random_state)
            np.random.seed(self.random_state)
            self.classes_ = np.unique(y)
            self.model_ = CNN1DNet(X.shape[1], len(self.classes_))
            criterion = nn.CrossEntropyLoss()
            optimizer = torch.optim.Adam(
                self.model_.parameters(), lr=self.lr, weight_decay=1e-4
            )
            loader = DataLoader(
                TensorDataset(
                    torch.tensor(np.asarray(X), dtype=torch.float32),
                    torch.tensor(np.asarray(y), dtype=torch.long)
                ),
                batch_size=self.batch_size, shuffle=True
            )
            self.model_.train()
            for _ in range(self.epochs):
                for bx, by in loader:
                    optimizer.zero_grad()
                    loss = criterion(self.model_(bx), by)
                    loss.backward()
                    optimizer.step()
            return self

        def predict_proba(self, X):
            if self.model_ is None:
                raise RuntimeError("Model CNN belum dilatih.")
            self.model_.eval()
            with torch.no_grad():
                logits = self.model_(
                    torch.tensor(np.asarray(X), dtype=torch.float32)
                )
            return torch.softmax(logits, dim=1).cpu().numpy()

        def predict(self, X):
            return np.argmax(self.predict_proba(X), axis=1)

    # Pastikan nama kelas tersedia pada namespace yang dipakai pickle.
    sys.modules["__main__"].CNN1DNet = CNN1DNet
    sys.modules["__main__"].CNN1DClassifier = CNN1DClassifier
except ImportError:
    torch = None

st.set_page_config(
    page_title="Steel Fault AI | X4",
    page_icon="🔩",
    layout="wide",
    initial_sidebar_state="expanded"
)

APP_DIR = Path(__file__).resolve().parent
ARTIFACT_PATH = APP_DIR / "pipeline_artifacts.pkl"
DATA_PATH = APP_DIR / "data" / "Faults.NNA"

st.sidebar.title("🔩 Steel Fault AI")
st.sidebar.caption("Kelompok X4 | TE2514031")
page = st.sidebar.radio(
    "Menu Dashboard",
    [
        "Beranda", "Eksplorasi Data", "Genetic Algorithm",
        "Particle Swarm Optimization", "Model Comparison",
        "Evaluasi Model", "Sistem Fuzzy", "Prediksi Real-Time",
        "Panduan Tahapan & Istilah"
    ]
)

@st.cache_resource
def load_artifacts(path, modified):
    return joblib.load(path)

@st.cache_data
def load_full_dataset(path, modified):
    columns = ALL_FEATURES + TARGET_CLASSES
    raw = pd.read_csv(path, sep=r"\s+", header=None, names=columns)
    X = raw[ALL_FEATURES].copy()
    y_names = raw[TARGET_CLASSES].idxmax(axis=1)
    return X, y_names

def metric_row(items):
    cols = st.columns(len(items))
    for col, (label, value) in zip(cols, items):
        col.metric(label, value)

def trapmf(x, a, b, c, d):
    eps = 1e-9
    if x <= a or x >= d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if a < x < b:
        return float((x - a) / max(b - a, eps))
    return float((d - x) / max(d - c, eps))

def trimf(x, a, b, c):
    eps = 1e-9
    if x <= a or x >= c:
        return 0.0
    if x <= b:
        return float((x - a) / max(b - a, eps))
    return float((c - x) / max(c - b, eps))

def fuzzy_inspection(defect_class, conf, norm_area):
    crit = SEVERITY_MAP.get(defect_class, 0.55)
    prob_low = trapmf(conf, 0.0, 0.0, 0.35, 0.55)
    prob_high = trapmf(conf, 0.70, 0.85, 1.0, 1.0)
    area_sm = trapmf(norm_area, 0.0, 0.0, 0.25, 0.45)
    area_lg = trapmf(norm_area, 0.65, 0.80, 1.0, 1.0)
    r_accept = min(prob_low, area_sm) * (1.0 - 0.5 * crit)
    r_reject = min(prob_high, area_lg) * (0.6 + 0.4 * crit)
    risk = 0.40 * conf + 0.30 * norm_area + 0.30 * crit
    if r_reject > 0.5:
        risk = max(risk, 0.82)
    elif r_accept > 0.5 and crit < 0.45:
        risk = min(risk, 0.25)
    if risk < 0.30:
        decision = "Accept"
    elif risk < 0.55:
        decision = "Monitor"
    elif risk < 0.78:
        decision = "Rework"
    else:
        decision = "Reject"
    return decision, round(float(risk), 4)

if not ARTIFACT_PATH.exists():
    st.title("🔩 Steel Fault AI")
    st.error("File pipeline_artifacts.pkl belum ditemukan.")
    st.markdown(
        "Unggah artefak hasil Cell 13 notebook revisi ke folder utama repository "
        "GitHub, sejajar dengan file `streamlit_dashboard.py`."
    )
    st.stop()

try:
    artifacts = load_artifacts(str(ARTIFACT_PATH), ARTIFACT_PATH.stat().st_mtime)
except Exception as exc:
    st.error(f"Gagal membaca pipeline_artifacts.pkl: {exc}")
    st.info(
        "Pastikan artefak dibuat dari revisi notebook yang sama. "
        "Jika pesan error menyebut CNN1DClassifier/CNN1DNet, periksa instalasi PyTorch."
    )
    st.stop()

# Kunci ini mengikuti persis nama pada Cell 13 notebook revisi.
required = [
    "scaler", "le", "ga_selected_features", "final_model",
    "comparison_df", "confusion_matrix", "pso_curve",
    "ga_curve", "fuzzy_results_df", "all_feature_names"
]
missing = [key for key in required if key not in artifacts]
if missing:
    st.error("Artefak tidak cocok / belum lengkap. Kunci yang tidak ditemukan: " + ", ".join(missing))
    st.stop()

feature_names = list(artifacts["all_feature_names"])
class_names = list(artifacts.get("class_names", artifacts["le"].classes_))
selected_features = list(artifacts["ga_selected_features"])
comparison = artifacts["comparison_df"].copy()
fuzzy = artifacts["fuzzy_results_df"].copy()
scaler = artifacts["scaler"]
X_test_orig = artifacts.get("X_test_orig")
y_test = artifacts.get("y_test")

# ----------------------------- BERANDA ----------------------------------------
if page == "Beranda":
    st.title("🔩 Steel Fault AI")
    st.subheader("Hybrid Intelligent System untuk Deteksi Cacat Permukaan Baja")
    st.write(
        "Dashboard ini menampilkan hasil eksperimen dari notebook revisi: "
        "seleksi fitur Genetic Algorithm, optimasi hyperparameter Particle Swarm "
        "Optimization, perbandingan model MLP dan 1D-CNN, serta keputusan inspeksi Fuzzy."
    )
    pso = artifacts.get("pso_params", {})
    metric_row([
        ("Jumlah fitur awal", len(feature_names)),
        ("Fitur terpilih GA", len(selected_features)),
        ("Best F1-Macro PSO (CV)", f'{artifacts.get("pso_best_fitness", 0):.4f}'),
        ("Jumlah konfigurasi model", len(comparison))
    ])
    st.markdown("### Alur sistem")
    st.info(
        "Dataset → Preprocessing (Stratified Split dan StandardScaler) → "
        "GA (Feature Selection) → PSO (Hyperparameter Tuning) → "
        "Model MLP / 1D-CNN → Fuzzy Inspection"
    )
    st.markdown("### Hyperparameter PSO terpilih")
    metric_row([
        ("Hidden Layer 1", pso.get("h1", "-")),
        ("Hidden Layer 2", pso.get("h2", "-")),
        ("Learning Rate", f'{pso.get("lr", 0):.6f}' if pso else "-")
    ])
    st.markdown("### Ringkasan hasil perbandingan model")
    st.dataframe(comparison, use_container_width=True)
    st.caption("Nilai pada tabel diambil langsung dari comparison_df artefak notebook.")

# --------------------------- EKSPLORASI DATA ----------------------------------
elif page == "Eksplorasi Data":
    st.title("📊 Eksplorasi Data")
    if DATA_PATH.exists():
        X_all, y_all = load_full_dataset(str(DATA_PATH), DATA_PATH.stat().st_mtime)
        st.caption("EDA menggunakan seluruh dataset Faults.NNA, sesuai Cell 2–3 notebook.")
        data_label = "Seluruh dataset"
    elif X_test_orig is not None and y_test is not None:
        X_all = X_test_orig.copy()
        y_all = pd.Series(artifacts["le"].inverse_transform(np.asarray(y_test, dtype=int)))
        st.warning(
            "File data/Faults.NNA tidak ditemukan pada repository. "
            "Visualisasi menggunakan data uji yang tersimpan pada artefak, bukan seluruh dataset."
        )
        data_label = "Data uji (fallback)"
    else:
        st.error("Data untuk EDA tidak tersedia.")
        st.stop()

    metric_row([
        ("Jumlah sampel", f"{len(X_all):,}"),
        ("Jumlah fitur", X_all.shape[1]),
        ("Jumlah kelas", y_all.nunique()),
        ("Missing values", int(X_all.isna().sum().sum()))
    ])
    st.markdown(f"### Statistik deskriptif — {data_label}")
    st.dataframe(X_all.describe().T, use_container_width=True)
    st.markdown("### Distribusi 7 kelas cacat baja")
    dist = y_all.value_counts().reindex(class_names, fill_value=0).rename_axis("Kelas").reset_index(name="Jumlah")
    fig_dist = px.bar(
        dist, x="Kelas", y="Jumlah", text="Jumlah",
        title="Distribusi Kelas Cacat Baja"
    )
    fig_dist.update_traces(textposition="outside", texttemplate="%{y}", cliponaxis=False)
    fig_dist.update_layout(yaxis_title="Jumlah Sampel", xaxis_title="Kelas Cacat")
    st.plotly_chart(fig_dist, use_container_width=True)
    st.markdown("### Heatmap korelasi 14 fitur pertama")
    corr = X_all[feature_names[:14]].corr()
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=corr.columns, y=corr.index,
        zmin=-1, zmax=1, colorscale="RdBu", colorbar_title="Korelasi"
    ))
    fig.update_layout(height=650, title="Korelasi Fitur Integer (14 fitur pertama)")
    st.plotly_chart(fig, use_container_width=True)

# ---------------------------- GENETIC ALGORITHM -------------------------------
elif page == "Genetic Algorithm":
    st.title("🧬 Genetic Algorithm — Feature Selection")
    st.write(
        "GA memilih subset fitur menggunakan representasi kromosom biner. "
        "Fitness pada notebook dihitung dari F1-Macro cross-validation dikurangi penalti jumlah fitur."
    )
    ga_runs = artifacts.get("ga_all_results", [])
    if ga_runs:
        rows, fig = [], go.Figure()
        for run in ga_runs:
            fig.add_trace(go.Scatter(
                x=np.arange(1, len(run.get("curve", [])) + 1),
                y=run.get("curve", []), mode="lines+markers",
                name=f'Run {run.get("run", "?")}'
            ))
            rows.append({
                key: run.get(key) for key in [
                    "run", "seed", "fitness", "f1_macro", "n_features",
                    "evaluations", "unique_combinations", "cv_trainings"
                ]
            })
        fig.update_layout(
            title="Konvergensi GA pada setiap run",
            xaxis_title="Generasi", yaxis_title="Best Fitness"
        )
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("### Ringkasan setiap run")
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
    else:
        curve = artifacts.get("ga_curve", [])
        if len(curve):
            st.plotly_chart(
                px.line(x=np.arange(1, len(curve)+1), y=curve, markers=True,
                        labels={"x": "Generasi", "y": "Best Fitness"},
                        title="Konvergensi Genetic Algorithm"),
                use_container_width=True
            )
    metric_row([
        ("Fitur awal", len(feature_names)),
        ("Fitur terpilih", len(selected_features)),
        ("Persentase fitur terpilih", f"{len(selected_features)/len(feature_names):.1%}")
    ])
    st.markdown("### Daftar fitur terpilih")
    st.dataframe(pd.DataFrame({"Fitur Terpilih": selected_features}), use_container_width=True)
    freq = artifacts.get("ga_feature_freq", {})
    if freq:
        freq_df = pd.DataFrame(
            {"Fitur": list(freq.keys()), "Frekuensi": list(freq.values())}
        ).sort_values("Frekuensi", ascending=True)
        st.plotly_chart(
            px.bar(freq_df, x="Frekuensi", y="Fitur", orientation="h",
                   title="Frekuensi Terpilihnya Fitur pada Hasil GA"),
            use_container_width=True
        )
    st.markdown("### Konfigurasi GA dari notebook")
    st.dataframe(pd.DataFrame([
        ["Ukuran populasi", 12], ["Jumlah generasi", 10],
        ["Crossover rate", 0.8], ["Mutation rate", 0.1],
        ["Tournament size", 2], ["Elitism count", 1],
        ["Minimum fitur", 3], ["Maksimum fitur", 15],
        ["Jumlah run", 3], ["Jumlah fold CV", 3]
    ], columns=["Parameter", "Nilai"]), use_container_width=True)
    st.caption("Konfigurasi di atas mengikuti GA_CONFIG dan GA_RUNS pada Cell 5 revisi.ipynb.")

# ----------------------- PARTICLE SWARM OPTIMIZATION --------------------------
elif page == "Particle Swarm Optimization":
    st.title("🌊 Particle Swarm Optimization — Hyperparameter Tuning")
    params = artifacts.get("pso_params", {})
    metric_row([
        ("Hidden Layer 1", params.get("h1", "-")),
        ("Hidden Layer 2", params.get("h2", "-")),
        ("Learning Rate", f'{params.get("lr", 0):.6f}' if params else "-"),
        ("Best F1-Macro CV", f'{artifacts.get("pso_best_fitness", 0):.4f}')
    ])
    curve = artifacts.get("pso_curve", [])
    if len(curve):
        pso_df = pd.DataFrame({
            "Iterasi": np.arange(1, len(curve)+1),
            "Global Best F1-Macro (CV)": curve
        })
        st.plotly_chart(
            px.line(pso_df, x="Iterasi", y="Global Best F1-Macro (CV)",
                    markers=True, title="Konvergensi PSO"),
            use_container_width=True
        )
    st.markdown("### Ruang pencarian hyperparameter")
    bounds_df = pd.DataFrame([
        ["Hidden Layer 1", 32, 128, params.get("h1", "-")],
        ["Hidden Layer 2", 16, 96, params.get("h2", "-")],
        ["Learning Rate", 0.0005, 0.01, params.get("lr", "-")]
    ], columns=["Parameter", "Batas Minimum", "Batas Maksimum", "Hasil Terpilih"])
    st.dataframe(bounds_df, use_container_width=True)
    st.markdown("### Konfigurasi PSO dari notebook")
    st.dataframe(pd.DataFrame([
        ["Jumlah partikel", 6], ["Jumlah iterasi", 6],
        ["Inertia weight (w)", 0.7], ["Cognitive coefficient (c1)", 1.5],
        ["Social coefficient (c2)", 1.5], ["Jumlah fold CV", 3]
    ], columns=["Parameter", "Nilai"]), use_container_width=True)
    st.caption("Batas dan konfigurasi mengikuti PSO_CONFIG pada Cell 7 revisi.ipynb.")
    st.markdown("### Statistik evaluasi kandidat")
    st.write(
        "Notebook menjalankan 6 partikel × 6 iterasi = 36 evaluasi kandidat. "
        "Setiap kandidat dievaluasi dengan 3-fold cross-validation."
    )

# ----------------------------- MODEL COMPARISON ------------------------------
elif page == "Model Comparison":
    st.title("📈 Perbandingan Enam Konfigurasi Model")
    st.write("Tabel dan grafik di bawah berasal langsung dari comparison_df pada Cell 9–13.")
    st.dataframe(comparison, use_container_width=True)
    plot_df = comparison.reset_index()
    name_col = "Konfigurasi Model" if "Konfigurasi Model" in plot_df.columns else plot_df.columns[0]
    if "F1-Score (Macro)" in plot_df.columns:
        st.plotly_chart(
            px.bar(plot_df, x=name_col, y="F1-Score (Macro)", text="F1-Score (Macro)",
                   title="Perbandingan F1-Score Macro", color=name_col),
            use_container_width=True
        )
    metric_cols = [
        col for col in ["Accuracy", "Precision (Macro)", "Recall (Macro)",
                        "F1-Score (Macro)", "F1-Score (Weighted)"]
        if col in plot_df.columns
    ]
    if metric_cols:
        melted = plot_df[[name_col] + metric_cols].melt(
            id_vars=name_col, var_name="Metrik", value_name="Nilai"
        )
        st.plotly_chart(
            px.bar(melted, x=name_col, y="Nilai", color="Metrik", barmode="group",
                   title="Perbandingan Metrik Evaluasi Model"),
            use_container_width=True
        )
    st.markdown("### Daftar model yang dibandingkan")
    st.markdown(
        "- Model A: Baseline MLP\n"
        "- Model B: GA + MLP\n"
        "- Model C: PSO + MLP\n"
        "- Model D: GA + PSO + MLP\n"
        "- Model E: 1D-CNN (All Features)\n"
        "- Model F: GA + 1D-CNN\n\n"
        "Model E dan F hanya tersedia apabila PyTorch berhasil digunakan pada saat notebook dijalankan."
    )

# -------------------------------- EVALUASI ------------------------------------
elif page == "Evaluasi Model":
    st.title("🧪 Evaluasi Model")
    cm_items = [
        ("Model D: GA + PSO + MLP", "confusion_matrix", "classification_report"),
        ("Model F: GA + 1D-CNN", "confusion_matrix_cnn", "classification_report_cnn")
    ]
    for title, cm_key, report_key in cm_items:
        if cm_key not in artifacts:
            continue
        st.subheader(title)
        cm = np.asarray(artifacts[cm_key])
        cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
        st.plotly_chart(
            px.imshow(
                cm_df, text_auto=True, aspect="auto", color_continuous_scale="Blues",
                labels={"x": "Prediksi Model", "y": "Kelas Aktual", "color": "Jumlah"}
            ),
            use_container_width=True
        )
        if report_key in artifacts:
            report = artifacts[report_key]
            if isinstance(report, dict):
                report_df = pd.DataFrame(report).T
                st.dataframe(report_df, use_container_width=True)
            else:
                st.code(str(report))
    if not any(key in artifacts for _, key, _ in cm_items):
        st.info("Confusion matrix belum tersedia pada artefak.")

# -------------------------------- FUZZY ---------------------------------------
elif page == "Sistem Fuzzy":
    st.title("🧠 Fuzzy Inference System — Inspection Priority")
    st.write(
        "Fuzzy layer pada notebook menggabungkan confidence prediksi, normalisasi LogOfAreas, "
        "dan tingkat keparahan kelas cacat untuk menghasilkan Risk Score dan prioritas inspeksi."
    )
    metric_row([
        ("Jumlah sampel dianalisis", len(fuzzy)),
        ("Rata-rata Risk Score", f'{fuzzy["Risk_Score"].mean():.4f}' if "Risk_Score" in fuzzy else "-"),
        ("Standar deviasi Risk Score", f'{fuzzy["Risk_Score"].std():.4f}' if "Risk_Score" in fuzzy else "-")
    ])
    st.markdown("### Distribusi prioritas inspeksi")
    if not fuzzy.empty and "Priority" in fuzzy:
        counts = fuzzy["Priority"].value_counts().rename_axis("Prioritas").reset_index(name="Jumlah")
        st.plotly_chart(
            px.pie(counts, names="Prioritas", values="Jumlah",
                   title="Distribusi Inspection Priority"),
            use_container_width=True
        )
        st.dataframe(counts, use_container_width=True)
    if not fuzzy.empty and "Risk_Score" in fuzzy:
        st.plotly_chart(
            px.histogram(fuzzy, x="Risk_Score", nbins=30,
                         title="Distribusi Fuzzy Risk Score"),
            use_container_width=True
        )
    st.markdown("### Aturan kategori Risk Score")
    st.dataframe(pd.DataFrame([
        ["Accept", "Risk Score < 0,30"],
        ["Monitor", "0,30 ≤ Risk Score < 0,55"],
        ["Rework", "0,55 ≤ Risk Score < 0,78"],
        ["Reject", "Risk Score ≥ 0,78"]
    ], columns=["Prioritas", "Aturan"]), use_container_width=True)
    st.markdown("### Severity map kelas cacat")
    st.dataframe(
        pd.DataFrame(SEVERITY_MAP.items(), columns=["Kelas Cacat", "Nilai Severity"]),
        use_container_width=True
    )
    st.caption("Tabel hasil fuzzy merupakan output seluruh data uji dari Cell 12 notebook.")

# ------------------------ PANDUAN TAHAPAN & ISTILAH ---------------------------
elif page == "Panduan Tahapan & Istilah":
    st.title("📘 Panduan Belajar: Tahapan, Metode, dan Istilah")
    st.write(
        "Halaman ini menjelaskan apa yang dikerjakan setiap tahap, mengapa tahap itu diperlukan, "
        "bagaimana membaca hasilnya, dan arti istilah teknis yang muncul pada dashboard. "
        "Angka hasil eksperimen tetap diambil dari artefak notebook; penjelasan di bawah "
        "merupakan panduan untuk memahami prosesnya."
    )

    st.header("1. Gambaran umum penelitian")
    st.markdown(
        "Penelitian ini membangun sistem untuk **mengklasifikasikan jenis cacat pada permukaan baja** "
        "dan memberikan **prioritas inspeksi**. Dataset memiliki 1.941 sampel, 27 fitur masukan, "
        "dan 7 kelas cacat. Fitur adalah informasi yang dipakai model untuk belajar; kelas/label "
        "adalah kategori cacat yang ingin diprediksi."
    )
    st.markdown(
        "**Alur singkat:** Dataset → eksplorasi data → preprocessing → GA memilih fitur → "
        "PSO mencari hyperparameter MLP → membandingkan enam model → evaluasi → "
        "Fuzzy memberi tingkat risiko/prioritas inspeksi."
    )

    st.header("2. Eksplorasi data (EDA)")
    st.markdown(
        "**EDA (Exploratory Data Analysis)** berarti pemeriksaan awal untuk memahami data sebelum "
        "membangun model. Pada notebook, EDA menampilkan statistik deskriptif, distribusi tujuh kelas, "
        "dan heatmap korelasi untuk 14 fitur pertama."
    )
    with st.expander("Arti istilah pada EDA", expanded=False):
        st.markdown(
            "- **Sampel/baris:** satu catatan pengamatan cacat baja.\n"
            "- **Fitur:** kolom karakteristik, misalnya luas piksel, perimeter, luminositas, atau indeks bentuk.\n"
            "- **Target/label:** kelas cacat yang menjadi jawaban yang ingin diprediksi.\n"
            "- **Distribusi kelas:** jumlah sampel pada setiap jenis cacat. Jika batang berbeda tinggi, jumlah data tiap kelas tidak sama.\n"
            "- **Missing value:** nilai yang kosong/tidak tersedia.\n"
            "- **Statistik deskriptif:** ringkasan seperti mean (rata-rata), std (simpangan baku), minimum, kuartil, dan maksimum.\n"
            "- **Korelasi:** ukuran hubungan linear dua fitur; nilainya berkisar -1 sampai +1. Korelasi bukan bukti sebab-akibat.\n"
            "- **Heatmap:** peta warna untuk memudahkan melihat besar dan arah korelasi."
        )
    st.info("Cara menjelaskan: ‘EDA dilakukan untuk memahami distribusi kelas, memeriksa kelengkapan data, melihat rentang nilai fitur, dan mengamati hubungan antarfitur sebelum pemodelan.’")

    st.header("3. Preprocessing")
    st.markdown(
        "Preprocessing adalah tahap menyiapkan data agar dapat digunakan secara konsisten oleh model. "
        "Notebook membagi data menjadi 80% training dan 20% testing dengan `stratify`, lalu "
        "menggunakan StandardScaler. Data uji asli juga disimpan sebelum scaling untuk kebutuhan Fuzzy pada LogOfAreas."
    )
    with st.expander("Arti istilah preprocessing", expanded=False):
        st.markdown(
            "- **Training data:** data untuk melatih model mengenali pola.\n"
            "- **Testing data:** data terpisah untuk mengukur performa pada sampel yang tidak dipakai melatih model.\n"
            "- **Train-test split:** proses membagi dataset menjadi data training dan testing.\n"
            "- **Stratified split:** pembagian yang menjaga proporsi setiap kelas tetap sebanding pada train dan test.\n"
            "- **Random state 42:** angka pengunci acak agar pembagian dapat diulang dengan hasil yang konsisten.\n"
            "- **StandardScaler:** mengubah skala fitur berdasarkan rata-rata dan simpangan baku data training; secara umum menghasilkan nilai terstandar.\n"
            "- **Data leakage:** kebocoran informasi dari data uji ke proses pelatihan. Karena itu scaler di-fit pada data training, lalu hanya digunakan untuk transform data test."
        )
    st.info("Cara menjelaskan: ‘Pembagian stratified menjaga proporsi kelas pada data latih dan uji. StandardScaler menyetarakan skala fitur agar fitur dengan rentang besar tidak mendominasi hanya karena satuannya.’")

    st.header("4. Genetic Algorithm (GA) — seleksi fitur")
    st.markdown(
        "**Fungsi GA:** mencari kombinasi fitur yang paling berguna untuk klasifikasi. Dalam notebook, "
        "setiap fitur diwakili gen biner: 1 berarti dipilih dan 0 berarti tidak dipilih. Satu kromosom "
        "adalah satu kombinasi fitur. Fitness dihitung dari rata-rata F1-Macro cross-validation dikurangi penalti jumlah fitur."
    )
    ga_steps = [
        ("Inisialisasi populasi", "Membuat kumpulan awal kromosom/kombinasi fitur."),
        ("Evaluasi fitness", "Mengukur kualitas tiap kombinasi fitur dengan MLP dan Stratified 3-Fold Cross Validation."),
        ("Tournament selection", "Memilih induk dengan mengadu beberapa kandidat; kandidat dengan fitness lebih baik lebih berpeluang terpilih."),
        ("Crossover", "Menggabungkan bagian kromosom dua induk untuk menghasilkan kombinasi fitur baru."),
        ("Bit-flip mutation", "Membalik gen 0 menjadi 1 atau 1 menjadi 0 agar muncul variasi kombinasi."),
        ("Elitism", "Mempertahankan individu terbaik agar tidak hilang pada generasi berikutnya."),
        ("Repair chromosome", "Memastikan jumlah fitur tetap berada pada batas minimum 3 dan maksimum 15."),
        ("Pengulangan generasi", "Mengulangi evaluasi dan pembentukan populasi sampai 10 generasi pada setiap run.")
    ]
    for i, (name, desc) in enumerate(ga_steps, 1):
        st.markdown(f"**{i}. {name}** — {desc}")
    st.markdown("**Konfigurasi GA pada notebook:** populasi 12, generasi 10, crossover rate 0,8, mutation rate 0,1, tournament size 2, elitism 1, batas fitur 3–15, 3-fold CV, dan 3 run independen.")
    with st.expander("Arti istilah GA", expanded=False):
        st.markdown(
            "- **Gen:** satu posisi yang mewakili satu fitur.\n"
            "- **Kromosom:** susunan gen yang mewakili satu kandidat subset fitur.\n"
            "- **Populasi:** kumpulan kromosom dalam satu generasi.\n"
            "- **Generasi:** satu putaran evaluasi dan pembentukan populasi baru.\n"
            "- **Fitness:** skor untuk menilai baik atau tidaknya kandidat. Di sini fitness = F1-Macro CV − penalti fitur.\n"
            "- **Crossover:** proses kawin silang/menggabungkan dua induk.\n"
            "- **Mutation:** perubahan acak pada gen.\n"
            "- **Elitism:** menyimpan kandidat terbaik.\n"
            "- **Cross-validation (CV):** membagi data training menjadi beberapa lipatan; model dilatih dan divalidasi bergantian.\n"
            "- **F1-Macro:** rata-rata F1 dari seluruh kelas dengan bobot sama untuk setiap kelas.\n"
            "- **Feature penalty:** pengurang skor agar GA juga mempertimbangkan jumlah fitur, bukan hanya performa."
        )
    st.success(f"Hasil GA pada artefak saat ini: {len(feature_names)} fitur awal dan {len(selected_features)} fitur terpilih.")
    st.caption("Jumlah fitur terpilih berasal dari ga_selected_features pada pipeline_artifacts.pkl.")
    st.info("Cara menjelaskan: ‘GA tidak mengubah label cacat. GA memilih kolom masukan yang paling membantu model, sehingga proses klasifikasi dapat menggunakan subset fitur.’")

    st.header("5. Particle Swarm Optimization (PSO) — optimasi hyperparameter")
    st.markdown(
        "**Fungsi PSO:** mencari kombinasi pengaturan model MLP yang memberikan F1-Macro cross-validation terbaik. "
        "Setiap partikel mewakili satu kandidat nilai hidden layer 1, hidden layer 2, dan learning rate."
    )
    pso = artifacts.get("pso_params", {})
    metric_row([
        ("Hidden Layer 1 terpilih", pso.get("h1", "-")),
        ("Hidden Layer 2 terpilih", pso.get("h2", "-")),
        ("Learning Rate terpilih", f'{pso.get("lr", 0):.6f}' if pso else "-")
    ])
    pso_steps = [
        ("Inisialisasi partikel", "Membuat 6 kandidat awal di dalam batas pencarian."),
        ("Evaluasi kandidat", "Setiap kandidat dinilai menggunakan MLP dan Stratified 3-Fold CV."),
        ("Personal Best (pbest)", "Menyimpan posisi terbaik yang pernah dicapai oleh masing-masing partikel."),
        ("Global Best (gbest)", "Menyimpan posisi terbaik dari seluruh partikel."),
        ("Pembaruan kecepatan dan posisi", "Partikel bergerak dengan mempertimbangkan momentum, pengalaman terbaiknya, dan pengalaman terbaik kelompok."),
        ("Iterasi berikutnya", "Proses diulang sampai 6 iterasi, lalu kombinasi terbaik dipakai untuk Model C dan D.")
    ]
    for i, (name, desc) in enumerate(pso_steps, 1):
        st.markdown(f"**{i}. {name}** — {desc}")
    st.markdown("**Konfigurasi PSO:** 6 partikel, 6 iterasi, inertia weight 0,7, c1 = 1,5, c2 = 1,5; batas h1 = 32–128, h2 = 16–96, learning rate = 0,0005–0,01; 3-fold CV. Total evaluasi kandidat maksimum = 36.")
    with st.expander("Arti istilah PSO", expanded=False):
        st.markdown(
            "- **Partikel:** satu kandidat kombinasi hyperparameter.\n"
            "- **Posisi:** nilai hyperparameter yang sedang dicoba partikel.\n"
            "- **Kecepatan (velocity):** arah dan besar perubahan posisi partikel.\n"
            "- **Inertia weight (w):** pengaruh kecepatan sebelumnya terhadap gerakan berikutnya.\n"
            "- **Cognitive coefficient (c1):** bobot tarikan menuju pengalaman terbaik partikel sendiri.\n"
            "- **Social coefficient (c2):** bobot tarikan menuju pengalaman terbaik seluruh kelompok.\n"
            "- **Personal Best (pbest):** posisi terbaik milik satu partikel.\n"
            "- **Global Best (gbest):** posisi terbaik seluruh partikel.\n"
            "- **Hyperparameter:** pengaturan model yang ditentukan sebelum pelatihan, bukan bobot yang dipelajari langsung dari data.\n"
            "- **Hidden layer:** lapisan tersembunyi pada jaringan saraf.\n"
            "- **Neuron:** unit pemroses di dalam lapisan jaringan saraf.\n"
            "- **Learning rate:** ukuran langkah pembaruan bobot saat pelatihan."
        )
    st.info("Cara menjelaskan: ‘Setelah fitur dipilih GA, PSO mencari pengaturan MLP yang paling sesuai. Jadi GA mengoptimalkan input/fitur, sedangkan PSO mengoptimalkan pengaturan model.’")

    st.header("6. Model klasifikasi: MLP dan 1D-CNN")
    st.markdown(
        "Model klasifikasi mempelajari hubungan antara fitur masukan dan label cacat. Notebook membandingkan enam konfigurasi berikut."
    )
    st.table(pd.DataFrame([
        ["Model A", "Baseline MLP", "Semua fitur, MLP dasar"],
        ["Model B", "GA + MLP", "Fitur hasil GA, MLP"],
        ["Model C", "PSO + MLP", "Semua fitur, hyperparameter MLP hasil PSO"],
        ["Model D", "GA + PSO + MLP", "Fitur GA dan hyperparameter PSO"],
        ["Model E", "1D-CNN (All Features)", "Semua fitur, CNN 1 dimensi"],
        ["Model F", "GA + 1D-CNN", "Fitur hasil GA, CNN 1 dimensi"]
    ], columns=["Model", "Konfigurasi", "Makna"]))
    with st.expander("Apa arti MLP?", expanded=False):
        st.markdown(
            "**MLP (Multi-Layer Perceptron)** adalah jaringan saraf tiruan yang memiliki lapisan input, "
            "satu atau lebih hidden layer, dan lapisan output. Data fitur diteruskan melalui neuron dan bobot "
            "untuk menghasilkan prediksi kelas. Pada Model C dan D, ukuran dua hidden layer serta learning rate "
            "menggunakan hasil optimasi PSO."
        )
    with st.expander("Apa arti 1D-CNN?", expanded=False):
        st.markdown(
            "**1D-CNN (One-Dimensional Convolutional Neural Network)** adalah jaringan saraf yang menggunakan "
            "operasi konvolusi satu dimensi. Pada notebook, 27 fitur tabular diperlakukan sebagai satu kanal "
            "urutan fitur. Arsitektur yang digunakan memiliki convolution layer, batch normalization, ReLU, "
            "adaptive pooling, dropout, dan fully connected layer untuk menghasilkan tujuh kelas."
        )
    with st.expander("Istilah pelatihan model", expanded=False):
        st.markdown(
            "- **Epoch:** satu kali model melewati seluruh data training.\n"
            "- **Batch:** sebagian data yang diproses dalam satu langkah pelatihan.\n"
            "- **Weight/bobot:** nilai yang dipelajari model untuk menghubungkan neuron.\n"
            "- **Loss function:** ukuran kesalahan prediksi yang diminimalkan saat pelatihan.\n"
            "- **Optimizer:** algoritma untuk memperbarui bobot berdasarkan gradien.\n"
            "- **Dropout:** teknik regularisasi yang menonaktifkan sebagian unit secara acak saat training untuk membantu mengurangi overfitting.\n"
            "- **Overfitting:** kondisi ketika model sangat baik pada data training tetapi kurang mampu pada data baru."
        )

    st.header("7. Perbandingan dan evaluasi model")
    st.markdown(
        "Perbandingan dilakukan menggunakan data testing yang sama. Tujuannya melihat dampak seleksi fitur, "
        "optimasi hyperparameter, dan jenis arsitektur terhadap performa klasifikasi."
    )
    with st.expander("Arti metrik evaluasi", expanded=False):
        st.markdown(
            "- **Accuracy:** proporsi seluruh prediksi yang benar.\n"
            "- **Precision:** dari semua prediksi suatu kelas, berapa bagian yang benar.\n"
            "- **Recall:** dari seluruh sampel aktual suatu kelas, berapa bagian yang berhasil ditemukan.\n"
            "- **F1-Score:** gabungan Precision dan Recall menggunakan rata-rata harmonik.\n"
            "- **Macro average:** menghitung metrik per kelas lalu merata-ratakannya dengan bobot sama. Berguna saat jumlah sampel antar kelas tidak seimbang.\n"
            "- **Weighted average:** rata-rata metrik dengan bobot sesuai jumlah sampel setiap kelas.\n"
            "- **Support:** jumlah sampel aktual pada masing-masing kelas.\n"
            "- **Confusion Matrix:** tabel yang membandingkan kelas aktual dengan kelas prediksi. Diagonal berarti prediksi benar; di luar diagonal berarti salah klasifikasi.\n"
            "- **True label:** kelas sebenarnya. **Predicted label:** kelas hasil prediksi model."
        )
    st.markdown("**Cara membaca Confusion Matrix:** lihat nilai diagonal untuk jumlah prediksi benar pada tiap kelas. Nilai di luar diagonal menunjukkan kelas yang tertukar. Periksa juga Precision, Recall, dan F1 per kelas agar kelemahan model pada kelas tertentu tidak tertutup oleh Accuracy keseluruhan.")
    st.info("Cara menjelaskan: ‘Model terbaik tidak ditentukan hanya dari Accuracy. Kami juga melihat Precision, Recall, dan F1-Macro agar performa ketujuh kelas ikut diperhatikan.’")

    st.header("8. Fuzzy Inference System — prioritas inspeksi")
    st.markdown(
        "Setelah model menghasilkan kelas cacat, Fuzzy menjadi lapisan pendukung keputusan untuk menghitung Risk Score. "
        "Notebook menggunakan tiga komponen: confidence prediksi, nilai severity kelas cacat, dan LogOfAreas yang dinormalisasi."
    )
    st.markdown("**Rumus dasar Risk Score pada notebook:**")
    st.latex(r"Risk = 0.40(Confidence) + 0.30(Normalized\ Area) + 0.30(Severity)")
    st.markdown(
        "Selain skor dasar, notebook menghitung fungsi keanggotaan trapezoidal dan triangular untuk confidence "
        "dan area. Aturan accept/reject dapat menyesuaikan skor pada kondisi tertentu. Nilai LogOfAreas diambil "
        "dari data uji asli sebelum standardisasi, kemudian dinormalisasi dengan nilai minimum dan maksimum "
        "LogOfAreas pada data uji."
    )
    st.table(pd.DataFrame([
        ["Accept", "Risk < 0,30", "Dapat diterima berdasarkan aturan sistem"],
        ["Monitor", "0,30 ≤ Risk < 0,55", "Perlu dipantau"],
        ["Rework", "0,55 ≤ Risk < 0,78", "Perlu pengerjaan/perbaikan ulang"],
        ["Reject", "Risk ≥ 0,78", "Masuk kategori penolakan menurut aturan sistem"]
    ], columns=["Keputusan", "Batas Risk Score", "Makna"]))
    with st.expander("Arti istilah Fuzzy", expanded=False):
        st.markdown(
            "- **Fuzzy Logic:** pendekatan yang menangani derajat keanggotaan, tidak hanya benar/salah secara mutlak.\n"
            "- **Membership function:** fungsi yang mengubah nilai input menjadi derajat keanggotaan antara 0 dan 1.\n"
            "- **Trapezoidal MF (trapmf):** fungsi keanggotaan berbentuk trapesium.\n"
            "- **Triangular MF (trimf):** fungsi keanggotaan berbentuk segitiga.\n"
            "- **Confidence:** probabilitas tertinggi yang dikeluarkan model untuk kelas prediksi; bukan jaminan bahwa prediksi pasti benar.\n"
            "- **Severity:** nilai tingkat keparahan yang ditetapkan untuk setiap kelas cacat melalui SEVERITY_MAP.\n"
            "- **LogOfAreas:** fitur yang merepresentasikan logaritma area cacat pada dataset.\n"
            "- **Normalisasi:** mengubah nilai ke skala yang ditentukan, pada tahap ini rentang 0 sampai 1.\n"
            "- **Risk Score:** skor risiko gabungan yang digunakan untuk menentukan kategori prioritas."
        )
    st.warning("Catatan akademik: Accept/Monitor/Rework/Reject adalah kategori keputusan dari aturan pada notebook. Hasil ini merupakan dukungan keputusan berdasarkan fitur dataset, bukan pengganti pemeriksaan mutu fisik atau standar keselamatan industri.")

    st.header("9. Prediksi Real-Time")
    st.markdown(
        "Menu prediksi menerima nilai fitur dari pengguna, menerapkan scaler yang sudah dilatih, memilih kolom GA, "
        "lalu menggunakan final_model (Model D: GA + PSO + MLP) untuk memprediksi kelas dan confidence. "
        "Setelah itu sistem menghitung Risk Score dan kategori inspeksi. Prediksi pada dashboard ini berbasis "
        "input angka fitur, bukan analisis gambar kamera secara langsung."
    )
    st.header("10. Kamus istilah singkat")
    glossary = pd.DataFrame([
        ["Dataset", "Kumpulan data yang digunakan dalam penelitian."],
        ["Fitur (feature)", "Variabel/kolom masukan yang menggambarkan karakteristik sampel."],
        ["Target/label", "Kelas yang ingin diprediksi oleh model."],
        ["Klasifikasi", "Proses memetakan sampel ke salah satu kelas."],
        ["Algoritma", "Langkah komputasi untuk menyelesaikan suatu tugas."],
        ["Model", "Sistem hasil pelatihan yang mempelajari pola dari data."],
        ["Parameter", "Nilai internal model yang dipelajari saat training, misalnya bobot jaringan."],
        ["Hyperparameter", "Pengaturan proses/model yang ditentukan sebelum atau selama pencarian, misalnya jumlah neuron dan learning rate."],
        ["Fitness", "Skor kualitas kandidat pada Genetic Algorithm."],
        ["Iterasi", "Satu putaran pembaruan partikel pada PSO."],
        ["Generasi", "Satu putaran populasi pada GA."],
        ["Validasi silang", "Evaluasi berulang pada beberapa lipatan data training."],
        ["Prediksi", "Keluaran model untuk sampel yang diberikan."],
        ["Artefak", "File hasil penyimpanan model, scaler, label encoder, dan hasil eksperimen untuk dipakai dashboard."]
    ], columns=["Istilah", "Arti sederhana"])
    st.dataframe(glossary, use_container_width=True, hide_index=True)

    st.header("11. Contoh narasi singkat untuk dosen")
    st.success(
        "‘Penelitian ini mengembangkan sistem klasifikasi cacat baja. Data terlebih dahulu dieksplorasi dan "
        "dipersiapkan melalui stratified split serta standardisasi. Genetic Algorithm digunakan untuk memilih "
        "fitur yang relevan, kemudian Particle Swarm Optimization mencari hyperparameter MLP terbaik. "
        "Selanjutnya enam konfigurasi MLP dan 1D-CNN dibandingkan menggunakan metrik evaluasi. Model terpilih "
        "menghasilkan prediksi kelas cacat, lalu Fuzzy Inference System mengolah confidence, severity, dan "
        "ukuran area untuk menghasilkan Risk Score serta prioritas inspeksi.’"
    )

# --------------------------- PREDIKSI REAL-TIME -------------------------------
elif page == "Prediksi Real-Time":
    st.title("🔍 Prediksi Real-Time Cacat Baja")
    st.write(
        "Masukkan nilai 27 fitur. Model utama adalah Model D (GA + PSO + MLP), "
        "sesuai final_model yang disimpan pada Cell 13."
    )
    if X_test_orig is not None and len(X_test_orig):
        default_row = X_test_orig.iloc[0]
        area_min = float(X_test_orig["LogOfAreas"].min())
        area_max = float(X_test_orig["LogOfAreas"].max())
    else:
        default_row = pd.Series(dtype=float)
        area_min, area_max = 0.0, 1.0

    with st.form("prediction_form"):
        st.markdown("### Input karakteristik sampel")
        values = {}
        cols = st.columns(3)
        for i, feature in enumerate(feature_names):
            with cols[i % 3]:
                default_value = float(default_row.get(feature, 0.0))
                values[feature] = st.number_input(
                    feature, value=default_value, format="%.6f",
                    key=f"input_{feature}"
                )
        submitted = st.form_submit_button("Prediksi cacat dan prioritas inspeksi")

    if submitted:
        row = pd.DataFrame([[values[f] for f in feature_names]], columns=feature_names)
        scaled = scaler.transform(row)
        selected_idx = [feature_names.index(f) for f in selected_features]
        model_input = scaled[:, selected_idx]
        model = artifacts["final_model"]
        probabilities = model.predict_proba(model_input)[0]
        pred = int(np.argmax(probabilities))
        class_name = artifacts["le"].inverse_transform([pred])[0]
        confidence = float(np.max(probabilities))

        # Meniru normalisasi LogOfAreas di notebook memakai rentang X_test_orig.
        raw_area = float(values["LogOfAreas"])
        norm_area = (raw_area - area_min) / max(area_max - area_min, 1e-9)
        norm_area = float(np.clip(norm_area, 0.0, 1.0))
        decision, risk_score = fuzzy_inspection(class_name, confidence, norm_area)

        st.success(f"Prediksi kelas cacat: **{class_name}**")
        metric_row([
            ("Confidence Model", f"{confidence:.2%}"),
            ("Fuzzy Risk Score", f"{risk_score:.4f}"),
            ("Prioritas Inspeksi", decision)
        ])
        st.caption(
            "Catatan: prediksi merupakan keluaran model. Confidence bukan jaminan mutu produk. "
            "Normalisasi LogOfAreas menggunakan nilai minimum dan maksimum pada data uji notebook."
        )
        st.markdown("### Probabilitas setiap kelas")
        prob_df = pd.DataFrame({
            "Kelas": artifacts["le"].classes_,
            "Probabilitas": probabilities
        }).sort_values("Probabilitas", ascending=False)
        st.plotly_chart(
            px.bar(prob_df, x="Kelas", y="Probabilitas",
                   title="Probabilitas Prediksi per Kelas"),
            use_container_width=True
        )
