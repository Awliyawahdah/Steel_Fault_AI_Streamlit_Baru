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
        "Evaluasi Model", "Sistem Fuzzy", "Prediksi Real-Time"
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
    st.plotly_chart(
        px.bar(dist, x="Kelas", y="Jumlah", text="Jumlah", title="Distribusi Kelas Cacat Baja"),
        use_container_width=True
    )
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
