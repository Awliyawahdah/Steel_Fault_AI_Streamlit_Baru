"""
Steel Fault AI – Streamlit dashboard untuk artefak hasil revisi notebook X4.
Menampilkan hasil GA, PSO, perbandingan model, confusion matrix, Fuzzy,
dan prediksi satu sampel menggunakan Model D.
"""
from pathlib import Path
import sys
import types
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix

# Definisikan kelas CNN sebelum joblib.load untuk mendukung artefak notebook.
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
            self.epochs, self.batch_size, self.lr = epochs, batch_size, lr
            self.random_state, self.model_, self.classes_ = random_state, None, None
        def fit(self, X, y):
            torch.manual_seed(self.random_state)
            self.classes_ = np.unique(y)
            self.model_ = CNN1DNet(X.shape[1], len(self.classes_))
            criterion = nn.CrossEntropyLoss()
            optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.lr, weight_decay=1e-4)
            loader = DataLoader(TensorDataset(
                torch.tensor(np.asarray(X), dtype=torch.float32),
                torch.tensor(np.asarray(y), dtype=torch.long)),
                batch_size=self.batch_size, shuffle=True)
            self.model_.train()
            for _ in range(self.epochs):
                for bx, by in loader:
                    optimizer.zero_grad()
                    loss = criterion(self.model_(bx), by)
                    loss.backward()
                    optimizer.step()
            return self
        def predict_proba(self, X):
            self.model_.eval()
            with torch.no_grad():
                logits = self.model_(torch.tensor(np.asarray(X), dtype=torch.float32))
            return torch.softmax(logits, dim=1).cpu().numpy()
        def predict(self, X):
            return np.argmax(self.predict_proba(X), axis=1)
except ImportError:
    torch = None

st.set_page_config(page_title="Steel Fault AI", page_icon="🔩", layout="wide")

APP_DIR = Path(__file__).resolve().parent
ARTIFACT_PATH = APP_DIR / "pipeline_artifacts.pkl"
st.sidebar.title("🔩 Steel Fault AI")
st.sidebar.caption("Kelompok X4 | TE2514031")
page = st.sidebar.radio(
    "Navigasi",
    ["Beranda", "Eksplorasi Data", "Genetic Algorithm", "Particle Swarm Optimization",
     "Model Comparison", "Sistem Fuzzy", "Prediksi Real-Time"]
)

@st.cache_resource
def load_artifacts(path, modified):
    return joblib.load(path)

if not ARTIFACT_PATH.exists():
    st.title("🔩 Steel Fault AI")
    st.warning("Artefak pipeline belum ditemukan: pipeline_artifacts.pkl")
    st.markdown(
        "Jalankan notebook revisi sampai Cell 13 atau jalankan `python run_revisi_pipeline.py` "
        "setelah file `data/Faults.NNA` tersedia. File artefak akan dibaca dashboard ini."
    )
    st.stop()

try:
    artifacts = load_artifacts(str(ARTIFACT_PATH), ARTIFACT_PATH.stat().st_mtime)
except Exception as e:
    st.error(f"Gagal membaca pipeline_artifacts.pkl: {e}")
    st.info("Jika error menyebut CNN1DClassifier/CNN1DNet, pastikan PyTorch tersedia dan artefak dibuat dari notebook revisi yang sama.")
    st.stop()

required = ["scaler", "le", "selected_features", "final_model", "comparison_df",
            "confusion_matrix", "pso_curve", "ga_curve", "fuzzy_results_df"]
missing = [k for k in required if k not in artifacts]
if missing:
    st.error("Artefak belum lengkap. Kunci yang belum ada: " + ", ".join(missing))
    st.stop()

class_names = artifacts.get("class_names", list(artifacts["le"].classes_))
comparison = artifacts["comparison_df"].copy()
fuzzy = artifacts["fuzzy_results_df"].copy()
selected_features = list(artifacts["selected_features"])
scaler = artifacts["scaler"]

def metric_row(items):
    cols = st.columns(len(items))
    for col, (label, value) in zip(cols, items):
        col.metric(label, value)

if page == "Beranda":
    st.title("🔩 Steel Fault AI")
    st.subheader("Hybrid Intelligent System untuk Deteksi Cacat Permukaan Baja")
    pso = artifacts.get("pso_params", {})
    metric_row([
        ("Fitur awal", len(artifacts.get("all_feature_names", []))),
        ("Fitur terpilih GA", len(selected_features)),
        ("Best F1-Macro PSO", f'{artifacts.get("pso_best_fitness", 0):.4f}'),
        ("Model", "GA + PSO + MLP")
    ])
    st.markdown("**Alur sistem:** Dataset → Preprocessing → GA (Feature Selection) → "
                "PSO (Hyperparameter Optimization) → MLP/1D-CNN → Fuzzy Inspection.")
    st.markdown("### Hasil hyperparameter PSO")
    metric_row([
        ("Hidden Layer 1", pso.get("h1", "-")),
        ("Hidden Layer 2", pso.get("h2", "-")),
        ("Learning Rate", f'{pso.get("lr", 0):.6f}' if pso else "-")
    ])
    st.markdown("### Ringkasan perbandingan model")
    st.dataframe(comparison, use_container_width=True)

elif page == "Eksplorasi Data":
    st.title("📊 Eksplorasi Data")
    Xtest = artifacts.get("X_test_orig")
    ytest = artifacts.get("y_test")
    if Xtest is not None:
        st.write("Data uji yang disimpan dalam artefak revisi.")
        st.metric("Jumlah sampel uji", len(Xtest))
        st.dataframe(Xtest.describe().T, use_container_width=True)
        if ytest is not None:
            labels = artifacts["le"].inverse_transform(np.asarray(ytest, dtype=int))
            dist = pd.Series(labels).value_counts().rename_axis("Kelas").reset_index(name="Jumlah")
            st.plotly_chart(px.bar(dist, x="Kelas", y="Jumlah", title="Distribusi kelas pada data uji"), use_container_width=True)
    else:
        st.info("Data uji tidak ditemukan dalam artefak.")

elif page == "Genetic Algorithm":
    st.title("🧬 Genetic Algorithm – Feature Selection")
    ga_runs = artifacts.get("ga_all_results", [])
    if ga_runs:
        rows = []
        fig = go.Figure()
        for run in ga_runs:
            fig.add_trace(go.Scatter(y=run["curve"], mode="lines+markers", name=f'Run {run["run"]}'))
            rows.append({k: run.get(k) for k in ["run", "seed", "fitness", "f1_macro", "n_features", "evaluations", "unique_combinations", "cv_trainings"]})
        fig.update_layout(title="GA Convergence", xaxis_title="Generasi", yaxis_title="Best Fitness")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
    else:
        curve = artifacts.get("ga_curve", [])
        st.line_chart(pd.DataFrame({"Best Fitness": curve}))
    st.metric("Jumlah fitur terpilih", len(selected_features))
    st.write("Fitur terpilih:", ", ".join(selected_features))
    freq = artifacts.get("ga_feature_freq", {})
    if freq:
        fdf = pd.DataFrame({"Fitur": list(freq.keys()), "Frekuensi": list(freq.values())}).sort_values("Frekuensi")
        st.plotly_chart(px.bar(fdf, x="Frekuensi", y="Fitur", orientation="h", title="Frekuensi seleksi fitur"), use_container_width=True)

elif page == "Particle Swarm Optimization":
    st.title("🌊 Particle Swarm Optimization – Hyperparameter Tuning")
    params = artifacts.get("pso_params", {})
    metric_row([
        ("Hidden Layer 1", params.get("h1", "-")),
        ("Hidden Layer 2", params.get("h2", "-")),
        ("Learning Rate", f'{params.get("lr", 0):.6f}' if params else "-"),
        ("Best F1-Macro (CV)", f'{artifacts.get("pso_best_fitness", 0):.4f}')
    ])
    curve = artifacts.get("pso_curve", [])
    if curve:
        pso_df = pd.DataFrame({"Iterasi": np.arange(1, len(curve)+1), "Global Best F1 (CV)": curve})
        st.plotly_chart(px.line(pso_df, x="Iterasi", y="Global Best F1 (CV)", markers=True, title="PSO Convergence"), use_container_width=True)
    st.markdown("#### Posisi hyperparameter terpilih")
    pso_cfg = artifacts.get("pso_config", {})
    bounds = [pso_cfg.get("h1_bounds", [32,128]), pso_cfg.get("h2_bounds", [16,96]), pso_cfg.get("lr_bounds", [0.0005,0.01])]
    vals = [params.get("h1", 0), params.get("h2", 0), params.get("lr", 0)]
    pos_df = pd.DataFrame({"Parameter": ["Hidden Layer 1", "Hidden Layer 2", "Learning Rate"],
                           "Nilai terpilih": vals, "Batas minimum": [b[0] for b in bounds],
                           "Batas maksimum": [b[1] for b in bounds]})
    st.dataframe(pos_df, use_container_width=True)
    stats = artifacts.get("pso_stats", {})
    if stats:
        metric_row([("Evaluasi kandidat", stats.get("evaluations", "-")),
                    ("Kombinasi unik", stats.get("unique_combinations", "-")),
                    ("Total CV fits", stats.get("cv_trainings", "-"))])

elif page == "Model Comparison":
    st.title("📈 Model Comparison")
    st.dataframe(comparison, use_container_width=True)
    if "F1-Score (Macro)" in comparison.columns:
        plot_df = comparison.reset_index()
        st.plotly_chart(px.bar(plot_df, x=plot_df.columns[0], y="F1-Score (Macro)", color=plot_df.columns[0],
                               title="Perbandingan F1-Score Macro"), use_container_width=True)
    cm = np.asarray(artifacts["confusion_matrix"])
    st.subheader("Confusion Matrix – Model D (GA + PSO + MLP)")
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    st.dataframe(cm_df.style.background_gradient(cmap="Blues"), use_container_width=True)
    if "confusion_matrix_cnn" in artifacts:
        st.subheader("Confusion Matrix – Model F (GA + 1D-CNN)")
        cmcnn = pd.DataFrame(artifacts["confusion_matrix_cnn"], index=class_names, columns=class_names)
        st.dataframe(cmcnn.style.background_gradient(cmap="Greens"), use_container_width=True)
    if "classification_report" in artifacts:
        st.subheader("Classification Report – Model D")
        st.code(str(artifacts["classification_report"]))

elif page == "Sistem Fuzzy":
    st.title("🧠 Fuzzy Inference System")
    st.caption("Prioritas inspeksi: Accept – Monitor – Rework – Reject")
    st.dataframe(fuzzy, use_container_width=True)
    if not fuzzy.empty and "Priority" in fuzzy.columns:
        counts = fuzzy["Priority"].value_counts().rename_axis("Prioritas").reset_index(name="Jumlah")
        st.plotly_chart(px.pie(counts, names="Prioritas", values="Jumlah", title="Distribusi Inspection Priority"), use_container_width=True)
    if not fuzzy.empty and "Risk_Score" in fuzzy.columns:
        st.plotly_chart(px.histogram(fuzzy, x="Risk_Score", nbins=30, title="Distribusi Fuzzy Risk Score"), use_container_width=True)

elif page == "Prediksi Real-Time":
    st.title("🔍 Prediksi Real-Time Cacat Baja")
    st.write("Masukkan nilai 27 fitur baja. Model utama yang digunakan adalah Model D (GA + PSO + MLP).")
    feature_names = artifacts.get("all_feature_names", [])
    defaults = artifacts.get("X_test_orig")
    default_row = defaults.iloc[0] if defaults is not None and len(defaults) else pd.Series(dtype=float)
    with st.form("prediction_form"):
        values = {}
        cols = st.columns(3)
        for i, feature in enumerate(feature_names):
            with cols[i % 3]:
                values[feature] = st.number_input(feature, value=float(default_row.get(feature, 0.0)), format="%.5f")
        submitted = st.form_submit_button("Prediksi cacat")
    if submitted:
        row = pd.DataFrame([[values[f] for f in feature_names]], columns=feature_names)
        scaled = scaler.transform(row)
        selected_idx = [feature_names.index(f) for f in selected_features]
        model_input = scaled[:, selected_idx]
        model = artifacts["final_model"]
        pred = int(model.predict(model_input)[0])
        class_name = artifacts["le"].inverse_transform([pred])[0]
        if hasattr(model, "predict_proba"):
            confidence = float(np.max(model.predict_proba(model_input)[0]))
        else:
            confidence = 0.0
        st.success(f"Prediksi kelas cacat: **{class_name}**")
        st.metric("Confidence", f"{confidence:.2%}")
        st.caption("Catatan: confidence adalah probabilitas keluaran model, bukan jaminan mutu produk.")
