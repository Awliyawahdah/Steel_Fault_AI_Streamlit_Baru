"""
Training pipeline hasil revisi notebook Kelompok X4.
Jalankan dari folder proyek setelah menaruh data/Faults.NNA.
Perintah: python run_revisi_pipeline.py
Output: pipeline_artifacts.pkl
"""


# ================== NOTEBOOK CELL 1 ==================

# Cell 1 – Install & Import
# Jalankan `pip install scikit-learn pandas numpy matplotlib seaborn joblib` jika belum terpasang

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from pathlib import Path

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from math import comb
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
import warnings
warnings.filterwarnings('ignore')

# PyTorch untuk 1D-CNN (Model E & F) – notebook tetap berjalan tanpa torch,
# namun Model E/F akan dilewati dan artefak CNN tidak dibuat
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print('⚠️ PyTorch tidak ditemukan – Model E/F (1D-CNN) dilewati.')
    print('   Install: pip install torch --index-url https://download.pytorch.org/whl/cpu')

# Column names from Faults27x7_var
ALL_FEATURES = [
    'X_Minimum', 'X_Maximum', 'Y_Minimum', 'Y_Maximum',
    'Pixels_Areas', 'X_Perimeter', 'Y_Perimeter',
    'Sum_of_Luminosity', 'Minimum_of_Luminosity', 'Maximum_of_Luminosity',
    'Length_of_Conveyer', 'TypeOfSteel_A300', 'TypeOfSteel_A400',
    'Steel_Plate_Thickness', 'Edges_Index', 'Empty_Index', 'Square_Index',
    'Outside_X_Index', 'Edges_X_Index', 'Edges_Y_Index', 'Outside_Global_Index',
    'LogOfAreas', 'Log_X_Index', 'Log_Y_Index',
    'Orientation_Index', 'Luminosity_Index', 'SigmoidOfAreas'
]
TARGET_CLASSES = ['Pastry', 'Z_Scratch', 'K_Scatch', 'Stains', 'Dirtiness', 'Bumps', 'Other_Faults']
print('Library berhasil dimuat! Fitur:', len(ALL_FEATURES), '| Kelas:', len(TARGET_CLASSES))


# ================== NOTEBOOK CELL 2 ==================

# Cell 2 – Load Dataset dari file lokal (Faults.NNA + Faults27x7_var)
# Pastikan folder 'data/' berisi kedua file tersebut

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / 'data'
all_col_names = ALL_FEATURES + TARGET_CLASSES  # 34 kolom total

df = pd.read_csv(DATA_DIR / 'Faults.NNA', sep=r'\s+', header=None, names=all_col_names)

X = df[ALL_FEATURES].copy().reset_index(drop=True)

# Konversi 7 kolom target biner (one-hot) → 1 label kelas cacat
y_label = df[TARGET_CLASSES].idxmax(axis=1).reset_index(drop=True)
le = LabelEncoder()
y = le.fit_transform(y_label)

print(f'Dimensi Fitur (X)  : {X.shape}')
print(f'Missing Values     : {X.isnull().sum().sum()}')
print(f'Jumlah Kelas       : {len(np.unique(y))} ({list(le.classes_)})')
print('\nDistribusi 7 Kelas Defect:')
print(y_label.value_counts().to_string())

# Statistik deskriptif
print('\nStatistik Fitur (5 pertama):')
print(X.describe().iloc[:, :5].to_string())


# ================== NOTEBOOK CELL 3 ==================

# Cell 3 – Visualisasi EDA: Distribusi Kelas & Heatmap Korelasi

fig, axes = plt.subplots(1, 2, figsize=(16, 5))

# (a) Bar chart distribusi kelas
counts = y_label.value_counts().sort_index()
bars = axes[0].bar(counts.index, counts.values,
                   color=sns.color_palette('Blues_d', len(counts)), edgecolor='white')
for bar in bars:
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                 str(int(bar.get_height())), ha='center', va='bottom', fontsize=9)
axes[0].set_title('Distribusi 7 Kelas Cacat Baja', fontweight='bold')
axes[0].set_xlabel('Kelas Cacat'); axes[0].set_ylabel('Jumlah Sampel')
axes[0].tick_params(axis='x', rotation=15)

# (b) Heatmap korelasi (subset 14 fitur pertama agar terbaca)
corr14 = X[ALL_FEATURES[:14]].corr()
mask14 = np.triu(np.ones_like(corr14, dtype=bool))
sns.heatmap(corr14, mask=mask14, cmap='coolwarm', center=0,
            linewidths=0.3, annot=False, ax=axes[1],
            cbar_kws={'shrink': 0.8})
axes[1].set_title('Korelasi Fitur Integer (14 pertama)', fontweight='bold')

plt.tight_layout()
plt.savefig('plot_eda.png', dpi=120, bbox_inches='tight')
plt.show()
print('Plot EDA disimpan → plot_eda.png')


# ================== NOTEBOOK CELL 4 ==================

# Cell 4 – Preprocessing: Stratified Split + StandardScaler
# FIX-3: Simpan X_test_orig SEBELUM scaling agar Fuzzy layer bisa baca LogOfAreas asli

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
X_test_orig = X_test.copy().reset_index(drop=True)   # ← FIX-3: simpan sebelum scaling!
X_train = X_train.reset_index(drop=True)
X_test  = X_test.reset_index(drop=True)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)              # X_test_orig tidak terpengaruh

print(f'Train : {X_train_sc.shape} | Test : {X_test_sc.shape}')
print(f'Distribusi kelas train : {dict(zip(*np.unique(y_train, return_counts=True)))}')
print(f'Distribusi kelas test  : {dict(zip(*np.unique(y_test,  return_counts=True)))}')

# Data mentah untuk fitness CV: scaler akan di-fit dalam setiap training fold.
X_train_raw = X_train.to_numpy(dtype=np.float64, copy=True)
X_test_raw = X_test.to_numpy(dtype=np.float64, copy=True)

assert list(X_train.columns) == list(X_test.columns) == ALL_FEATURES
assert X_train_raw.shape == X_train_sc.shape == (len(y_train), len(ALL_FEATURES))
assert X_test_raw.shape == X_test_sc.shape == (len(y_test), len(ALL_FEATURES))
assert np.isfinite(X_train_raw).all() and np.isfinite(X_test_raw).all(), 'Data mengandung NaN/inf.'
assert X_test_orig.equals(X_test)

print('\nValidasi dimensi:')
print('Raw train / scaled train:', X_train_raw.shape, X_train_sc.shape)
print('Raw test  / scaled test :', X_test_raw.shape, X_test_sc.shape)



# ================== NOTEBOOK CELL 5 ==================

# Cell 5 – Genetic Algorithm (GA) Feature Selection
# 5.1 Konfigurasi eksperimen (ubah di sini, bukan di fungsi)
GA_CONFIG = dict(
    pop_size=12, generations=10, crossover_rate=0.8, mut_rate=0.1,
    tournament_size=2, elitism_count=1, min_features=3, max_features=15,
    feature_penalty=0.001, cv_folds=3, cv_seed=42, n_jobs=2
)
GA_MODEL_CONFIG = dict(hidden_layer_sizes=(64,), max_iter=60, random_state=42)
GA_RUNS = 3
GA_SEED = 42
GA_SEED_STEP = 7

n_features_total = X_train_raw.shape[1]
assert 1 <= GA_CONFIG['min_features'] <= GA_CONFIG['max_features'] <= n_features_total
assert GA_RUNS >= 1 and GA_SEED_STEP > 0
GA_SEARCH_SPACE = sum(comb(n_features_total, k) for k in range(
    GA_CONFIG['min_features'], GA_CONFIG['max_features'] + 1))
GA_MAX_EVALUATIONS = GA_CONFIG['pop_size'] * GA_CONFIG['generations'] * GA_RUNS
print('=== GA CONFIGURATION ===')
print(GA_CONFIG)
print('Model:', GA_MODEL_CONFIG, '| Runs:', GA_RUNS)
print(f'Ruang pencarian: {GA_SEARCH_SPACE:,} kombinasi')
print('Maksimum pemeriksaan kandidat:', GA_MAX_EVALUATIONS)
print('Maksimum CV fits:', GA_MAX_EVALUATIONS * GA_CONFIG['cv_folds'])

# 5.2 Repair: jumlah gen aktif selalu di antara min_features dan max_features.
def repair_chromosome(chromosome, min_features, max_features, rng):
    chromosome = chromosome.copy()
    k = int(chromosome.sum())
    if k < min_features:
        idx = rng.choice(np.flatnonzero(chromosome == 0), min_features-k, replace=False)
        chromosome[idx] = 1
    elif k > max_features:
        idx = rng.choice(np.flatnonzero(chromosome == 1), k-max_features, replace=False)
        chromosome[idx] = 0
    return chromosome

# 5.3 Fitness: Pipeline memastikan StandardScaler di-fit ulang untuk setiap fold.
def evaluate_ga_fitness(chromosome, X_tr, y_tr, cv, feature_penalty, n_jobs, model_config):
    idx = np.flatnonzero(chromosome)
    clf = Pipeline([
        ('scaler', StandardScaler()),
        ('mlp', MLPClassifier(**model_config))
    ])
    f1_cv = float(cross_val_score(clf, X_tr[:, idx], y_tr, cv=cv,
        scoring='f1_macro', n_jobs=n_jobs, error_score='raise').mean())
    penalty = float(feature_penalty * len(idx) / X_tr.shape[1])
    return {'fitness': f1_cv - penalty, 'f1_macro': f1_cv, 'penalty': penalty}

# 5.4 GA: tournament selection, single-point crossover, bit-flip mutation, elitism.
def run_ga(X_tr, y_tr, *, pop_size, generations, crossover_rate, mut_rate,
           tournament_size, elitism_count, min_features, max_features,
           feature_penalty, cv_folds, cv_seed, n_jobs, model_config, seed):
    rng = np.random.default_rng(seed)
    X_tr, y_tr = np.asarray(X_tr), np.asarray(y_tr)
    n_feat = X_tr.shape[1]
    assert n_feat >= 2 and len(X_tr) == len(y_tr)
    assert 1 <= min_features <= max_features <= n_feat
    assert 0 <= crossover_rate <= 1 and 0 <= mut_rate <= 1
    assert 2 <= tournament_size <= pop_size and 1 <= elitism_count < pop_size
    assert generations >= 1 and feature_penalty >= 0
    assert 2 <= cv_folds <= np.unique(y_tr, return_counts=True)[1].min()
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=cv_seed)

    pop = rng.integers(0, 2, size=(pop_size, n_feat))
    pop = np.stack([repair_chromosome(c, min_features, max_features, rng) for c in pop])
    best_chrom, best_fit, best_details = None, -np.inf, None
    curve, cache = [], {}
    evaluations = crossover_count = mutation_count = offspring_count = 0

    for g in range(generations):
        assert pop.shape == (pop_size, n_feat)
        assert np.isin(pop, [0, 1]).all()
        assert np.all((pop.sum(axis=1) >= min_features) & (pop.sum(axis=1) <= max_features))
        fits = np.empty(pop_size)
        for i, ind in enumerate(pop):
            key = tuple(ind.tolist())
            evaluations += 1
            if key not in cache:
                cache[key] = evaluate_ga_fitness(ind, X_tr, y_tr, cv,
                    feature_penalty, n_jobs, model_config)
            fits[i] = cache[key]['fitness']

        b_idx = int(np.argmax(fits))
        if fits[b_idx] > best_fit:
            best_fit = float(fits[b_idx])
            best_chrom = pop[b_idx].copy()
            best_details = cache[tuple(best_chrom.tolist())].copy()
        curve.append(best_fit)
        print(f'Gen {g+1:02d}/{generations} | Fitness={best_fit:.5f} | '
              f'F1={best_details["f1_macro"]:.5f} | Fitur={best_chrom.sum()} | Unik={len(cache)}')
        if g == generations - 1:
            break

        elite_idx = np.argsort(-fits, kind='stable')[:elitism_count]
        new_pop = [pop[i].copy() for i in elite_idx]
        def tournament_selection():
            candidates = rng.choice(pop_size, tournament_size, replace=False)
            return pop[candidates[np.argmax(fits[candidates])]].copy()

        while len(new_pop) < pop_size:
            p1, p2 = tournament_selection(), tournament_selection()
            offspring_count += 1
            if rng.random() < crossover_rate:
                cut = int(rng.integers(1, n_feat))
                child = np.concatenate([p1[:cut], p2[cut:]])
                crossover_count += 1
            else:
                child = p1.copy()
            mask = rng.random(n_feat) < mut_rate
            child[mask] = 1 - child[mask]
            mutation_count += int(mask.sum())
            new_pop.append(repair_chromosome(child, min_features, max_features, rng))
        pop = np.stack(new_pop)

    assert evaluations == pop_size * generations
    assert min_features <= best_chrom.sum() <= max_features
    assert np.all(np.diff(curve) >= 0)
    stats = dict(best_details, n_features=int(best_chrom.sum()),
        evaluations=evaluations, unique_combinations=len(cache),
        cache_hits=evaluations-len(cache), cv_trainings=len(cache)*cv_folds,
        crossover_count=crossover_count, mutation_count=mutation_count,
        offspring_count=offspring_count, population_shape=pop.shape,
        evaluated_keys=set(cache))
    return best_chrom, best_fit, curve, stats

# 5.5 Eksekusi independent runs. Nama variabel asli dipertahankan.
ga_runs_fit, ga_all_data = [], []
best_overall_chrom, best_overall_fit, best_ga_curve = None, -np.inf, []
best_ga_stats = None
all_unique_chromosomes = set()
for r in range(GA_RUNS):
    run_seed = GA_SEED + r * GA_SEED_STEP
    print(f'\n=== GA RUN {r+1}/{GA_RUNS} | seed={run_seed} ===')
    ch, fit, crv, stats = run_ga(X_train_raw, y_train, seed=run_seed,
                                model_config=GA_MODEL_CONFIG, **GA_CONFIG)
    ga_runs_fit.append(fit)
    all_unique_chromosomes.update(stats['evaluated_keys'])
    # Key asli (run, fitness, chromosome, curve, n_features) untuk Cell 6 & 13.
    record = {k:v for k,v in stats.items() if k != 'evaluated_keys'}
    ga_all_data.append(dict(record, run=r+1, seed=run_seed, chromosome=ch.copy(), curve=crv.copy()))
    if fit > best_overall_fit:
        best_overall_fit, best_overall_chrom, best_ga_curve = fit, ch.copy(), crv.copy()
        best_ga_stats = stats.copy()

sel_idx = np.flatnonzero(best_overall_chrom)
selected_features = X.columns[sel_idx].tolist()
assert len(best_overall_chrom) == len(ALL_FEATURES)
assert GA_CONFIG['min_features'] <= len(sel_idx) <= GA_CONFIG['max_features']
feature_reduction = 100 * (1 - len(sel_idx)/n_features_total)
summary_cols = ['run','seed','fitness','f1_macro','penalty','n_features',
    'evaluations','unique_combinations','cache_hits','cv_trainings',
    'crossover_count','mutation_count','offspring_count']
ga_summary_df = pd.DataFrame(ga_all_data)[summary_cols]
assert ga_summary_df['evaluations'].sum() == GA_MAX_EVALUATIONS
print('\n=== GA SUMMARY ===')
print(ga_summary_df.round(6).to_string(index=False))
print(f'Best fitness: {best_overall_fit:.6f} | F1-Macro: {best_ga_stats["f1_macro"]:.6f} | '
      f'Penalti: {best_ga_stats["penalty"]:.6f}')
print(f'Mean fitness: {np.mean(ga_runs_fit):.6f} | Std: {np.std(ga_runs_fit):.6f}')
print('Total kandidat diperiksa:', ga_summary_df['evaluations'].sum())
print('Kombinasi unik lintas run:', len(all_unique_chromosomes))
print('Total CV fits:', ga_summary_df['cv_trainings'].sum())
print(f'Fitur terpilih ({len(sel_idx)}/{n_features_total}), reduksi {feature_reduction:.2f}%:')
print(selected_features)



# ================== NOTEBOOK CELL 6 ==================

# Cell 6 – Visualisasi GA
fig, axes = plt.subplots(2, 2, figsize=(17, 11))
palette = sns.color_palette('tab10', GA_RUNS)

# Convergence: fitness yang sudah dikurangi penalti, bukan F1 murni.
for i, d in enumerate(ga_all_data):
    axes[0, 0].plot(range(1, len(d['curve'])+1), d['curve'], color=palette[i],
                    marker='o', label=f"Run {d['run']} (fitness={d['fitness']:.4f})")
axes[0, 0].set(xlabel='Generasi', ylabel='Best fitness', title='GA convergence')
axes[0, 0].legend(); axes[0, 0].grid(alpha=0.3)

# freq harus tetap tersedia untuk Cell 13 (artefak dashboard).
freq = np.stack([d['chromosome'] for d in ga_all_data]).mean(axis=0)
feat_freq_df = pd.DataFrame({'Feature': ALL_FEATURES, 'Frequency': freq}).sort_values('Frequency')
colors = ['#4682B4' if f in selected_features else '#B0C4DE' for f in feat_freq_df['Feature']]
axes[0, 1].barh(feat_freq_df['Feature'], feat_freq_df['Frequency'], color=colors)
axes[0, 1].set(xlabel='Frekuensi (0–1)', title='Frekuensi seleksi pada solusi terbaik tiap run', xlim=(0, 1.05))
axes[0, 1].tick_params(axis='y', labelsize=8)

run_labels = [f"Run {d['run']}" for d in ga_all_data]
bars = axes[1, 0].bar(run_labels, ga_summary_df['n_features'], color=palette)
axes[1, 0].bar_label(bars)
axes[1, 0].axhline(GA_CONFIG['min_features'], color='green', linestyle='--', label='Min')
axes[1, 0].axhline(GA_CONFIG['max_features'], color='red', linestyle='--', label='Max')
axes[1, 0].set(ylabel='Jumlah fitur', title='Jumlah fitur terbaik per run', ylim=(0, n_features_total+2))
axes[1, 0].legend()

p = np.arange(GA_RUNS); width = 0.35
b1 = axes[1, 1].bar(p-width/2, ga_summary_df['evaluations'], width, label='Kandidat diperiksa')
b2 = axes[1, 1].bar(p+width/2, ga_summary_df['unique_combinations'], width, label='Kombinasi unik per run')
axes[1, 1].bar_label(b1); axes[1, 1].bar_label(b2)
axes[1, 1].set_xticks(p, run_labels)
axes[1, 1].set(ylabel='Jumlah', title='GA evaluation budget', ylim=(0, GA_CONFIG['pop_size']*GA_CONFIG['generations']*1.25))
axes[1, 1].legend()
plt.tight_layout(); plt.savefig('plot_ga.png', dpi=120, bbox_inches='tight'); plt.show()
print('Plot GA disimpan → plot_ga.png')



# ================== NOTEBOOK CELL 7 ==================

# Cell 7 – Particle Swarm Optimization (PSO), 3-D
# 7.1 Konfigurasi: optimasi h1, h2, learning_rate_init MLP.
PSO_CONFIG = dict(n_particles=6, iterations=6, w=0.7, c1=1.5, c2=1.5,
    h1_bounds=(32,128), h2_bounds=(16,96), lr_bounds=(0.0005,0.01),
    cv_folds=GA_CONFIG['cv_folds'], cv_seed=GA_CONFIG['cv_seed'],
    n_jobs=GA_CONFIG['n_jobs'], seed=42)
PSO_MODEL_CONFIG = dict(max_iter=80, random_state=42)
PSO_MAX_EVALUATIONS = PSO_CONFIG['n_particles'] * PSO_CONFIG['iterations']
print('=== PSO CONFIGURATION ===')
print(PSO_CONFIG)
print('Model:', PSO_MODEL_CONFIG)
print('Maksimum kandidat:', PSO_MAX_EVALUATIONS)
print('Maksimum CV fits:', PSO_MAX_EVALUATIONS * PSO_CONFIG['cv_folds'])

# 7.2 Gunakan indeks GA yang sama untuk raw dan scaled data.
X_train_ga_raw = X_train_raw[:, sel_idx]
X_test_ga_raw = X_test_raw[:, sel_idx]
X_train_ga = X_train_sc[:, sel_idx]
X_test_ga = X_test_sc[:, sel_idx]
k = len(selected_features)
assert X_train_ga_raw.shape == X_train_ga.shape == (len(y_train), k)
assert X_test_ga_raw.shape == X_test_ga.shape == (len(y_test), k)
assert GA_CONFIG['min_features'] <= k <= GA_CONFIG['max_features']

# 7.3 PSO: evaluasi menggunakan data raw dan scaling di dalam tiap fold.
def run_pso(X_tr, y_tr, *, n_particles, iterations, w, c1, c2, h1_bounds,
            h2_bounds, lr_bounds, cv_folds, cv_seed, n_jobs, seed, model_config):
    rng = np.random.default_rng(seed)
    X_tr, y_tr = np.asarray(X_tr), np.asarray(y_tr)
    assert len(X_tr) == len(y_tr)
    assert n_particles >= 2 and iterations >= 1 and min(w,c1,c2) >= 0
    assert 1 <= h1_bounds[0] <= h1_bounds[1] and 1 <= h2_bounds[0] <= h2_bounds[1]
    assert 0 < lr_bounds[0] <= lr_bounds[1]
    assert 2 <= cv_folds <= np.unique(y_tr, return_counts=True)[1].min()
    low = np.array([h1_bounds[0], h2_bounds[0], lr_bounds[0]], dtype=float)
    high = np.array([h1_bounds[1], h2_bounds[1], lr_bounds[1]], dtype=float)
    dims = len(low)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=cv_seed)
    pos = rng.uniform(low, high, size=(n_particles,dims))
    vel = np.zeros_like(pos)
    pbest_pos = pos.copy(); pbest_val = np.full(n_particles,-np.inf)
    gbest_pos, gbest_val, curve = None, -np.inf, []
    evaluations = 0
    unique_params = set()

    for it in range(iterations):
        assert pos.shape == vel.shape == pbest_pos.shape == (n_particles,dims)
        assert np.all((pos >= low) & (pos <= high))
        for i in range(n_particles):
            # Pertahankan decoding integer seperti notebook asli.
            h1,h2,lr = int(pos[i,0]),int(pos[i,1]),float(pos[i,2])
            unique_params.add((h1,h2,lr))
            clf = Pipeline([('scaler',StandardScaler()), ('mlp', MLPClassifier(
                hidden_layer_sizes=(h1,h2), learning_rate_init=lr, **model_config))])
            score = float(cross_val_score(clf, X_tr, y_tr, cv=cv, scoring='f1_macro',
                          n_jobs=n_jobs, error_score='raise').mean())
            evaluations += 1
            if score > pbest_val[i]:
                pbest_val[i], pbest_pos[i] = score, pos[i].copy()
            if score > gbest_val:
                gbest_val, gbest_pos = score, pos[i].copy()
        curve.append(gbest_val)
        print(f'Iter {it+1:02d}/{iterations} | F1={gbest_val:.5f} | '
              f'h1={int(gbest_pos[0])} h2={int(gbest_pos[1])} lr={gbest_pos[2]:.6f}')
        if it == iterations-1:
            break
        for i in range(n_particles):
            r1,r2 = rng.random(dims),rng.random(dims)
            vel[i] = w*vel[i]+c1*r1*(pbest_pos[i]-pos[i])+c2*r2*(gbest_pos-pos[i])
            pos[i] = np.clip(pos[i]+vel[i],low,high)

    assert evaluations == n_particles*iterations
    assert np.all((gbest_pos >= low) & (gbest_pos <= high))
    assert np.all(np.diff(curve) >= 0)
    stats = dict(evaluations=evaluations, unique_combinations=len(unique_params),
        cv_trainings=evaluations*cv_folds, position_shape=pos.shape,
        velocity_shape=vel.shape, pbest_shape=pbest_pos.shape, gbest_shape=gbest_pos.shape)
    return gbest_pos, gbest_val, curve, stats

# 7.4 Eksekusi. Nama output asli diperlukan Cell 9–13.
best_pso_pos,best_pso_fit,pso_curve,pso_stats = run_pso(
    X_train_ga_raw,y_train,model_config=PSO_MODEL_CONFIG,**PSO_CONFIG)
opt_h1,opt_h2,opt_lr = int(best_pso_pos[0]),int(best_pso_pos[1]),float(best_pso_pos[2])
assert PSO_CONFIG['h1_bounds'][0] <= opt_h1 <= PSO_CONFIG['h1_bounds'][1]
assert PSO_CONFIG['h2_bounds'][0] <= opt_h2 <= PSO_CONFIG['h2_bounds'][1]
assert PSO_CONFIG['lr_bounds'][0] <= opt_lr <= PSO_CONFIG['lr_bounds'][1]
print('\n=== PSO FINAL RESULT ===')
print(f'Hidden layers: ({opt_h1}, {opt_h2}) | Learning rate: {opt_lr:.6f}')
print(f'Best F1-Macro CV: {best_pso_fit:.6f}')
print('Kandidat diperiksa:',pso_stats['evaluations'],'| Kombinasi unik:',pso_stats['unique_combinations'])
print('Total CV fits:',pso_stats['cv_trainings'])

matrix_summary = pd.DataFrame({
    'Tahapan':['Before scaling','After scaling','After GA (raw)','After GA (scaled)','After PSO (scaled)'],
    'Training':[X_train_raw.shape,X_train_sc.shape,X_train_ga_raw.shape,X_train_ga.shape,X_train_ga.shape],
    'Testing':[X_test_raw.shape,X_test_sc.shape,X_test_ga_raw.shape,X_test_ga.shape,X_test_ga.shape]})
internal_matrix_df = pd.DataFrame({
    'Matrix':['GA Population','GA Best Chromosome','PSO Position','PSO Velocity','PSO Personal Best','PSO Global Best'],
    'Shape':[best_ga_stats['population_shape'],best_overall_chrom.shape,pso_stats['position_shape'],
             pso_stats['velocity_shape'],pso_stats['pbest_shape'],pso_stats['gbest_shape']]})
print('\n=== DATASET MATRIX DIMENSIONS ===')
print(matrix_summary.to_string(index=False))
print('\n=== INTERNAL MATRIX DIMENSIONS ===')
print(internal_matrix_df.to_string(index=False))
print('Validasi dimensi GA–PSO berhasil.')



# ================== NOTEBOOK CELL 8 ==================

# Cell 8 – Visualisasi PSO convergence dan posisi hyperparameter
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
axes[0].plot(range(1,len(pso_curve)+1),pso_curve,color='#2C4A6E',marker='s',linewidth=2)
axes[0].set(xlabel='Iterasi',ylabel='Global Best F1-Macro (CV)',title='PSO convergence')
axes[0].grid(alpha=0.3)
axes[0].text(0.03,0.05,f'Best F1: {best_pso_fit:.4f}\nKandidat: {pso_stats["evaluations"]}\nCV fits: {pso_stats["cv_trainings"]}',
    transform=axes[0].transAxes,va='bottom',bbox=dict(facecolor='white',alpha=0.8))

names = ['Hidden Layer 1','Hidden Layer 2','Learning Rate']
values = np.array([opt_h1,opt_h2,opt_lr],dtype=float)
bounds = np.array([PSO_CONFIG['h1_bounds'],PSO_CONFIG['h2_bounds'],PSO_CONFIG['lr_bounds']],dtype=float)
lo,hi = bounds[:,0],bounds[:,1]
# Normalisasi hanya untuk visualisasi; hyperparameter asli tidak diubah.
normalized = np.divide(values-lo,hi-lo,out=np.zeros_like(values),where=hi!=lo)
positions = np.arange(3)
axes[1].barh(positions,np.ones(3),color='#E5E7EB')
axes[1].barh(positions,normalized,color='#4682B4')
axes[1].scatter(normalized,positions,color='#2C4A6E',zorder=3)
for i,label in enumerate([str(opt_h1),str(opt_h2),f'{opt_lr:.6f}']):
    axes[1].text(1.03,i,label,va='center')
axes[1].set_yticks(positions,names); axes[1].invert_yaxis()
axes[1].set_xticks([0,.25,.5,.75,1],['Min','25%','50%','75%','Max'])
axes[1].set(xlim=(0,1.25),title='Posisi hyperparameter terpilih',xlabel='Posisi relatif terhadap batas pencarian')
plt.tight_layout(); plt.savefig('plot_pso.png',dpi=120,bbox_inches='tight'); plt.show()
print('Plot PSO disimpan → plot_pso.png')



# ================== NOTEBOOK CELL 9 ==================

# Cell 9 – Eksperimen Pembanding: Model A–F (MLP & 1D-CNN)
# FIX-4: Gunakan print() / to_string() agar berfungsi di script mode (bukan hanya Jupyter)
# UPDATE: Model E & F (1D-CNN PyTorch) – arsitektur identik dengan kelompok_x4_hybrid_pipeline.py

# --- Definisi 1D-CNN (PyTorch) --------------------------------------------------
if TORCH_AVAILABLE:
    class CNN1DNet(nn.Module):
        """Arsitektur 1D-CNN untuk fitur tabular baja (input diperlakukan sebagai 1 channel)."""

        def __init__(self, in_features, num_classes=7):
            super().__init__()
            self.conv1 = nn.Conv1d(1, 32, kernel_size=3, padding=1)
            self.bn1   = nn.BatchNorm1d(32)
            self.relu  = nn.ReLU()
            self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
            self.bn2   = nn.BatchNorm1d(64)
            self.adaptive_pool = nn.AdaptiveAvgPool1d(4)
            self.fc = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(64 * 4, 64),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(64, num_classes),
            )

        def forward(self, x):
            if x.dim() == 2:
                x = x.unsqueeze(1)                     # (batch, fitur) → (batch, 1, fitur)
            x = self.relu(self.bn1(self.conv1(x)))
            x = self.relu(self.bn2(self.conv2(x)))
            x = self.adaptive_pool(x)
            x = torch.flatten(x, 1)
            return self.fc(x)


    class CNN1DClassifier:
        """Wrapper sklearn-compatible (fit / predict / predict_proba) untuk CNN1DNet."""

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
            self.model_ = CNN1DNet(in_features=X.shape[1], num_classes=len(self.classes_))
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(self.model_.parameters(), lr=self.lr, weight_decay=1e-4)
            loader = DataLoader(
                TensorDataset(torch.tensor(np.asarray(X), dtype=torch.float32),
                              torch.tensor(np.asarray(y), dtype=torch.long)),
                batch_size=self.batch_size, shuffle=True)
            self.model_.train()
            for _ in range(self.epochs):
                for batch_x, batch_y in loader:
                    optimizer.zero_grad()
                    loss = criterion(self.model_(batch_x), batch_y)
                    loss.backward()
                    optimizer.step()
            return self

        def predict_proba(self, X):
            if self.model_ is None:
                raise RuntimeError('Model belum dilatih.')
            self.model_.eval()
            with torch.no_grad():
                logits = self.model_(torch.tensor(np.asarray(X), dtype=torch.float32))
            return torch.softmax(logits, dim=1).cpu().numpy()

        def predict(self, X):
            return np.argmax(self.predict_proba(X), axis=1)


# --- Definisi 6 konfigurasi model ------------------------------------------------
models = {
    'Model A: Baseline MLP':   (MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=200, random_state=42),
                                X_train_sc, X_test_sc),
    'Model B: GA + MLP':       (MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=200, random_state=42),
                                X_train_ga, X_test_ga),
    'Model C: PSO + MLP':      (MLPClassifier(hidden_layer_sizes=(opt_h1, opt_h2),
                                learning_rate_init=opt_lr, max_iter=200, random_state=42),
                                X_train_sc, X_test_sc),
    'Model D: GA + PSO + MLP': (MLPClassifier(hidden_layer_sizes=(opt_h1, opt_h2),
                                learning_rate_init=opt_lr, max_iter=200, random_state=42),
                                X_train_ga, X_test_ga),
}
if TORCH_AVAILABLE:
    models['Model E: 1D-CNN (All Feat)'] = (CNN1DClassifier(epochs=25, batch_size=32, lr=0.003, random_state=42),
                                            X_train_sc, X_test_sc)
    models['Model F: GA + 1D-CNN']       = (CNN1DClassifier(epochs=25, batch_size=32, lr=0.003, random_state=42),
                                            X_train_ga, X_test_ga)
else:
    print('⚠️ PyTorch tidak tersedia – hanya Model A–D yang dilatih.')

results_list   = []
trained_models = {}

for name, (clf, X_tr, X_te) in models.items():
    clf.fit(X_tr, y_train)
    preds = clf.predict(X_te)
    trained_models[name] = (clf, preds, X_te)
    results_list.append({
        'Konfigurasi Model':  name,
        'Accuracy':           round(accuracy_score(y_test, preds), 4),
        'Precision (Macro)':  round(precision_score(y_test, preds, average='macro', zero_division=0), 4),
        'Recall (Macro)':     round(recall_score(y_test,    preds, average='macro', zero_division=0), 4),
        'F1-Score (Macro)':   round(f1_score(y_test,        preds, average='macro', zero_division=0), 4),
        'F1-Score (Weighted)':round(f1_score(y_test,        preds, average='weighted', zero_division=0), 4),
    })

comparison_df = pd.DataFrame(results_list)

# FIX-4: print() agar bisa dijalankan sebagai script biasa, bukan hanya di Jupyter
print('\n=== Tabel Perbandingan Model ===')
print(comparison_df.set_index('Konfigurasi Model').to_string())

# Juga tampilkan sebagai tabel di Jupyter
try:
    from IPython.display import display
    display(comparison_df)
except ImportError:
    pass



# ================== NOTEBOOK CELL 10 ==================

# Cell 10 – Visualisasi: Confusion Matrix & Bar Chart F1-Score
# UPDATE: Confusion matrix untuk Model D (MLP) dan Model F (1D-CNN) bila tersedia

final_clf, final_preds, final_X_te = trained_models['Model D: GA + PSO + MLP']
cm_D = confusion_matrix(y_test, final_preds)
cr_D = classification_report(y_test, final_preds, target_names=le.classes_, zero_division=0)

has_cnn = 'Model F: GA + 1D-CNN' in trained_models
if has_cnn:
    final_clf_cnn, final_preds_cnn, _ = trained_models['Model F: GA + 1D-CNN']
    cm_F = confusion_matrix(y_test, final_preds_cnn)
    cr_F = classification_report(y_test, final_preds_cnn, target_names=le.classes_, zero_division=0)

n_panels = 3 if has_cnn else 2
fig, axes = plt.subplots(1, n_panels, figsize=(7 * n_panels, 6))

# (a) Confusion matrix – Model D
sns.heatmap(cm_D, annot=True, fmt='d', cmap='Blues',
            xticklabels=le.classes_, yticklabels=le.classes_,
            linewidths=0.5, ax=axes[0], cbar_kws={'shrink': 0.8})
axes[0].set_xlabel('Predicted Label', fontsize=11)
axes[0].set_ylabel('True Label', fontsize=11)
axes[0].set_title('Confusion Matrix – Model D (GA + PSO + MLP)', fontweight='bold')
axes[0].tick_params(axis='x', rotation=15)

# (b) Confusion matrix – Model F (1D-CNN)
if has_cnn:
    sns.heatmap(cm_F, annot=True, fmt='d', cmap='Greens',
                xticklabels=le.classes_, yticklabels=le.classes_,
                linewidths=0.5, ax=axes[1], cbar_kws={'shrink': 0.8})
    axes[1].set_xlabel('Predicted Label', fontsize=11)
    axes[1].set_ylabel('True Label', fontsize=11)
    axes[1].set_title('Confusion Matrix – Model F (GA + 1D-CNN)', fontweight='bold')
    axes[1].tick_params(axis='x', rotation=15)

# (c) Bar chart F1-Macro per model
ax_bar = axes[2] if has_cnn else axes[1]
f1_vals    = comparison_df['F1-Score (Macro)'].values
mod_names  = comparison_df['Konfigurasi Model'].str.replace('Model ', 'M').values
palette    = ['#B0C4DE', '#7FB3D3', '#4682B4', '#2C4A6E', '#E67E22', '#27AE60']
bar_colors = [palette[i % len(palette)] for i in range(len(mod_names))]
bars = ax_bar.bar(mod_names, f1_vals, color=bar_colors, edgecolor='white')
for bar, v in zip(bars, f1_vals):
    ax_bar.text(bar.get_x() + bar.get_width()/2, v + 0.005,
                f'{v:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
ax_bar.set_ylim(0, 1.05); ax_bar.set_ylabel('F1-Score (Macro)')
ax_bar.set_title('Perbandingan F1-Macro per Model', fontweight='bold')
ax_bar.grid(axis='y', linestyle='--', alpha=0.5)
ax_bar.set_facecolor('#F8FAFC')
ax_bar.tick_params(axis='x', rotation=10)

plt.tight_layout()
plt.savefig('plot_model_comparison.png', dpi=120, bbox_inches='tight')
plt.show()

# Classification report
print('\n=== Classification Report – Model D (GA + PSO + MLP) ===')
print(cr_D)
if has_cnn:
    print('\n=== Classification Report – Model F (GA + 1D-CNN) ===')
    print(cr_F)



# ================== NOTEBOOK CELL 11 ==================

# Cell 11 – Fuzzy Inference System (Decision Support Layer)
# FIX-2: trapmf/trimf menggunakan max(denominator, eps) tanpa mencampur ke numerator
# FIX-3: X_test_orig digunakan (bukan X_test yang sudah discale)

SEVERITY_MAP = {
    'Stains': 0.35, 'Dirtiness': 0.40, 'Other_Faults': 0.55,
    'Bumps': 0.70,  'Pastry': 0.75,    'Z_Scratch': 0.88, 'K_Scatch': 0.95
}

def trapmf(x, a, b, c, d):
    """FIX-2: Trapezoidal MF – max(denominator, eps) tanpa mempengaruhi numerator."""
    eps = 1e-9
    if x <= a or x >= d: return 0.0
    if b <= x <= c:      return 1.0
    if a < x < b:        return float((x - a) / max(b - a, eps))
    return float((d - x) / max(d - c, eps))

def trimf(x, a, b, c):
    """FIX-2: Triangular MF – max(denominator, eps)."""
    eps = 1e-9
    if x <= a or x >= c: return 0.0
    if x <= b: return float((x - a) / max(b - a, eps))
    return float((c - x) / max(c - b, eps))

def fuzzy_inspection(defect_class, conf, norm_area):
    crit      = SEVERITY_MAP.get(defect_class, 0.55)
    prob_low  = trapmf(conf, 0.0, 0.0, 0.35, 0.55)
    _prob_med = trimf(conf,  0.40, 0.65, 0.85)
    prob_high = trapmf(conf, 0.70, 0.85, 1.0, 1.0)
    area_sm   = trapmf(norm_area, 0.0, 0.0, 0.25, 0.45)
    _area_md  = trimf(norm_area,  0.30, 0.55, 0.75)
    area_lg   = trapmf(norm_area, 0.65, 0.80, 1.0, 1.0)
    r_accept  = min(prob_low,  area_sm) * (1.0 - 0.5 * crit)
    r_reject  = min(prob_high, area_lg) * (0.6 + 0.4 * crit)
    risk      = 0.40 * conf + 0.30 * norm_area + 0.30 * crit
    if r_reject > 0.5:                 risk = max(risk, 0.82)
    elif r_accept > 0.5 and crit < 0.45: risk = min(risk, 0.25)
    if   risk < 0.30: decision = 'Accept'
    elif risk < 0.55: decision = 'Monitor'
    elif risk < 0.78: decision = 'Rework'
    else:             decision = 'Reject'
    return decision, round(float(risk), 4)


probs = final_clf.predict_proba(final_X_te)

# FIX-3: LogOfAreas diambil dari X_test_orig (nilai asli sebelum scaling)
area_min = X_test_orig['LogOfAreas'].min()
area_max = X_test_orig['LogOfAreas'].max()

sim_rows = []
for i in range(min(10, len(final_preds))):
    pred_cls  = le.inverse_transform([final_preds[i]])[0]
    true_cls  = le.inverse_transform([y_test[i]])[0]
    conf      = float(np.max(probs[i]))
    # FIX-3: gunakan X_test_orig (DataFrame asli), bukan X_test_sc (sudah discale)
    raw_area  = float(X_test_orig.iloc[i]['LogOfAreas'])
    norm_area = (raw_area - area_min) / max(area_max - area_min, 1e-9)
    dec, score = fuzzy_inspection(pred_cls, conf, float(norm_area))
    sim_rows.append({
        'Sample_ID':           i + 1,
        'True_Class':          true_cls,
        'Predicted_Defect':    pred_cls,
        'Confidence':          round(conf, 4),
        'LogOfAreas_Norm':     round(float(norm_area), 4),
        'Fuzzy_Risk_Score':    score,
        'Inspection_Priority': dec,
    })

fuzzy_df = pd.DataFrame(sim_rows)
print('=== Hasil Fuzzy Inspection System (10 sampel pertama) ===')
print(fuzzy_df.to_string(index=False))

try:
    from IPython.display import display
    display(fuzzy_df)
except ImportError:
    pass


# ================== NOTEBOOK CELL 12 ==================

# Cell 12 – Visualisasi Fuzzy: Pie Chart Prioritas + Distribusi Risk Score

# Jalankan fuzzy pada seluruh test set untuk visualisasi
all_rows = []
for i in range(len(final_preds)):
    pred_cls  = le.inverse_transform([final_preds[i]])[0]
    conf      = float(np.max(probs[i]))
    raw_area  = float(X_test_orig.iloc[i]['LogOfAreas'])
    norm_area = (raw_area - area_min) / max(area_max - area_min, 1e-9)
    dec, score = fuzzy_inspection(pred_cls, conf, float(norm_area))
    all_rows.append({'Priority': dec, 'Risk_Score': score})
all_fuzzy_df = pd.DataFrame(all_rows)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Pie chart
vc = all_fuzzy_df['Priority'].value_counts()
pie_colors = {'Accept': '#2ECC71', 'Monitor': '#F39C12', 'Rework': '#E67E22', 'Reject': '#E74C3C'}
axes[0].pie(vc.values, labels=vc.index, autopct='%1.1f%%',
            colors=[pie_colors.get(k, '#AAA') for k in vc.index],
            startangle=140, wedgeprops={'edgecolor': 'white', 'linewidth': 2})
axes[0].set_title('Distribusi Inspection Priority (Test Set)', fontweight='bold')

# Histogram risk score
axes[1].hist(all_fuzzy_df['Risk_Score'], bins=30, color='#4682B4', edgecolor='white', alpha=0.85)
axes[1].axvline(0.30, color='#2ECC71', linestyle='--', linewidth=1.8, label='Accept/Monitor (0.30)')
axes[1].axvline(0.55, color='#F39C12', linestyle='--', linewidth=1.8, label='Monitor/Rework (0.55)')
axes[1].axvline(0.78, color='#E74C3C', linestyle='--', linewidth=1.8, label='Rework/Reject (0.78)')
axes[1].set_xlabel('Fuzzy Risk Score (0–1)', fontsize=12)
axes[1].set_ylabel('Frekuensi', fontsize=12)
axes[1].set_title('Distribusi Risk Score – Fuzzy System', fontweight='bold')
axes[1].legend(fontsize=9); axes[1].set_facecolor('#F8FAFC')

plt.tight_layout()
plt.savefig('plot_fuzzy.png', dpi=120, bbox_inches='tight')
plt.show()

print('Distribusi Prioritas Inspeksi:')
print(all_fuzzy_df['Priority'].value_counts().to_string())
print(f'\nRisk Score – Mean: {all_fuzzy_df["Risk_Score"].mean():.4f} '
      f'| Std: {all_fuzzy_df["Risk_Score"].std():.4f}')


# ================== NOTEBOOK CELL 13 ==================

# Cell 13 – Simpan Artefak Pipeline (FIX-7: model save via joblib)
# UPDATE: artefak 1D-CNN (final_model_cnn, confusion_matrix_cnn, classification_report_cnn)
#         dipakai halaman Model Comparison & Prediksi Real-Time di Streamlit dashboard.
#         CNN1DClassifier/CNN1DNet tersimpan sebagai __main__.* – dashboard memetakan
#         ulang via sys.modules['__main__'] (lihat FIX-12 di DOKUMENTASI.md).

artifacts = {
    # Preprocessing
    'scaler':              scaler,
    'le':                  le,
    'all_feature_names':   ALL_FEATURES,
    'class_names':         list(le.classes_),
    # GA
    'ga_chromosome':       best_overall_chrom,
    'ga_selected_features':selected_features,
    'ga_feature_freq':     dict(zip(ALL_FEATURES, freq.tolist())),
    'ga_curve':            best_ga_curve,
    'ga_all_results':      ga_all_data,
    # PSO
    'pso_params':          {'h1': opt_h1, 'h2': opt_h2, 'lr': opt_lr},
    'pso_curve':           pso_curve,
    'pso_best_fitness':    best_pso_fit,
    # Models
    'final_model':         final_clf,
    'all_models':          {name: clf for name, (clf, _, __) in trained_models.items()},
    # Evaluation
    'comparison_df':       comparison_df.set_index('Konfigurasi Model'),
    'confusion_matrix':    cm_D,
    'classification_report': cr_D,
    # Test data
    'X_test_sc':           X_test_sc,
    'X_test_ga':           X_test_ga,
    'X_test_orig':         X_test_orig,   # ← FIX-3
    'y_test':              y_test,
    # Fuzzy results
    'fuzzy_results_df':    all_fuzzy_df,
}

# Artefak 1D-CNN – hanya jika Model F berhasil dilatih (PyTorch tersedia)
if 'Model F: GA + 1D-CNN' in trained_models:
    artifacts['final_model_cnn']           = trained_models['Model F: GA + 1D-CNN'][0]
    artifacts['confusion_matrix_cnn']      = cm_F
    artifacts['classification_report_cnn'] = cr_F

output_path = str(BASE_DIR / 'pipeline_artifacts.pkl')
joblib.dump(artifacts, output_path)
size_kb = os.path.getsize(output_path) / 1024
print(f'✓ Artefak pipeline disimpan → {output_path}  ({size_kb:.1f} KB)')
print('  Jalankan: streamlit run streamlit_dashboard.py')



# Tambahan metadata agar seluruh halaman dashboard dapat membaca hasil revisi.
# Cell 13 notebook asli belum memasukkan beberapa variabel ini ke dictionary artefak.
artifacts.update({
    "selected_features": selected_features,
    "ga_curve": best_ga_curve,
    "ga_all_results": ga_all_data,
    "pso_stats": pso_stats,
    "pso_config": PSO_CONFIG,
    "ga_config": GA_CONFIG,
    "all_feature_names": ALL_FEATURES,
    "class_names": list(le.classes_),
})
joblib.dump(artifacts, output_path)
print("Metadata dashboard ditambahkan ke pipeline_artifacts.pkl")
