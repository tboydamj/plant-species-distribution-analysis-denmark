"""STEP 2: loop over every species. For each one: label cells (present / surveyed-absent), split by spatial
blocks, and score three models on the SAME test blocks over several seeds.

Metrics per model (averaged over the seeds):
  threshold-free : auc (ROC-AUC), pr_auc, lift (pr_auc / base rate)
  at THRESHOLD   : accuracy, balanced_acc, precision, recall, specificity, f1, tss, and tp/fp/fn/tn counts
Only output: results_all_species.csv (saved after every species; re-running resumes where it stopped).
Quick test:  python run_models.py test"""
import sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore', message='.*sklearn.utils.parallel.delayed.*')   # harmless joblib notice
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
from config import (MASTER_FILE, FILTERED_FILE, RESULTS_FILE, FEATURES, MIN_SURVEY, MIN_PRES_CELLS, THRESHOLD)

TEST = len(sys.argv) > 1 and sys.argv[1] == 'test'
N_SEEDS = 3 if TEST else 10
RATIO, N_TREES = 2, 30            # absence ensemble: absences per presence cell, trees averaged
MODELS = ['tree', 'absence_ens', 'forest']
METRICS = ['accuracy', 'balanced_acc', 'precision', 'recall', 'specificity', 'f1', 'tss',
           'auc', 'pr_auc', 'lift', 'tp', 'fp', 'fn', 'tn']

def score(y_true, p, thr=0.5):
    """All metrics for one model on one test set. p = score between 0 and 1 for every test cell."""
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    n = tn + fp + fn + tp
    rec  = tp / (tp + fn) if tp + fn else 0.0            # sensitivity: real presences found
    spec = tn / (tn + fp) if tn + fp else 0.0            # real absences correctly called absent
    prec = tp / (tp + fp) if tp + fp else 0.0            # when it says present, how often right
    f1   = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    ap   = average_precision_score(y_true, p)
    return {'accuracy': (tp + tn) / n, 'balanced_acc': (rec + spec) / 2, 'precision': prec, 'recall': rec,
            'specificity': spec, 'f1': f1, 'tss': rec + spec - 1,
            'auc': roc_auc_score(y_true, p), 'pr_auc': ap, 'lift': ap / y_true.mean(),
            'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn}

cells = pd.read_csv(MASTER_FILE)
X_all = pd.concat([cells[FEATURES], pd.get_dummies(cells[['soil_type', 'land_cover']], dtype=int)], axis=1)
blocks_all = (cells.grid_row // 10).astype(str) + '_' + (cells.grid_col // 10).astype(str)

rec = pd.read_csv(FILTERED_FILE, usecols=['species', 'family', 'grid_id'], low_memory=False)
n_rec = rec.species.value_counts()
family = rec.drop_duplicates('species').set_index('species').family
pres_ids = rec.groupby('species').grid_id.agg(set)
species_list = list(n_rec.index)
if TEST:
    species_list = species_list[:5]

done, rows = set(), []
if RESULTS_FILE.exists() and not TEST:
    old = pd.read_csv(RESULTS_FILE)
    if 'forest_threshold' in old.columns:                       # same format -> resume
        rows, done = old.to_dict('records'), set(old.species)
        print(f'resuming: {len(done)} species already done')
    else:                                                # older file without the new metrics -> keep it, start fresh
        backup = RESULTS_FILE.with_name(RESULTS_FILE.stem + '_old_format.csv')
        RESULTS_FILE.replace(backup)
        print(f'old results file had fewer metrics; moved to {backup.name}, starting fresh')

def absence_ensemble(Xtr, ytr, Xte, seed):
    rng = np.random.default_rng(seed)
    pres, absn = np.where(ytr == 1)[0], np.where(ytr == 0)[0]
    k = min(len(absn), RATIO * len(pres))
    prob, imp = np.zeros(len(Xte)), np.zeros(Xtr.shape[1])
    for i in range(N_TREES):
        keep = np.concatenate([pres, rng.choice(absn, k, replace=False)])
        t = DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, class_weight='balanced',
                                   random_state=i).fit(Xtr[keep], ytr[keep])
        prob += t.predict_proba(Xte)[:, 1] / N_TREES
        imp += t.feature_importances_ / N_TREES
    return prob, imp

def fit_tree(Xa, ya, Xb, seed, fast=False):
    return DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, class_weight='balanced',
                                  random_state=0).fit(Xa, ya).predict_proba(Xb)[:, 1]

def fit_forest(Xa, ya, Xb, seed, fast=False):
    return RandomForestClassifier(n_estimators=100 if fast else 200, min_samples_leaf=5,
                                  class_weight='balanced_subsample', n_jobs=-1,
                                  random_state=0).fit(Xa, ya).predict_proba(Xb)[:, 1]

def fit_ens(Xa, ya, Xb, seed, fast=False):
    return absence_ensemble(Xa, ya, Xb, seed)[0]

FIT = {'tree': fit_tree, 'absence_ens': fit_ens, 'forest': fit_forest}

def best_threshold(fit_fn, Xtr, ytr, gtr, seed):
    """Cutoff that maximises TSS (recall + specificity - 1), found ONLY from the training data:
    3-fold spatial CV inside the training blocks gives out-of-sample scores for every training cell."""
    k = min(3, len(np.unique(gtr)))
    if k < 2:
        return 0.5
    oof = np.full(len(ytr), np.nan)
    for a, b in GroupKFold(k).split(Xtr, ytr, gtr):
        if len(np.unique(ytr[a])) < 2:
            continue
        oof[b] = fit_fn(Xtr[a], ytr[a], Xtr[b], seed, fast=True)
    ok = ~np.isnan(oof)
    if ok.sum() == 0 or len(np.unique(ytr[ok])) < 2:
        return 0.5
    p, t = oof[ok], ytr[ok]
    best, best_t = -2.0, 0.5
    for c in np.unique(np.quantile(p, np.linspace(0.02, 0.98, 49))):
        pred = p >= c
        rec = (pred & (t == 1)).sum() / (t == 1).sum()
        spec = ((~pred) & (t == 0)).sum() / (t == 0).sum()
        if rec + spec - 1 > best:
            best, best_t = rec + spec - 1, float(c)
    return best_t

print(f'{len(species_list)} species to check, {N_SEEDS} seeds each, cutoff rule: {THRESHOLD}')
for sp in species_list:
    if sp in done:
        continue
    y_all = cells.grid_id.isin(pres_ids[sp]).astype(int)
    keep = ((y_all == 1) | (cells.n_records_all_species >= MIN_SURVEY)).values     # presences + surveyed absences
    X, y, blocks = X_all[keep].values, y_all[keep].values, blocks_all[keep].values
    n_pres = int(y.sum())
    base = {'species': sp, 'family': family[sp], 'n_records': int(n_rec[sp]), 'n_presence_cells': n_pres}
    if n_pres < MIN_PRES_CELLS:
        rows.append({**base, 'status': 'too_few_presence_cells'}); continue

    sc = {m: {k: [] for k in METRICS + ['threshold']} for m in MODELS}
    test_prev, imp_sum, used = [], np.zeros(X.shape[1]), 0
    for s in range(N_SEEDS):
        tr, te = next(GroupShuffleSplit(1, test_size=0.25, random_state=s).split(X, y, groups=blocks))
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:      # need both classes in train and test
            continue
        preds = {name: FIT[name](X[tr], y[tr], X[te], s) for name in ['tree', 'forest']}
        preds['absence_ens'], imp = absence_ensemble(X[tr], y[tr], X[te], s)
        imp_sum += imp; used += 1; test_prev.append(y[te].mean())
        for name, p in preds.items():
            thr = best_threshold(FIT[name], X[tr], y[tr], blocks[tr], s) if THRESHOLD == 'auto' else float(THRESHOLD)
            sc[name]['threshold'].append(thr)
            for k, v in score(y[te], p, thr).items():
                sc[name][k].append(v)
    if used == 0:
        rows.append({**base, 'status': 'no_valid_split'}); continue

    row = {**base, 'n_cells_used': len(y), 'prevalence': round(n_pres / len(y), 3),
           'test_prevalence': round(float(np.mean(test_prev)), 3),
           'baseline_accuracy': round(1 - float(np.mean(test_prev)), 3),     # accuracy of "say absent everywhere"
           'n_splits_ok': used, 'top_feature': X_all.columns[(imp_sum / used).argmax()], 'status': 'ok'}
    for m in MODELS:
        for k in METRICS:
            row[f'{m}_{k}'] = np.mean(sc[m][k])
        row[f'{m}_auc_sd'] = np.std(sc[m]['auc'])
        row[f'{m}_threshold'] = np.mean(sc[m]['threshold'])
    rows.append(row)
    print(f"{sp:30s} pres={n_pres:4d} | forest  AUC {row['forest_auc']:.2f}  cut {row['forest_threshold']:.2f}  acc {row['forest_accuracy']:.2f} "
          f"(all-absent {row['baseline_accuracy']:.2f})  prec {row['forest_precision']:.2f}  "
          f"rec {row['forest_recall']:.2f}  F1 {row['forest_f1']:.2f}  TSS {row['forest_tss']:.2f}", flush=True)
    if not TEST:
        pd.DataFrame(rows).to_csv(RESULTS_FILE, index=False)

res = pd.DataFrame(rows)
if not TEST:
    res.to_csv(RESULTS_FILE, index=False)
ok = res[res.status == 'ok'] if 'status' in res else res
print(f'\nfinished: {len(ok)} species modelled, {len(res) - len(ok)} skipped')
if len(ok):
    show = ['accuracy', 'balanced_acc', 'precision', 'recall', 'specificity', 'f1', 'tss', 'auc', 'pr_auc']
    show = show + ['threshold']
    table = pd.DataFrame({m: [ok[f'{m}_{k}'].mean() for k in show] for m in MODELS}, index=show).round(3)
    print(f"\nAverage over all species (cutoff rule: {THRESHOLD}); average all-absent accuracy = {ok.baseline_accuracy.mean():.3f}")
    print(table.to_string())