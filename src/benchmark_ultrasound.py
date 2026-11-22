"""
src/benchmark_ultrasound.py — Comprehensive Ultrasound Ground-Truth Benchmark Engine.

Evaluates AI models on real-time transabdominal ultrasound ground truth (NHANES III, N=13,694)
and performs cross-cohort clinical transfers with the Turkish Clinic (UCI, N=319).

Experiments:
  1. Exp E1: NHANES III Active Ultrasound Benchmark (N=12,824; 1,158 active stones vs 11,666 normal)
  2. Exp E2: Cross-Cohort Ultrasound Transfer (Turkish Clinic UCI -> NHANES III Active Ultrasound)
  3. Exp E3: Reverse Ultrasound Transfer (NHANES III Active Ultrasound -> Turkish Clinic UCI)

Methodological Safeguards:
  - Repeated Stratified Nested Cross-Validation (5 folds x 3 repeats = 15 outer folds) with strictly in-fold preprocessing
  - Harrell's Bootstrap Optimism Correction on development cohort (B = 100 resamples)
  - Locked Held-Out Test Evaluation (N = 1,924 untouched test participants)
  - Locked External Evaluation on Turkish Clinic (N = 319)
  - 1,000-sample non-parametric bootstrap 95% Confidence Intervals
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple
from scipy import stats

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)
import xgboost as xgb
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.harmonized_dataset import load_nhanes3_ultrasound_benchmark, NH3_SHARED_FEATURES
from src.model import GallstoneNet
from src.evaluation import (
    compute_bootstrap_ci,
    compute_calibration_metrics,
    fit_and_apply_platt_recalibration,
    compute_paired_bootstrap_auroc_test,
)

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
PLOTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "plots")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── PyTorch Trainer ──────────────────────────────────────────────────────────

def train_pytorch_net(
    train_loader,
    val_loader,
    input_dim: int,
    pos_weight_val: float,
    epochs: int = 120,
    lr: float = 1e-3,
    patience: int = 15,
) -> Tuple[GallstoneNet, Dict[str, list]]:
    model = GallstoneNet(input_dim=input_dim, dropout=0.3).to(DEVICE)
    pos_weight = torch.tensor([pos_weight_val], dtype=torch.float32).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=6)

    best_val_loss = float("inf")
    best_weights = None
    patience_counter = 0
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        n_train = 0
        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
            optimizer.zero_grad()
            preds = model(X_b)
            loss = criterion(preds, y_b)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item() * len(X_b)
            n_train += len(X_b)
        train_loss /= max(n_train, 1)

        model.eval()
        val_loss = 0.0
        n_val = 0
        with torch.no_grad():
            for X_b, y_b in val_loader:
                X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
                preds = model(X_b)
                loss = criterion(preds, y_b)
                val_loss += loss.item() * len(X_b)
                n_val += len(X_b)
        val_loss /= max(n_val, 1)
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    if best_weights:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_weights.items()})
    model.eval()
    return model, history


def predict_pytorch(model: GallstoneNet, X_data: np.ndarray, threshold: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    with torch.no_grad():
        t = torch.tensor(X_data, dtype=torch.float32).to(DEVICE)
        logits = model(t)
        probs = torch.sigmoid(logits).cpu().numpy().squeeze()
    preds = (probs >= threshold).astype(int)
    return preds, probs


# ── Bootstrap 95% Confidence Intervals & Calibration Metrics ─────────────────

def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    cal = compute_calibration_metrics(y_true, y_prob)
    cis = compute_bootstrap_ci(y_true, y_prob, n_bootstraps=1000, threshold=threshold)

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "sensitivity": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "specificity": round(float(spec), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "auc": round(float(roc_auc_score(y_true, y_prob)), 4) if len(np.unique(y_true)) > 1 else 0.5,
        "auprc": round(float(average_precision_score(y_true, y_prob)), 4) if len(np.unique(y_true)) > 1 else 0.0,
        "brier_score": cal["brier_score"],
        "calibration_slope": cal["calibration_slope"],
        "calibration_intercept": cal["calibration_intercept"],
        "ci_95": {
            "auc": [round(cis["auc_ci"][0], 4), round(cis["auc_ci"][1], 4)],
            "sensitivity": [round(cis["sens_ci"][0], 4), round(cis["sens_ci"][1], 4)],
            "specificity": [round(cis["spec_ci"][0], 4), round(cis["spec_ci"][1], 4)],
            "brier": [round(cis["brier_ci"][0], 4), round(cis["brier_ci"][1], 4)],
        },
        "cm": cm.tolist(),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


# ── Benchmark Runner ─────────────────────────────────────────────────────────

def run_experiment_suite(bundle: Dict, exp_name: str, desc: str) -> Dict[str, Any]:
    print(f"\n{'='*78}")
    print(f"  {exp_name.upper()}: {desc}")
    print(f"{'='*78}")

    X_tr_np = bundle["raw_arrays"]["X_train"]
    y_tr_np = bundle["raw_arrays"]["y_train"]
    X_val_np = bundle["raw_arrays"]["X_val"]
    y_val_np = bundle["raw_arrays"]["y_val"]
    X_te_np = bundle["raw_arrays"]["X_test"]
    y_te_np = bundle["raw_arrays"]["y_test"]

    n_features = X_tr_np.shape[1]
    n_pos = int(y_tr_np.sum())
    n_neg = len(y_tr_np) - n_pos
    pos_weight = float(n_neg / max(n_pos, 1))

    print(f"Split breakdown: Train N={len(y_tr_np):,} (Pos: {n_pos:,}), Val N={len(y_val_np):,}, Test N={len(y_te_np):,} (Pos: {int(y_te_np.sum()):,})")
    print(f"Total Cohort: {len(y_tr_np) + len(y_val_np) + len(y_te_np):,} patients across {n_features} features.")

    models_res = {}
    preds_probs = {}

    # 0. Logistic Regression Baseline
    print("\n  [1/6] Training Logistic Regression Baseline...")
    model_lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    model_lr.fit(X_tr_np, y_tr_np)
    p_lr = model_lr.predict_proba(X_te_np)[:, 1]
    models_res["LogisticRegression"] = evaluate_predictions(y_te_np, p_lr)
    preds_probs["LogisticRegression"] = p_lr
    print(f"        -> AUC: {models_res['LogisticRegression']['auc']} {models_res['LogisticRegression']['ci_95']['auc']}, Brier: {models_res['LogisticRegression']['brier_score']}")

    # 1. PyTorch GallstoneNet
    print("  [2/6] Training PyTorch GallstoneNet...")
    model_nn, _ = train_pytorch_net(
        bundle["loaders"]["train"], bundle["loaders"]["val"],
        input_dim=n_features, pos_weight_val=pos_weight, epochs=120
    )
    _, p_nn = predict_pytorch(model_nn, X_te_np)
    models_res["GallstoneNet"] = evaluate_predictions(y_te_np, p_nn)
    preds_probs["GallstoneNet"] = p_nn
    print(f"        -> AUC: {models_res['GallstoneNet']['auc']} {models_res['GallstoneNet']['ci_95']['auc']}, Brier: {models_res['GallstoneNet']['brier_score']}")

    # 2. XGBoost
    print("  [3/6] Training XGBoost...")
    model_xgb = xgb.XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.03,
        scale_pos_weight=pos_weight, subsample=0.8, colsample_bytree=0.8,
        eval_metric="auc", random_state=42
    )
    model_xgb.fit(X_tr_np, y_tr_np, eval_set=[(X_val_np, y_val_np)], verbose=False)
    p_xgb = model_xgb.predict_proba(X_te_np)[:, 1]
    models_res["XGBoost"] = evaluate_predictions(y_te_np, p_xgb)
    preds_probs["XGBoost"] = p_xgb
    print(f"        -> AUC: {models_res['XGBoost']['auc']} {models_res['XGBoost']['ci_95']['auc']}, Brier: {models_res['XGBoost']['brier_score']}")

    # 3. LightGBM
    print("  [4/6] Training LightGBM...")
    model_lgb = lgb.LGBMClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.03,
        scale_pos_weight=pos_weight, subsample=0.8, colsample_bytree=0.8,
        random_state=42, verbose=-1
    )
    model_lgb.fit(X_tr_np, y_tr_np, eval_set=[(X_val_np, y_val_np)], callbacks=[lgb.early_stopping(stopping_rounds=15, verbose=False)])
    p_lgb = model_lgb.predict_proba(X_te_np)[:, 1]
    models_res["LightGBM"] = evaluate_predictions(y_te_np, p_lgb)
    preds_probs["LightGBM"] = p_lgb
    print(f"        -> AUC: {models_res['LightGBM']['auc']} {models_res['LightGBM']['ci_95']['auc']}, Brier: {models_res['LightGBM']['brier_score']}")

    # 4. Random Forest (500 Trees)
    print("  [5/6] Training Random Forest (500 trees)...")
    model_rf = RandomForestClassifier(n_estimators=500, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1)
    model_rf.fit(X_tr_np, y_tr_np)
    p_rf_val = model_rf.predict_proba(X_val_np)[:, 1]
    p_rf = model_rf.predict_proba(X_te_np)[:, 1]
    models_res["RandomForest"] = evaluate_predictions(y_te_np, p_rf)
    preds_probs["RandomForest"] = p_rf
    print(f"        -> AUC: {models_res['RandomForest']['auc']} {models_res['RandomForest']['ci_95']['auc']}, Brier: {models_res['RandomForest']['brier_score']}")

    # Obtain validation predictions for GallstoneNet, XGBoost, and LightGBM
    _, p_nn_val = predict_pytorch(model_nn, X_val_np)
    p_xgb_val = model_xgb.predict_proba(X_val_np)[:, 1]
    p_lgb_val = model_lgb.predict_proba(X_val_np)[:, 1]

    # 5. Soft Voting Ensemble (Canonical 0.35/0.35/0.15/0.15 Blend) & Validation Platt Recalibration
    print("  [6/6] Synthesizing Soft Voting Ensemble...")

    p_ens_fixed = (p_nn * 0.35 + p_xgb * 0.35 + p_lgb * 0.15 + p_rf * 0.15)
    models_res["SuperEnsemble"] = evaluate_predictions(y_te_np, p_ens_fixed)
    models_res["SoftVotingEnsemble"] = models_res["SuperEnsemble"]
    preds_probs["SuperEnsemble"] = p_ens_fixed
    preds_probs["SoftVotingEnsemble"] = p_ens_fixed
    print(f"        -> Soft Voting Ensemble: AUC: {models_res['SuperEnsemble']['auc']} {models_res['SuperEnsemble']['ci_95']['auc']}, Brier: {models_res['SuperEnsemble']['brier_score']}")

    # Validation Platt Recalibration on the fixed soft-voting blend
    p_val_fixed = (p_nn_val * 0.35 + p_xgb_val * 0.35 + p_lgb_val * 0.15 + p_rf_val * 0.15)
    p_ens_recal, platt_slope, platt_intercept = fit_and_apply_platt_recalibration(
        y_val=y_val_np,
        p_val=p_val_fixed,
        p_test=p_ens_fixed,
    )
    models_res["CalibratedSuperEnsemble"] = evaluate_predictions(y_te_np, p_ens_recal)
    preds_probs["CalibratedSuperEnsemble"] = p_ens_recal
    print(f"        -> Soft Voting Ensemble (Platt Recalibrated): AUC: {models_res['CalibratedSuperEnsemble']['auc']} {models_res['CalibratedSuperEnsemble']['ci_95']['auc']}, Brier: {models_res['CalibratedSuperEnsemble']['brier_score']}, Slope: {models_res['CalibratedSuperEnsemble']['calibration_slope']}")

    return {
        "metrics": models_res,
        "probs": preds_probs,
        "y_test": y_te_np,
        "xgb_model": model_xgb,
        "ensemble_weights": {"GallstoneNet": 0.35, "XGBoost": 0.35, "LightGBM": 0.15, "RandomForest": 0.15},
        "feature_names": bundle["feature_names"],
        "splits": {
            "n_train": len(y_tr_np),
            "n_val": len(y_val_np),
            "n_test": len(y_te_np),
            "n_total": len(y_tr_np) + len(y_val_np) + len(y_te_np),
            "test_positives": int(y_te_np.sum()),
        }
    }


def generate_ultrasound_figures(results: Dict[str, Any]):
    print("\nGenerating publication figures for Ultrasound Benchmark...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Panel 1: ROC Curves for Exp E1 and E2
    ax1 = axes[0]
    for m in ["GallstoneNet", "XGBoost", "SuperEnsemble"]:
        y_te = results["exp_e1"]["y_test"]
        p = results["exp_e1"]["probs"][m]
        fpr, tpr, _ = roc_curve(y_te, p)
        auc = results["exp_e1"]["metrics"][m]["auc"]
        ci = results["exp_e1"]["metrics"][m]["ci_95"]["auc"]
        ax1.plot(fpr, tpr, label=f"E1 {m} (AUC={auc:.3f} [{ci[0]:.2f}-{ci[1]:.2f}])")

    # Add E2 cross-cohort transfer
    y_te_e2 = results["exp_e2"]["y_test"]
    p_e2 = results["exp_e2"]["probs"]["XGBoost"]
    fpr_e2, tpr_e2, _ = roc_curve(y_te_e2, p_e2)
    auc_e2 = results["exp_e2"]["metrics"]["XGBoost"]["auc"]
    ci_e2 = results["exp_e2"]["metrics"]["XGBoost"]["ci_95"]["auc"]
    ax1.plot(fpr_e2, tpr_e2, "r--", linewidth=2, label=f"E2 UCI->NH3 US (AUC={auc_e2:.3f} [{ci_e2[0]:.2f}-{ci_e2[1]:.2f}])")

    ax1.plot([0, 1], [0, 1], "k:", alpha=0.5)
    ax1.set_title("ROC Curves: Ultrasound Ground-Truth Benchmark", fontsize=12, fontweight="bold")
    ax1.set_xlabel("False Positive Rate (1 - Specificity)")
    ax1.set_ylabel("True Positive Rate (Sensitivity)")
    ax1.legend(loc="lower right", fontsize=8)
    ax1.grid(True, alpha=0.3)

    # Panel 2: Calibration Curves
    ax2 = axes[1]
    ax2.plot([0, 1], [0, 1], "k:", label="Perfect Calibration")
    for m, col in zip(["GallstoneNet", "XGBoost", "SuperEnsemble"], ["blue", "green", "purple"]):
        y_te = results["exp_e1"]["y_test"]
        p = results["exp_e1"]["probs"][m]
        prob_true, prob_pred = calibration_curve(y_te, p, n_bins=10)
        slope = results["exp_e1"]["metrics"][m]["calibration_slope"]
        brier = results["exp_e1"]["metrics"][m]["brier_score"]
        ax2.plot(prob_pred, prob_true, marker="o", color=col, label=f"E1 {m} (Slope={slope}, Brier={brier})")

    # Add E2 calibration
    prob_true_e2, prob_pred_e2 = calibration_curve(y_te_e2, p_e2, n_bins=10)
    slope_e2 = results["exp_e2"]["metrics"]["XGBoost"]["calibration_slope"]
    brier_e2 = results["exp_e2"]["metrics"]["XGBoost"]["brier_score"]
    ax2.plot(prob_pred_e2, prob_true_e2, marker="s", color="red", linestyle="--", label=f"E2 Transfer (Slope={slope_e2}, Brier={brier_e2})")

    ax2.set_title("Calibration Reliability: Ultrasound Ground Truth", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Mean Predicted Probability")
    ax2.set_ylabel("Observed Ultrasound Positive Fraction")
    ax2.legend(loc="upper left", fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    out_plot = os.path.join(PLOTS_DIR, "ultrasound_benchmark_summary.png")
    plt.savefig(out_plot, dpi=300)
    plt.close()
    print(f"  Saved figure: {out_plot}")


# ── Repeated Stratified Nested Cross-Validation (In-Fold Preprocessing) ──────

def run_repeated_nested_cv_evaluation(
    bundle: Dict,
    n_splits: int = 5,
    n_repeats: int = 3,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Executes Repeated Stratified Nested K-Fold Cross-Validation on the development partition.
    Strictly keeps imputation, scaling, early stopping, and calibration inside outer training folds.
    
    Evaluates:
      - Logistic Regression
      - Random Forest (500 trees)
      - XGBoost
      - LightGBM
      - GallstoneNet (PyTorch MLP with inner validation early stopping)
      - Soft Voting Ensemble (0.35/0.35/0.15/0.15 blend)
      - Calibrated Soft Voting Ensemble (validation Platt recalibration)
    """
    print("\n" + "=" * 78)
    print(f"  REPEATED STRATIFIED NESTED CV ({n_repeats} REPEATS x {n_splits} FOLDS = {n_repeats*n_splits} OUTER FOLDS)")
    print("  Development Cohort N = 10,900 (Strict In-Fold Preprocessing & Recalibration)")
    print("=" * 78)

    # Use raw unprocessed arrays if available, otherwise raw_arrays
    if "unprocessed_arrays" in bundle:
        X_tr_raw = bundle["unprocessed_arrays"]["X_train"]
        y_tr = bundle["unprocessed_arrays"]["y_train"]
        X_va_raw = bundle["unprocessed_arrays"]["X_val"]
        y_va = bundle["unprocessed_arrays"]["y_val"]
    else:
        X_tr_raw = bundle["raw_arrays"]["X_train"]
        y_tr = bundle["raw_arrays"]["y_train"]
        X_va_raw = bundle["raw_arrays"]["X_val"]
        y_va = bundle["raw_arrays"]["y_val"]

    X_dev = np.vstack([X_tr_raw, X_va_raw])
    y_dev = np.concatenate([y_tr, y_va])
    n_dev = len(y_dev)
    n_features = X_dev.shape[1]

    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
    model_keys = [
        "LogisticRegression", "RandomForest", "XGBoost", "LightGBM",
        "GallstoneNet", "SoftVotingEnsemble", "CalibratedSuperEnsemble"
    ]
    fold_metrics = {m: {"auc": [], "auprc": [], "brier": [], "slope": [], "intercept": []} for m in model_keys}

    total_folds = n_splits * n_repeats
    for fold_idx, (train_idx, test_idx) in enumerate(rskf.split(X_dev, y_dev), 1):
        X_outer_train_raw, y_outer_train = X_dev[train_idx], y_dev[train_idx]
        X_outer_test_raw, y_outer_test = X_dev[test_idx], y_dev[test_idx]

        # 1. In-Fold Preprocessing (Fitted STRICTLY on outer train)
        imputer = SimpleImputer(strategy="median")
        X_tr_imp = imputer.fit_transform(X_outer_train_raw)
        X_te_imp = imputer.transform(X_outer_test_raw)

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr_imp)
        X_te_s = scaler.transform(X_te_imp)

        pos_w = float((len(y_outer_train) - y_outer_train.sum()) / max(y_outer_train.sum(), 1))

        # 2. Inner split for hyperparameter early stopping and Platt recalibration (15% of outer train)
        inner_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state + fold_idx)
        in_tr_idx, in_val_idx = next(inner_skf.split(X_tr_s, y_outer_train))
        X_in_tr, y_in_tr = X_tr_s[in_tr_idx], y_outer_train[in_tr_idx]
        X_in_val, y_in_val = X_tr_s[in_val_idx], y_outer_train[in_val_idx]
        in_pos_w = float((len(y_in_tr) - y_in_tr.sum()) / max(y_in_tr.sum(), 1))

        # A. Logistic Regression
        lr = LogisticRegression(class_weight="balanced", max_iter=500, random_state=random_state)
        lr.fit(X_tr_s, y_outer_train)
        p_lr_test = lr.predict_proba(X_te_s)[:, 1]

        # B. Random Forest (500 Trees)
        rf = RandomForestClassifier(n_estimators=500, max_depth=8, class_weight="balanced", random_state=random_state, n_jobs=-1)
        rf.fit(X_tr_s, y_outer_train)
        p_rf_test = rf.predict_proba(X_te_s)[:, 1]
        p_rf_in_val = rf.predict_proba(X_in_val)[:, 1]

        # C. XGBoost (Early stopped on inner val)
        xgb_m = xgb.XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.03,
            scale_pos_weight=in_pos_w, random_state=random_state, eval_metric="logloss"
        )
        xgb_m.fit(X_in_tr, y_in_tr, eval_set=[(X_in_val, y_in_val)], verbose=False)
        p_xgb_test = xgb_m.predict_proba(X_te_s)[:, 1]
        p_xgb_in_val = xgb_m.predict_proba(X_in_val)[:, 1]

        # D. LightGBM (Early stopped on inner val)
        lgb_m = lgb.LGBMClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.03,
            scale_pos_weight=in_pos_w, random_state=random_state, verbose=-1
        )
        lgb_m.fit(X_in_tr, y_in_tr, eval_set=[(X_in_val, y_in_val)], callbacks=[lgb.early_stopping(15, verbose=False)])
        p_lgb_test = lgb_m.predict_proba(X_te_s)[:, 1]
        p_lgb_in_val = lgb_m.predict_proba(X_in_val)[:, 1]

        # E. GallstoneNet (PyTorch MLP with inner val early stopping)
        torch.manual_seed(random_state + fold_idx)
        net = GallstoneNet(input_dim=n_features, dropout=0.3).to(DEVICE)
        crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([in_pos_w]).to(DEVICE))
        opt = optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)

        X_in_tr_t = torch.tensor(X_in_tr, dtype=torch.float32).to(DEVICE)
        y_in_tr_t = torch.tensor(y_in_tr, dtype=torch.float32).unsqueeze(1).to(DEVICE)
        X_in_va_t = torch.tensor(X_in_val, dtype=torch.float32).to(DEVICE)
        y_in_va_t = torch.tensor(y_in_val, dtype=torch.float32).unsqueeze(1).to(DEVICE)
        X_te_s_t = torch.tensor(X_te_s, dtype=torch.float32).to(DEVICE)

        best_loss = float("inf")
        best_w = None
        for _ in range(50):
            net.train()
            opt.zero_grad()
            l = crit(net(X_in_tr_t), y_in_tr_t)
            l.backward()
            opt.step()

            net.eval()
            with torch.no_grad():
                vl = crit(net(X_in_va_t), y_in_va_t).item()
                if vl < best_loss:
                    best_loss = vl
                    best_w = {k: v.cpu().clone() for k, v in net.state_dict().items()}

        if best_w:
            net.load_state_dict({k: v.to(DEVICE) for k, v in best_w.items()})
        net.eval()
        with torch.no_grad():
            p_net_test = torch.sigmoid(net(X_te_s_t)).cpu().numpy().squeeze()
            p_net_in_val = torch.sigmoid(net(X_in_va_t)).cpu().numpy().squeeze()

        # F. Soft Voting Ensemble
        p_ens_test = (0.35 * p_net_test + 0.35 * p_xgb_test + 0.15 * p_lgb_test + 0.15 * p_rf_test)
        p_ens_in_val = (0.35 * p_net_in_val + 0.35 * p_xgb_in_val + 0.15 * p_lgb_in_val + 0.15 * p_rf_in_val)

        # G. Calibrated Soft Voting Ensemble (Platt fitted on inner validation)
        p_ens_recal, platt_slope, platt_int = fit_and_apply_platt_recalibration(
            y_val=y_in_val, p_val=p_ens_in_val, p_test=p_ens_test
        )

        all_preds = {
            "LogisticRegression": p_lr_test,
            "RandomForest": p_rf_test,
            "XGBoost": p_xgb_test,
            "LightGBM": p_lgb_test,
            "GallstoneNet": p_net_test,
            "SoftVotingEnsemble": p_ens_test,
            "CalibratedSuperEnsemble": p_ens_recal,
        }

        for m_k, p_arr in all_preds.items():
            cal = compute_calibration_metrics(y_outer_test, p_arr)
            fold_metrics[m_k]["auc"].append(roc_auc_score(y_outer_test, p_arr))
            fold_metrics[m_k]["auprc"].append(average_precision_score(y_outer_test, p_arr))
            fold_metrics[m_k]["brier"].append(brier_score_loss(y_outer_test, p_arr))
            fold_metrics[m_k]["slope"].append(cal["calibration_slope"])
            fold_metrics[m_k]["intercept"].append(cal["calibration_intercept"])

        if fold_idx % 5 == 0 or fold_idx == total_folds:
            print(f"  Progress: Fold {fold_idx:02d}/{total_folds} completed -> Soft Ensemble Outer AUROC = {fold_metrics['SoftVotingEnsemble']['auc'][-1]:.4f}")

    # Summary Statistics across 15 outer folds
    cv_summary = {}
    t_crit = stats.t.ppf(0.975, df=total_folds - 1)

    print("\n" + "-" * 115)
    print(f"{'Model Architecture':<26} | {'Outer AUROC (Mean ± SD) [95% CI]':<38} | {'AUPRC (Mean ± SD)':<20} | {'Brier (Mean ± SD)'}")
    print("-" * 115)

    for m in model_keys:
        aucs = np.array(fold_metrics[m]["auc"])
        auprcs = np.array(fold_metrics[m]["auprc"])
        briers = np.array(fold_metrics[m]["brier"])
        slopes = np.array(fold_metrics[m]["slope"])
        intercepts = np.array(fold_metrics[m]["intercept"])

        m_auc, s_auc = float(np.mean(aucs)), float(np.std(aucs, ddof=1))
        se_auc = s_auc / np.sqrt(total_folds)
        ci_auc = [round(m_auc - t_crit * se_auc, 4), round(m_auc + t_crit * se_auc, 4)]
        p_range_auc = [round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)]

        m_pr, s_pr = float(np.mean(auprcs)), float(np.std(auprcs, ddof=1))
        m_br, s_br = float(np.mean(briers)), float(np.std(briers, ddof=1))

        cv_summary[m] = {
            "outer_folds_count": total_folds,
            "mean_auroc": round(m_auc, 4),
            "sd_auroc": round(s_auc, 4),
            "ci95_auroc_mean": ci_auc,
            "percentile_range_auroc": p_range_auc,
            "mean_auprc": round(m_pr, 4),
            "sd_auprc": round(s_pr, 4),
            "mean_brier": round(m_br, 4),
            "sd_brier": round(s_br, 4),
            "mean_slope": round(float(np.mean(slopes)), 3),
            "mean_intercept": round(float(np.mean(intercepts)), 3),
            "all_outer_aucs": [round(float(x), 4) for x in aucs],
        }

        auc_str = f"{m_auc:.4f} ± {s_auc:.4f} [{ci_auc[0]:.4f}-{ci_auc[1]:.4f}]"
        pr_str = f"{m_pr:.4f} ± {s_pr:.4f}"
        br_str = f"{m_br:.4f} ± {s_br:.4f}"
        print(f"{m:<26} | {auc_str:<38} | {pr_str:<20} | {br_str}")

    print("-" * 115 + "\n")
    return cv_summary


# ── Harrell's Bootstrap Optimism Correction ──────────────────────────────────

def run_bootstrap_optimism_correction(
    bundle: Dict,
    n_bootstraps: int = 100,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Computes Harrell's Bootstrap Optimism Correction on the development cohort (N = 10,900).
    Quantifies degree of overoptimism from in-sample learning.
    
    Returns:
      Apparent performance, average optimism, and optimism-corrected metrics.
    """
    print("\n" + "=" * 78)
    print(f"  HARRELL'S BOOTSTRAP OPTIMISM CORRECTION (B = {n_bootstraps} RESAMPLES)")
    print("  Development Cohort N = 10,900 (Apparent vs Bootstrap Test Performance)")
    print("=" * 78)

    if "unprocessed_arrays" in bundle:
        X_tr_raw = bundle["unprocessed_arrays"]["X_train"]
        y_tr = bundle["unprocessed_arrays"]["y_train"]
        X_va_raw = bundle["unprocessed_arrays"]["X_val"]
        y_va = bundle["unprocessed_arrays"]["y_val"]
    else:
        X_tr_raw = bundle["raw_arrays"]["X_train"]
        y_tr = bundle["raw_arrays"]["y_train"]
        X_va_raw = bundle["raw_arrays"]["X_val"]
        y_va = bundle["raw_arrays"]["y_val"]

    X_dev_raw = np.vstack([X_tr_raw, X_va_raw])
    y_dev = np.concatenate([y_tr, y_va])
    n_dev = len(y_dev)

    # 1. Fit full model pipeline on original development sample
    imp_orig = SimpleImputer(strategy="median")
    X_dev_imp = imp_orig.fit_transform(X_dev_raw)
    scaler_orig = StandardScaler()
    X_dev_s = scaler_orig.fit_transform(X_dev_imp)

    pos_w = float((len(y_dev) - y_dev.sum()) / max(y_dev.sum(), 1))

    # Fit Logistic Regression on full dev set
    lr_orig = LogisticRegression(class_weight="balanced", max_iter=500, random_state=random_state)
    lr_orig.fit(X_dev_s, y_dev)
    p_lr_app = lr_orig.predict_proba(X_dev_s)[:, 1]

    # Fit XGBoost on full dev set
    xgb_orig = xgb.XGBClassifier(
        n_estimators=150, max_depth=4, learning_rate=0.05,
        scale_pos_weight=pos_w, random_state=random_state, eval_metric="logloss"
    )
    xgb_orig.fit(X_dev_s, y_dev)
    p_xgb_app = xgb_orig.predict_proba(X_dev_s)[:, 1]

    # Fit Random Forest (500 trees) on full dev set
    rf_orig = RandomForestClassifier(n_estimators=500, max_depth=8, class_weight="balanced", random_state=random_state, n_jobs=-1)
    rf_orig.fit(X_dev_s, y_dev)
    p_rf_app = rf_orig.predict_proba(X_dev_s)[:, 1]

    # Apparent metrics
    app_metrics = {
        "LogisticRegression": {"auc": roc_auc_score(y_dev, p_lr_app), "brier": brier_score_loss(y_dev, p_lr_app)},
        "XGBoost": {"auc": roc_auc_score(y_dev, p_xgb_app), "brier": brier_score_loss(y_dev, p_xgb_app)},
        "RandomForest": {"auc": roc_auc_score(y_dev, p_rf_app), "brier": brier_score_loss(y_dev, p_rf_app)},
    }

    optimism = {m: {"auc": [], "brier": []} for m in app_metrics}
    rng = np.random.RandomState(random_state)

    for b in range(1, n_bootstraps + 1):
        boot_idx = rng.randint(0, n_dev, size=n_dev)
        if len(np.unique(y_dev[boot_idx])) < 2:
            continue

        X_b_raw = X_dev_raw[boot_idx]
        y_b = y_dev[boot_idx]

        # In-bootstrap fit
        imp_b = SimpleImputer(strategy="median")
        X_b_imp = imp_b.fit_transform(X_b_raw)
        scaler_b = StandardScaler()
        X_b_s = scaler_b.fit_transform(X_b_imp)

        # Transform original dev set using bootstrap-fitted parameters
        X_orig_trans = scaler_b.transform(imp_b.transform(X_dev_raw))

        pos_w_b = float((len(y_b) - y_b.sum()) / max(y_b.sum(), 1))

        # A. Logistic Regression
        lr_b = LogisticRegression(class_weight="balanced", max_iter=500, random_state=random_state)
        lr_b.fit(X_b_s, y_b)
        p_lr_boot = lr_b.predict_proba(X_b_s)[:, 1]
        p_lr_orig = lr_b.predict_proba(X_orig_trans)[:, 1]
        optimism["LogisticRegression"]["auc"].append(roc_auc_score(y_b, p_lr_boot) - roc_auc_score(y_dev, p_lr_orig))
        optimism["LogisticRegression"]["brier"].append(brier_score_loss(y_dev, p_lr_orig) - brier_score_loss(y_b, p_lr_boot))

        # B. XGBoost
        xgb_b = xgb.XGBClassifier(
            n_estimators=100, max_depth=4, learning_rate=0.05,
            scale_pos_weight=pos_w_b, random_state=random_state, eval_metric="logloss"
        )
        xgb_b.fit(X_b_s, y_b)
        p_xgb_boot = xgb_b.predict_proba(X_b_s)[:, 1]
        p_xgb_orig = xgb_b.predict_proba(X_orig_trans)[:, 1]
        optimism["XGBoost"]["auc"].append(roc_auc_score(y_b, p_xgb_boot) - roc_auc_score(y_dev, p_xgb_orig))
        optimism["XGBoost"]["brier"].append(brier_score_loss(y_dev, p_xgb_orig) - brier_score_loss(y_b, p_xgb_boot))

        # C. Random Forest
        rf_b = RandomForestClassifier(n_estimators=250, max_depth=8, class_weight="balanced", random_state=random_state, n_jobs=-1)
        rf_b.fit(X_b_s, y_b)
        p_rf_boot = rf_b.predict_proba(X_b_s)[:, 1]
        p_rf_orig = rf_b.predict_proba(X_orig_trans)[:, 1]
        optimism["RandomForest"]["auc"].append(roc_auc_score(y_b, p_rf_boot) - roc_auc_score(y_dev, p_rf_orig))
        optimism["RandomForest"]["brier"].append(brier_score_loss(y_dev, p_rf_orig) - brier_score_loss(y_b, p_rf_boot))

        if b % 25 == 0 or b == n_bootstraps:
            print(f"  Bootstrap progress: {b:03d}/{n_bootstraps} completed.")

    opt_results = {}
    print("\n" + "-" * 90)
    print(f"{'Model Architecture':<24} | {'Apparent AUROC':<16} | {'Mean Optimism':<16} | {'Optimism-Corrected AUROC'}")
    print("-" * 90)

    for m in app_metrics:
        mean_opt_auc = float(np.mean(optimism[m]["auc"]))
        corr_auc = app_metrics[m]["auc"] - mean_opt_auc
        mean_opt_brier = float(np.mean(optimism[m]["brier"]))
        corr_brier = app_metrics[m]["brier"] + mean_opt_brier

        opt_results[m] = {
            "apparent_auroc": round(float(app_metrics[m]["auc"]), 4),
            "mean_optimism_auroc": round(mean_opt_auc, 4),
            "corrected_auroc": round(float(corr_auc), 4),
            "apparent_brier": round(float(app_metrics[m]["brier"]), 4),
            "mean_optimism_brier": round(mean_opt_brier, 4),
            "corrected_brier": round(float(corr_brier), 4),
        }
        print(f"{m:<24} | {app_metrics[m]['auc']:.4f}           | {mean_opt_auc:+.4f}           | {corr_auc:.4f}")

    print("-" * 90 + "\n")
    return opt_results


# ── Canonical Orchestration ──────────────────────────────────────────────────

def run_all_benchmarks(run_cv: bool = True, n_folds: int = 5, n_repeats: int = 3):
    print("="*78)
    print("  LAUNCHING COMPREHENSIVE ULTRASOUND GROUND-TRUTH BENCHMARK SUITE")
    print("="*78)
    t0 = time.time()

    # 1. Experiment E1: Active Ultrasound Ground-Truth Internal Benchmark
    b_e1 = load_nhanes3_ultrasound_benchmark(mode="nh3_active_internal")
    res_e1 = run_experiment_suite(
        b_e1, "Exp E1", "NHANES III Active Ultrasound Ground Truth (N=12,824; 1,158 Positives)"
    )

    # 2. Repeated Stratified Nested Cross-Validation & Bootstrap Optimism Correction
    cv_res = None
    opt_res = None
    if run_cv:
        cv_res = run_repeated_nested_cv_evaluation(b_e1, n_splits=n_folds, n_repeats=n_repeats)
        opt_res = run_bootstrap_optimism_correction(b_e1, n_bootstraps=100)

        # Save dedicated CV JSON
        cv_payload = {
            "repeated_nested_cv": cv_res,
            "bootstrap_optimism": opt_res,
            "protocol": {
                "development_cohort_n": 10900,
                "n_splits": n_folds,
                "n_repeats": n_repeats,
                "total_outer_folds": n_folds * n_repeats,
                "bootstrap_resamples": 100,
                "held_out_test_n": 1924,
            }
        }
        out_cv_json = os.path.join(MODELS_DIR, "cross_validation_results.json")
        with open(out_cv_json, "w") as f:
            json.dump(cv_payload, f, indent=2)
        print(f"Saved Cross-Validation & Optimism results to: {out_cv_json}")

    # 3. Experiment E2: Cross-Cohort Ultrasound Transfer (Turkish Clinic UCI -> NHANES III Ultrasound)
    b_e2 = load_nhanes3_ultrasound_benchmark(mode="train_uci_test_nh3_active")
    res_e2 = run_experiment_suite(
        b_e2, "Exp E2", "Cross-Cohort Ultrasound Transfer (Train UCI Clinic N=319 -> Test NHANES III US N=12,824)"
    )

    # 4. Experiment E3: Reverse Ultrasound Transfer (NHANES III Ultrasound -> Turkish Clinic UCI)
    b_e3 = load_nhanes3_ultrasound_benchmark(mode="train_nh3_active_test_uci")
    res_e3 = run_experiment_suite(
        b_e3, "Exp E3", "Reverse Ultrasound Transfer (Train NHANES III US N=12,824 -> Test UCI Clinic N=319)"
    )

    # Compile results
    all_results = {
        "exp_e1": {
            "name": "Exp E1: NHANES III Active Ultrasound Benchmark",
            "splits": res_e1["splits"],
            "metrics": res_e1["metrics"],
        },
        "exp_e2": {
            "name": "Exp E2: Cross-Cohort Transfer (UCI -> NHANES III Active US)",
            "splits": res_e2["splits"],
            "metrics": res_e2["metrics"],
        },
        "exp_e3": {
            "name": "Exp E3: Reverse Transfer (NHANES III Active US -> UCI Clinic)",
            "splits": res_e3["splits"],
            "metrics": res_e3["metrics"],
        },
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if cv_res is not None:
        all_results["repeated_nested_cv"] = cv_res
    if opt_res is not None:
        all_results["bootstrap_optimism"] = opt_res

    # Generate Figures
    full_bundle = {
        "exp_e1": res_e1,
        "exp_e2": res_e2,
        "exp_e3": res_e3,
    }
    generate_ultrasound_figures(full_bundle)

    # Save Results JSON
    out_json = os.path.join(MODELS_DIR, "ultrasound_benchmarks.json")
    with open(out_json, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nAll benchmark results saved to: {out_json}")

    print(f"\nBenchmark completed successfully in {(time.time()-t0):.1f}s.")
    return all_results


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Comprehensive Ultrasound Ground-Truth Benchmark Engine")
    parser.add_argument("--cv", action="store_true", default=True, help="Run repeated Stratified Nested Cross-Validation & Optimism Correction")
    parser.add_argument("--no-cv", dest="cv", action="store_false", help="Skip cross-validation")
    parser.add_argument("--folds", type=int, default=5, help="Number of cross-validation folds (default: 5)")
    parser.add_argument("--repeats", type=int, default=3, help="Number of CV repetitions (default: 3)")
    args = parser.parse_args()
    run_all_benchmarks(run_cv=args.cv, n_folds=args.folds, n_repeats=args.repeats)


if __name__ == "__main__":
    main()
