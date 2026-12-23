import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import optimize, special, stats
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="Spillway Erosion Classifier",
    layout="wide",
)

st.title("Spillway Erosion Classifier")
st.write(
    "Switch between **Algorithm 1 (Shifted Edoa + Geometric Midpoint, 2 decimals)**, "
    "**Algorithm 2 (2nd Code Best Model: `10^(Edoa/10)` + Conservative Envelope, 3 decimals)**, "
    "and **Algorithm 3 (Proportional-Odds Ordinal Ridge Logistic Regression)**. "
    "Uploading `spillway_V.csv` evaluates all three models on the cleaned dataset, including "
    "10-fold stratified cross-validation, 1,000-resample bootstrap confidence intervals, and "
    "Table 2 coefficient inference (`beta`, SE, 95% CI, Wald `z`, and `p`-value)."
)

CLASSES = ["Minor", "Moderate", "Large"]
CLASS_TO_INT = {"Minor": 0, "Moderate": 1, "Large": 2}
ORDINAL_FEATURES = ["log10(Pa)", "Edoa", "log10(Jo)", "Kb", "Kd"]

ALGO_1 = "Algorithm 1: Shifted Edoa + Geometric Midpoint"
ALGO_2 = "Algorithm 2: 10^(Edoa/10) + Conservative Envelope (Best)"
ALGO_3 = "Algorithm 3: Proportional-Odds Ordinal Ridge Regression"

DEFAULT_PROFILES = {
    ALGO_1: {
        "a1": 0.21,
        "a2": 1.42,
        "b": 0.75,
        "decimals": 2,
        "shift_const": 30.0,
        "formula_label": "G_R = (Kb * Kd * (Edoa + shift)) / Jo_safe",
    },
    ALGO_2: {
        "a1": 14.041,
        "a2": 121.366,
        "b": 0.75,
        "decimals": 3,
        "shift_const": None,
        "formula_label": "G_R = (Kb * Kd * 10^(Edoa / 10)) / Jo_safe",
    },
    ALGO_3: {
        "a1": None,
        "a2": None,
        "b": None,
        "decimals": 4,
        "shift_const": None,
        "formula_label": "P(Y <= k) = sigmoid(theta_k - X @ beta), X = [log10(Pa), Edoa, log10(Jo), Kb, Kd]",
    },
}


def parse_jo(val) -> float:
    text = str(val).strip()
    if text.startswith("<"):
        try:
            return float(text[1:]) / 2.0
        except ValueError:
            return np.nan
    if text.startswith(">"):
        try:
            return float(text[1:])
        except ValueError:
            return np.nan
    if "-" in text:
        parts = text.split("-")
        if len(parts) == 2:
            try:
                return (float(parts[0]) + float(parts[1])) / 2.0
            except ValueError:
                return np.nan
    try:
        return float(text)
    except ValueError:
        return np.nan


def compute_shift_const(min_edoa: float) -> float:
    if min_edoa > -25.0:
        return 25.0
    return float(np.ceil(abs(min_edoa) / 5.0) * 5.0 + 5.0)


def compute_gr(
    kb: float,
    kd: float,
    edoa: float,
    jo_mm: float,
    algo_name: str,
    shift_const: float = 30.0,
) -> float:
    jo_safe = 0.05 if jo_mm == 0 else jo_mm
    if jo_safe <= 0:
        return np.nan
    if algo_name == ALGO_1:
        f_doa = edoa + shift_const
    else:
        exponent_arg = float(np.clip(edoa / 10.0, -50.0, 50.0))
        f_doa = 10.0 ** exponent_arg
    return float((kb * kd * f_doa) / jo_safe)


def classify_pa(pa: float, gr: float, a1: float, a2: float, b: float):
    if not np.isfinite(gr) or gr <= 0:
        return None, None, None
    scale = gr ** b
    b1 = a1 * scale
    b2 = a2 * scale
    if pa < b1:
        label = "Minor"
    elif pa < b2:
        label = "Moderate"
    else:
        label = "Large"
    return label, b1, b2


def fit_algo_1_from_df(
    df_clean: pd.DataFrame,
    pa_col: str,
    b: float = 0.75,
    fixed_shift: float | None = None,
):
    min_edoa = float(df_clean["Edoa"].min())
    shift_const = compute_shift_const(min_edoa) if fixed_shift is None else float(fixed_shift)
    gr = (df_clean["Kb"] * df_clean["Kd"] * (df_clean["Edoa"] + shift_const)) / df_clean["Jo_safe"]

    medians = {}
    for c in CLASSES:
        sub_mask = df_clean["_target"] == c
        med_gr = float(gr[sub_mask].median())
        med_pa = float(df_clean.loc[sub_mask, pa_col].median())
        medians[c] = med_pa / (med_gr ** b)

    a1 = round(float(np.sqrt(medians["Minor"] * medians["Moderate"])), 2)
    a2 = round(float(np.sqrt(medians["Moderate"] * medians["Large"])), 2)
    return gr, a1, a2, shift_const


def fit_algo_2_from_df(df_clean: pd.DataFrame, pa_col: str, b: float = 0.75):
    f_doa = 10.0 ** (df_clean["Edoa"] / 10.0)
    gr = (df_clean["Kb"] * df_clean["Kd"] * f_doa) / df_clean["Jo_safe"]
    a_vals = df_clean[pa_col] / (gr ** b)

    a_minor = a_vals[df_clean["_target"] == "Minor"]
    a_large = a_vals[df_clean["_target"] == "Large"]

    a1 = round(float(np.percentile(a_minor, 75)), 3)
    a2 = round(float(np.percentile(a_large, 15)), 3)
    return gr, a1, a2


def fit_envelopes_unrounded(
    gr_vals: np.ndarray,
    pa_vals: np.ndarray,
    targets: np.ndarray,
    slope_b: float = 0.75,
):
    a_vals = pa_vals / (gr_vals ** slope_b)
    a1 = float(np.percentile(a_vals[targets == "Minor"], 75))
    a2 = float(np.percentile(a_vals[targets == "Large"], 15))
    return a1, a2


def validate_algo_2(
    df_clean: pd.DataFrame,
    pa_col: str,
    slope_b: float = 0.75,
    n_splits: int = 10,
    n_boot: int = 1000,
):
    work = df_clean.reset_index(drop=True)
    gr_vals = (
        work["Kb"].to_numpy(dtype=float)
        * work["Kd"].to_numpy(dtype=float)
        * (10.0 ** (work["Edoa"].to_numpy(dtype=float) / 10.0))
    ) / work["Jo_safe"].to_numpy(dtype=float)
    pa_vals = work[pa_col].to_numpy(dtype=float)
    targets = work["_target"].to_numpy(dtype=object)

    a1_full, a2_full = fit_envelopes_unrounded(gr_vals, pa_vals, targets, slope_b)
    preds_full = np.where(
        pa_vals < a1_full * (gr_vals ** slope_b),
        "Minor",
        np.where(pa_vals < a2_full * (gr_vals ** slope_b), "Moderate", "Large"),
    )
    acc_full = float(np.mean(preds_full == targets) * 100.0)

    class_counts = pd.Series(targets).value_counts()
    min_class_count = int(class_counts.min()) if not class_counts.empty else 0
    effective_splits = min(n_splits, min_class_count)

    cv_acc_overall = None
    cv_acc_std = None
    oof_preds = None
    if effective_splits >= 2:
        skf = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=42)
        oof_preds = np.empty(len(work), dtype=object)
        fold_accs = []
        for train_idx, test_idx in skf.split(work, targets):
            if np.any(targets[train_idx] == "Minor") and np.any(targets[train_idx] == "Large"):
                a1_f, a2_f = fit_envelopes_unrounded(
                    gr_vals[train_idx], pa_vals[train_idx], targets[train_idx], slope_b
                )
            else:
                a1_f, a2_f = a1_full, a2_full
            preds_f = np.where(
                pa_vals[test_idx] < a1_f * (gr_vals[test_idx] ** slope_b),
                "Minor",
                np.where(pa_vals[test_idx] < a2_f * (gr_vals[test_idx] ** slope_b), "Moderate", "Large"),
            )
            oof_preds[test_idx] = preds_f
            fold_accs.append(float(np.mean(preds_f == targets[test_idx]) * 100.0))
        cv_acc_overall = float(np.mean(oof_preds == targets) * 100.0)
        cv_acc_std = float(np.std(fold_accs))

    rng = np.random.default_rng(42)
    a1_boots, a2_boots = [], []
    n_rows = len(work)
    for _ in range(n_boot):
        idx = rng.integers(0, n_rows, size=n_rows)
        t_boot = targets[idx]
        if np.any(t_boot == "Minor") and np.any(t_boot == "Large"):
            a1_b, a2_b = fit_envelopes_unrounded(gr_vals[idx], pa_vals[idx], t_boot, slope_b)
            a1_boots.append(a1_b)
            a2_boots.append(a2_b)

    a1_ci = tuple(float(v) for v in np.percentile(a1_boots, [2.5, 97.5]))
    a2_ci = tuple(float(v) for v in np.percentile(a2_boots, [2.5, 97.5]))

    return {
        "gr": gr_vals,
        "pa": pa_vals,
        "targets": targets,
        "a1_full": a1_full,
        "a2_full": a2_full,
        "acc_full": acc_full,
        "effective_splits": effective_splits,
        "cv_acc_overall": cv_acc_overall,
        "cv_acc_std": cv_acc_std,
        "oof_preds": oof_preds,
        "a1_ci": a1_ci,
        "a2_ci": a2_ci,
    }


def build_ordinal_features(df_clean: pd.DataFrame, pa_col: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "log10(Pa)": np.log10(df_clean[pa_col].to_numpy(dtype=float)),
            "Edoa": df_clean["Edoa"].to_numpy(dtype=float),
            "log10(Jo)": np.log10(df_clean["Jo_safe"].to_numpy(dtype=float)),
            "Kb": df_clean["Kb"].to_numpy(dtype=float),
            "Kd": df_clean["Kd"].to_numpy(dtype=float),
        }
    )


def fit_ordinal_ridge(X: np.ndarray, y: np.ndarray, lam: float):
    n_samples, n_features = X.shape
    init_params = np.zeros(n_features + 2)
    init_params[-2] = -0.5
    init_params[-1] = 0.0

    def loss_and_grad(params):
        beta = params[:n_features]
        theta0 = params[n_features]
        delta1 = float(np.clip(params[n_features + 1], -30.0, 30.0))
        theta1 = theta0 + np.exp(delta1)

        eta = X @ beta
        p0 = special.expit(theta0 - eta)
        p1 = special.expit(theta1 - eta)

        prob_0 = np.clip(p0, 1e-12, 1.0)
        prob_1 = np.clip(p1 - p0, 1e-12, 1.0)
        prob_2 = np.clip(1.0 - p1, 1e-12, 1.0)

        probs = np.vstack([prob_0, prob_1, prob_2]).T
        chosen_probs = probs[np.arange(n_samples), y]
        return float(-np.sum(np.log(chosen_probs)) + 0.5 * lam * np.sum(beta ** 2))

    res = optimize.minimize(
        loss_and_grad, init_params, method="BFGS", options={"maxiter": 500}
    )
    beta = res.x[:n_features]
    theta0 = res.x[n_features]
    theta1 = theta0 + np.exp(float(np.clip(res.x[n_features + 1], -30.0, 30.0)))
    return beta, np.array([theta0, theta1])


def predict_ordinal_probs(X: np.ndarray, beta: np.ndarray, thetas: np.ndarray) -> np.ndarray:
    eta = X @ beta
    p0 = special.expit(thetas[0] - eta)
    p1 = special.expit(thetas[1] - eta)
    probs = np.vstack([p0, np.clip(p1 - p0, 0.0, 1.0), np.clip(1.0 - p1, 0.0, 1.0)]).T
    row_sums = np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)
    return probs / row_sums


def predict_ordinal(X: np.ndarray, beta: np.ndarray, thetas: np.ndarray) -> np.ndarray:
    return np.argmax(predict_ordinal_probs(X, beta, thetas), axis=1)


@st.cache_data(show_spinner="Fitting Ordinal Ridge Regression (10-fold CV + 1,000 bootstraps)...")
def fit_and_validate_ordinal_ridge(X_raw: pd.DataFrame, y: np.ndarray, n_boot: int = 1000):
    lambda_grid = np.logspace(-2, 2, 25)
    class_counts = pd.Series(y).value_counts()
    effective_splits = min(10, int(class_counts.min())) if not class_counts.empty else 0

    if effective_splits >= 2:
        skf = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=42)
        cv_scores = []
        oof_by_lam = []
        for lam in lambda_grid:
            oof_preds = np.zeros_like(y)
            for train_idx, test_idx in skf.split(X_raw, y):
                scaler = StandardScaler()
                X_tr = scaler.fit_transform(X_raw.iloc[train_idx])
                X_te = scaler.transform(X_raw.iloc[test_idx])
                beta_f, thetas_f = fit_ordinal_ridge(X_tr, y[train_idx], float(lam))
                oof_preds[test_idx] = predict_ordinal(X_te, beta_f, thetas_f)
            cv_scores.append(float(np.mean(oof_preds == y)))
            oof_by_lam.append(oof_preds)
        best_idx = int(np.argmax(cv_scores))
        optimal_lambda = float(lambda_grid[best_idx])
        best_cv_acc = float(cv_scores[best_idx] * 100.0)
        best_oof_int = oof_by_lam[best_idx]
    else:
        optimal_lambda = 1.0
        best_cv_acc = None
        best_oof_int = None

    scaler_full = StandardScaler()
    X_std_full = scaler_full.fit_transform(X_raw)
    beta_std_full, thetas_full = fit_ordinal_ridge(X_std_full, y, optimal_lambda)
    safe_scale = np.where(scaler_full.scale_ > 0, scaler_full.scale_, 1.0)
    beta_raw_full = beta_std_full / safe_scale

    full_preds_int = predict_ordinal(X_std_full, beta_std_full, thetas_full)
    full_acc = float(np.mean(full_preds_int == y) * 100.0)

    np.random.seed(42)
    boot_betas_raw = np.zeros((n_boot, len(ORDINAL_FEATURES)))
    for b_idx in range(n_boot):
        idx = np.random.choice(len(y), size=len(y), replace=True)
        X_b = X_raw.iloc[idx]
        y_b = y[idx]
        scaler_b = StandardScaler()
        X_b_std = scaler_b.fit_transform(X_b)
        beta_b_std, _ = fit_ordinal_ridge(X_b_std, y_b, optimal_lambda)
        b_scale = np.where(scaler_b.scale_ > 0, scaler_b.scale_, 1.0)
        boot_betas_raw[b_idx, :] = beta_b_std / b_scale

    se_raw = np.std(boot_betas_raw, axis=0, ddof=1)
    ci_low = np.percentile(boot_betas_raw, 2.5, axis=0)
    ci_high = np.percentile(boot_betas_raw, 97.5, axis=0)
    safe_se = np.where(se_raw > 0, se_raw, np.nan)
    z_scores = beta_raw_full / safe_se
    p_values = 2.0 * (1.0 - stats.norm.cdf(np.abs(z_scores)))

    table2 = pd.DataFrame(
        {
            "Predictor (Raw Units)": ORDINAL_FEATURES,
            "Coef (beta)": np.round(beta_raw_full, 4),
            "Bootstrap SE": np.round(se_raw, 4),
            "95% CI Lower": np.round(ci_low, 4),
            "95% CI Upper": np.round(ci_high, 4),
            "Wald z-score": np.round(z_scores, 3),
            "p-value": np.round(p_values, 5),
            "Significant (p<=0.05)": ["YES" if p <= 0.05 else "No" for p in p_values],
        }
    )

    return {
        "optimal_lambda": optimal_lambda,
        "best_cv_acc": best_cv_acc,
        "effective_splits": effective_splits,
        "full_acc": full_acc,
        "full_preds": np.array([CLASSES[i] for i in full_preds_int], dtype=object),
        "oof_preds": (
            np.array([CLASSES[i] for i in best_oof_int], dtype=object)
            if best_oof_int is not None
            else None
        ),
        "scaler_mean": scaler_full.mean_,
        "scaler_scale": safe_scale,
        "beta_std": beta_std_full,
        "thetas": thetas_full,
        "table2": table2,
    }


def evaluate_predictions(actual: np.ndarray, preds: np.ndarray):
    acc = float(np.mean(preds == actual) * 100.0)
    large_mask = actual == "Large"
    large_caught = float(np.mean(preds[large_mask] == "Large") * 100.0) if np.any(large_mask) else 0.0
    large_as_minor = int(np.sum((actual == "Large") & (preds == "Minor")))
    return acc, large_caught, large_as_minor


with st.sidebar:
    st.header("Algorithm Selection")
    selected_algo = st.radio(
        "Active algorithm",
        [ALGO_1, ALGO_2, ALGO_3],
        index=1,
    )
    prof = DEFAULT_PROFILES[selected_algo]
    dec = prof["decimals"]
    st.caption(f"`{prof['formula_label']}`")

    shift_const = st.number_input(
        "Algorithm 1 Edoa shift constant",
        value=30.0,
        step=5.0,
        format="%.1f",
        help="Use 30.0 for the 2nd script baseline (Shift +30) or 25.0 when min(Edoa) > -25 in the 1st script.",
    )
    if selected_algo in (ALGO_1, ALGO_2):
        b_exp = float(prof["b"])
        a1_default = float(prof["a1"])
        a2_default = float(prof["a2"])
        st.text_input("Exponent b (fixed)", value=f"{b_exp:.2f}", disabled=True)
        st.text_input(
            f"Default a1 — Minor / Moderate ({dec} dec)",
            value=f"{a1_default:.{dec}f}",
            disabled=True,
        )
        st.text_input(
            f"Default a2 — Moderate / Large ({dec} dec)",
            value=f"{a2_default:.{dec}f}",
            disabled=True,
        )
    else:
        b_exp = 0.75
        a1_default = None
        a2_default = None
        st.info("Upload `spillway_V.csv` below to train Algorithm 3 and enable single-case probability predictions.")

    run_ordinal = st.checkbox(
        "Fit Algorithm 3 (Ordinal Ridge + 1,000 bootstraps) on CSV upload",
        value=True,
    )
    compare_both = st.checkbox("Compare models side by side", value=True)

st.subheader("Single Case Prediction")
c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    kb = st.number_input("Kb", min_value=0.01, value=10.0, step=0.5)
with c2:
    kd = st.number_input("Kd", min_value=0.01, value=2.0, step=0.1)
with c3:
    edoa = st.number_input("Edoa", value=-5.0, step=1.0, format="%.2f")
with c4:
    jo_mm = st.number_input(
        "Jo (mm, 0 maps to 0.05)",
        min_value=0.0,
        value=50.0,
        step=1.0,
        format="%.2f",
    )
with c5:
    pa = st.number_input("Pa (kW/m²)", min_value=0.01, value=150.0, step=5.0)

single_slot = st.container()

st.divider()
st.subheader("Batch Evaluation & Classification (`spillway_V.csv`)")
uploaded_file = st.file_uploader(
    "Upload spillway dataset CSV (for example spillway_V.csv)",
    type=["csv"],
)

ordinal_fit = None
if uploaded_file is not None:
    df_raw = pd.read_csv(uploaded_file)
    df_raw.columns = df_raw.columns.str.strip()
    cols = list(df_raw.columns)

    target_candidates = [c for c in cols if "Erosion" in c]
    default_target = target_candidates[0] if target_candidates else cols[0]
    pa_candidates = [c for c in cols if c.startswith("Pa")]
    default_pa = pa_candidates[0] if pa_candidates else cols[0]
    jo_default = "Jo (mm)" if "Jo (mm)" in cols else cols[0]

    s1, s2, s3 = st.columns(3)
    with s1:
        target_col = st.selectbox("Erosion class column", cols, index=cols.index(default_target))
    with s2:
        pa_col = st.selectbox("Pa column (kW/m²)", cols, index=cols.index(default_pa))
    with s3:
        jo_col = st.selectbox("Jo column (supports <, >, ranges)", cols, index=cols.index(jo_default))

    refit_from_csv = st.checkbox(
        "Recompute a1 and a2 from uploaded CSV using each algorithm's formula",
        value=True,
    )
    auto_shift_rule = st.checkbox(
        "Use 1st-script automatic shift rule (25 if min(Edoa) > -25) for Algorithm 1",
        value=False,
    )

    required = {"Kb", "Kd", "Edoa"}
    if not required.issubset(set(cols)):
        st.warning("Uploaded CSV must contain columns `Kb`, `Kd`, and `Edoa`.")
    else:
        work = df_raw.copy()
        work["_target"] = work[target_col].astype(str).str.strip()
        work = work[work["_target"].isin(CLASSES)].copy()
        work["Jo_numeric"] = work[jo_col].apply(parse_jo)
        work["Kb"] = pd.to_numeric(work["Kb"], errors="coerce")
        work["Kd"] = pd.to_numeric(work["Kd"], errors="coerce")
        work["Edoa"] = pd.to_numeric(work["Edoa"], errors="coerce")
        work[pa_col] = pd.to_numeric(work[pa_col], errors="coerce")

        df_clean = work.dropna(subset=["Kb", "Kd", "Edoa", "Jo_numeric", pa_col]).copy()
        df_clean["Jo_safe"] = df_clean["Jo_numeric"].replace(0, 0.05)
        df_clean = df_clean[
            (df_clean["Kb"] > 0) & (df_clean["Kd"] > 0) & (df_clean[pa_col] > 0)
        ].copy()
        df_clean.reset_index(drop=True, inplace=True)

        if df_clean.empty:
            st.warning("No valid rows remained after filtering Minor/Moderate/Large and positive parameters.")
        else:
            fixed_s = None if auto_shift_rule else shift_const
            gr_1, fit_a1_1, fit_a2_1, used_shift = fit_algo_1_from_df(
                df_clean, pa_col, b=0.75, fixed_shift=fixed_s
            )
            gr_2, fit_a1_2, fit_a2_2 = fit_algo_2_from_df(df_clean, pa_col, b=0.75)

            if refit_from_csv:
                use_a1_1, use_a2_1 = fit_a1_1, fit_a2_1
                use_a1_2, use_a2_2 = fit_a1_2, fit_a2_2
            else:
                use_a1_1, use_a2_1 = DEFAULT_PROFILES[ALGO_1]["a1"], DEFAULT_PROFILES[ALGO_1]["a2"]
                use_a1_2, use_a2_2 = DEFAULT_PROFILES[ALGO_2]["a1"], DEFAULT_PROFILES[ALGO_2]["a2"]

            preds_1 = np.where(
                df_clean[pa_col] < use_a1_1 * (gr_1 ** 0.75),
                "Minor",
                np.where(df_clean[pa_col] < use_a2_1 * (gr_1 ** 0.75), "Moderate", "Large"),
            )
            preds_2 = np.where(
                df_clean[pa_col] < use_a1_2 * (gr_2 ** 0.75),
                "Minor",
                np.where(df_clean[pa_col] < use_a2_2 * (gr_2 ** 0.75), "Moderate", "Large"),
            )

            actual = df_clean["_target"].values
            acc_1, rec_1, under_1 = evaluate_predictions(actual, preds_1)
            acc_2, rec_2, under_2 = evaluate_predictions(actual, preds_2)

            summary_rows = [
                {
                    "Algorithm": f"{ALGO_1} (shift +{used_shift:g})",
                    "Parameters": f"a1 = {use_a1_1:.2f}, a2 = {use_a2_1:.2f}",
                    "Accuracy_%": round(acc_1, 1),
                    "Large_Caught_%": round(rec_1, 1),
                    "Large_as_Minor": under_1,
                },
                {
                    "Algorithm": ALGO_2,
                    "Parameters": f"a1 = {use_a1_2:.3f}, a2 = {use_a2_2:.3f}",
                    "Accuracy_%": round(acc_2, 1),
                    "Large_Caught_%": round(rec_2, 1),
                    "Large_as_Minor": under_2,
                },
            ]

            if run_ordinal or selected_algo == ALGO_3:
                X_raw_df = build_ordinal_features(df_clean, pa_col)
                y_int = df_clean["_target"].map(CLASS_TO_INT).to_numpy(dtype=int)
                ordinal_fit = fit_and_validate_ordinal_ridge(X_raw_df, y_int, n_boot=1000)
                acc_3, rec_3, under_3 = evaluate_predictions(actual, ordinal_fit["full_preds"])
                cv_tag = (
                    f", CV = {ordinal_fit['best_cv_acc']:.1f}%"
                    if ordinal_fit["best_cv_acc"] is not None
                    else ""
                )
                summary_rows.append(
                    {
                        "Algorithm": ALGO_3,
                        "Parameters": f"lambda = {ordinal_fit['optimal_lambda']:.3f}{cv_tag}",
                        "Accuracy_%": round(acc_3, 1),
                        "Large_Caught_%": round(rec_3, 1),
                        "Large_as_Minor": under_3,
                    }
                )

            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

            if selected_algo == ALGO_1:
                active_preds = preds_1
            elif selected_algo == ALGO_2:
                active_preds = preds_2
            else:
                active_preds = ordinal_fit["full_preds"]

            st.markdown(f"#### Confusion Matrix — {selected_algo}")
            cm = pd.crosstab(
                pd.Series(actual, name="Actual"),
                pd.Series(active_preds, name="Predicted"),
            ).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
            st.dataframe(cm, use_container_width=True)

            if (df_clean["_target"] == "Minor").any() and (df_clean["_target"] == "Large").any():
                val = validate_algo_2(df_clean, pa_col, slope_b=0.75, n_splits=10, n_boot=1000)
                st.markdown("#### Algorithm 2 Validation (10-Fold Stratified CV & 1,000 Bootstrap CIs)")
                v1, v2, v3, v4 = st.columns(4)
                v1.metric("In-Sample Accuracy (unrounded)", f"{val['acc_full']:.1f}%")
                if val["cv_acc_overall"] is not None:
                    v2.metric(
                        f"{val['effective_splits']}-Fold Stratified CV",
                        f"{val['cv_acc_overall']:.1f}% (± {val['cv_acc_std']:.1f}%)",
                    )
                else:
                    v2.metric("Stratified CV", "Too few samples")
                v3.metric(
                    "a1 (95% Bootstrap CI)",
                    f"{val['a1_full']:.2f} [{val['a1_ci'][0]:.2f}–{val['a1_ci'][1]:.2f}]",
                )
                v4.metric(
                    "a2 (95% Bootstrap CI)",
                    f"{val['a2_full']:.2f} [{val['a2_ci'][0]:.2f}–{val['a2_ci'][1]:.2f}]",
                )

                if val["oof_preds"] is not None:
                    st.markdown("##### Out-of-Sample (Stratified CV) Confusion Matrix — Algorithm 2")
                    cm_cv = pd.crosstab(
                        pd.Series(val["targets"], name="Actual"),
                        pd.Series(val["oof_preds"], name="CV Predicted"),
                    ).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
                    st.dataframe(cm_cv, use_container_width=True)

                fig_val, ax_val = plt.subplots(figsize=(9.0, 5.2))
                colors = {"Minor": "#2ca02c", "Moderate": "#ff7f0e", "Large": "#d62728"}
                markers = {"Minor": "o", "Moderate": "s", "Large": "^"}
                for c in CLASSES:
                    mask_c = val["targets"] == c
                    ax_val.scatter(
                        val["gr"][mask_c],
                        val["pa"][mask_c],
                        c=colors[c],
                        marker=markers[c],
                        s=55,
                        alpha=0.85,
                        edgecolors="black",
                        linewidth=0.6,
                        label=f"{c} Erosion (n={int(np.sum(mask_c))})",
                    )

                gr_lo = float(val["gr"].min()) * 0.7
                gr_hi = float(val["gr"].max()) * 1.4
                xv = np.logspace(np.log10(gr_lo), np.log10(gr_hi), 200)
                y1_v = val["a1_full"] * (xv ** 0.75)
                y2_v = val["a2_full"] * (xv ** 0.75)

                ax_val.plot(
                    xv,
                    y1_v,
                    "k--",
                    linewidth=1.6,
                    label=(
                        f"Minor / Mod: Pa = {val['a1_full']:.1f} * G_R^0.75 "
                        f"(95% CI: {val['a1_ci'][0]:.1f}–{val['a1_ci'][1]:.1f})"
                    ),
                )
                ax_val.plot(
                    xv,
                    y2_v,
                    "k-",
                    linewidth=1.8,
                    label=(
                        f"Mod / Large: Pa = {val['a2_full']:.1f} * G_R^0.75 "
                        f"(95% CI: {val['a2_ci'][0]:.1f}–{val['a2_ci'][1]:.1f})"
                    ),
                )
                ax_val.fill_between(
                    xv,
                    val["a1_ci"][0] * (xv ** 0.75),
                    val["a1_ci"][1] * (xv ** 0.75),
                    color="gray",
                    alpha=0.22,
                )
                ax_val.fill_between(
                    xv,
                    val["a2_ci"][0] * (xv ** 0.75),
                    val["a2_ci"][1] * (xv ** 0.75),
                    color="gray",
                    alpha=0.22,
                    label="95% Bootstrap Confidence Band",
                )

                yb = min(float(val["pa"].min()) * 0.5, float(y1_v.min()) * 0.5)
                yt = max(float(val["pa"].max()) * 2.0, float(y2_v.max()) * 1.5)
                ax_val.fill_between(xv, yb, y1_v, color="#2ca02c", alpha=0.06)
                ax_val.fill_between(xv, y1_v, y2_v, color="#ff7f0e", alpha=0.06)
                ax_val.fill_between(xv, y2_v, yt, color="#d62728", alpha=0.06)

                ax_val.set_xscale("log")
                ax_val.set_yscale("log")
                ax_val.set_xlim(gr_lo, gr_hi)
                ax_val.set_ylim(yb, yt)
                ax_val.set_xlabel("Composite Geomechanical Resistance Index G_R = (Kb * Kd * 10^(Edoa/10)) / Jo")
                ax_val.set_ylabel("Unit Stream Power Dissipation Pa (kW/m²)")
                cv_label = (
                    f"{val['cv_acc_overall']:.1f}%"
                    if val["cv_acc_overall"] is not None
                    else "N/A"
                )
                ax_val.set_title(
                    f"Validated Algorithm 2 Chart (In-Sample: {val['acc_full']:.1f}% | CV: {cv_label})"
                )
                ax_val.grid(True, which="major", linestyle="-", alpha=0.4)
                ax_val.grid(True, which="minor", linestyle=":", alpha=0.25)
                ax_val.legend(loc="best", frameon=True, fontsize=8)
                st.pyplot(fig_val)
                plt.close(fig_val)

            if ordinal_fit is not None:
                st.markdown("#### Table 2: Penalized Ordinal Ridge Regression Results (1,000 Bootstraps)")
                o1, o2, o3 = st.columns(3)
                o1.metric("Optimal Ridge Penalty (lambda)", f"{ordinal_fit['optimal_lambda']:.3f}")
                if ordinal_fit["best_cv_acc"] is not None:
                    o2.metric(
                        f"{ordinal_fit['effective_splits']}-Fold Stratified CV Accuracy",
                        f"{ordinal_fit['best_cv_acc']:.1f}%",
                    )
                else:
                    o2.metric("Stratified CV Accuracy", "Too few samples")
                o3.metric("In-Sample Accuracy", f"{ordinal_fit['full_acc']:.1f}%")
                st.dataframe(ordinal_fit["table2"], use_container_width=True, hide_index=True)

                if ordinal_fit["oof_preds"] is not None:
                    st.markdown("##### Out-of-Sample (Stratified CV) Confusion Matrix — Algorithm 3")
                    cm_ord_cv = pd.crosstab(
                        pd.Series(actual, name="Actual"),
                        pd.Series(ordinal_fit["oof_preds"], name="CV Predicted"),
                    ).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
                    st.dataframe(cm_ord_cv, use_container_width=True)

            out_df = df_clean.drop(columns=["_target"]).copy()
            out_df["G_R_Algo1"] = gr_1
            out_df["Pred_Algo1"] = preds_1
            out_df["G_R_Algo2"] = gr_2
            out_df["Pred_Algo2"] = preds_2
            if ordinal_fit is not None:
                out_df["Pred_Algo3_OrdinalRidge"] = ordinal_fit["full_preds"]
            out_df["Active_Predicted_Class"] = active_preds

            st.dataframe(out_df.head(25), use_container_width=True)
            st.download_button(
                "Download classified CSV",
                data=out_df.to_csv(index=False).encode("utf-8"),
                file_name="spillway_classified.csv",
                mime="text/csv",
            )

with single_slot:
    jo_safe_single = 0.05 if jo_mm == 0 else jo_mm
    ord_single_probs = None
    ord_single_cls = None
    if ordinal_fit is not None:
        x_single = np.array([[np.log10(pa), edoa, np.log10(jo_safe_single), kb, kd]], dtype=float)
        x_single_std = (x_single - ordinal_fit["scaler_mean"]) / ordinal_fit["scaler_scale"]
        ord_single_probs = predict_ordinal_probs(
            x_single_std, ordinal_fit["beta_std"], ordinal_fit["thetas"]
        )[0]
        ord_single_cls = CLASSES[int(np.argmax(ord_single_probs))]

    gr_1_s = compute_gr(kb, kd, edoa, jo_mm, ALGO_1, shift_const=shift_const)
    gr_2_s = compute_gr(kb, kd, edoa, jo_mm, ALGO_2, shift_const=shift_const)
    cls_1_s, b1_1_s, b2_1_s = classify_pa(
        pa, gr_1_s, float(DEFAULT_PROFILES[ALGO_1]["a1"]), float(DEFAULT_PROFILES[ALGO_1]["a2"]), 0.75
    )
    cls_2_s, b1_2_s, b2_2_s = classify_pa(
        pa, gr_2_s, float(DEFAULT_PROFILES[ALGO_2]["a1"]), float(DEFAULT_PROFILES[ALGO_2]["a2"]), 0.75
    )

    if selected_algo == ALGO_3:
        if ord_single_probs is None:
            st.info("Upload `spillway_V.csv` below to fit Algorithm 3 and view single-case class probabilities.")
        else:
            p1, p2, p3, p4 = st.columns(4)
            p1.metric("Predicted Class (Ordinal Ridge)", ord_single_cls)
            p2.metric("P(Minor)", f"{ord_single_probs[0] * 100.0:.1f}%")
            p3.metric("P(Moderate)", f"{ord_single_probs[1] * 100.0:.1f}%")
            p4.metric("P(Large)", f"{ord_single_probs[2] * 100.0:.1f}%")
    else:
        gr_active = gr_1_s if selected_algo == ALGO_1 else gr_2_s
        if not np.isfinite(gr_active) or gr_active <= 0:
            st.warning(
                f"Computed `G_R` is `{gr_active}` (not positive). For Algorithm 1, ensure `Edoa + {shift_const:g} > 0`."
            )
        else:
            pred_cls, b1_val, b2_val = classify_pa(pa, gr_active, a1_default, a2_default, b_exp)
            ratio_val = pa / (gr_active ** b_exp)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Predicted Class", pred_cls)
            m2.metric("G_R", f"{gr_active:,.4g}")
            m3.metric("Pa / G_R^0.75", f"{ratio_val:.{dec}f}")
            m4.metric("Thresholds Minor | Mod (kW/m²)", f"{b1_val:,.2f} | {b2_val:,.2f}")

            fig, ax = plt.subplots(figsize=(8.6, 4.4))
            gr_min = max(gr_active * 0.25, 1e-4)
            gr_max = max(gr_active * 4.0, gr_min * 10.0)
            x_vals = np.logspace(np.log10(gr_min), np.log10(gr_max), 200)
            y1 = a1_default * (x_vals ** b_exp)
            y2 = a2_default * (x_vals ** b_exp)

            ax.plot(x_vals, y1, "k--", linewidth=1.5, label=f"Minor / Mod: Pa = {a1_default:.{dec}f} * G_R^0.75")
            ax.plot(x_vals, y2, "k-", linewidth=1.7, label=f"Mod / Large: Pa = {a2_default:.{dec}f} * G_R^0.75")

            y_bot = min(pa * 0.4, float(y1.min()) * 0.5)
            y_top = max(pa * 2.5, float(y2.max()) * 1.5)
            ax.fill_between(x_vals, y_bot, y1, color="#2ca02c", alpha=0.08)
            ax.fill_between(x_vals, y1, y2, color="#ff7f0e", alpha=0.08)
            ax.fill_between(x_vals, y2, y_top, color="#d62728", alpha=0.08)

            ax.scatter([gr_active], [pa], color="#1864ab", s=85, zorder=5, label=f"Input ({pred_cls})")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(gr_min, gr_max)
            ax.set_ylim(y_bot, y_top)
            ax.set_xlabel("Geomechanical Index G_R (log scale)")
            ax.set_ylabel("Unit Stream Power Pa (kW/m², log scale)")
            ax.set_title(f"Log-Log Erosion Classification — {selected_algo}")
            ax.grid(True, which="major", linestyle="-", alpha=0.4)
            ax.grid(True, which="minor", linestyle=":", alpha=0.25)
            ax.legend(loc="best", fontsize=8.5, frameon=True)
            st.pyplot(fig)
            plt.close(fig)

    if compare_both:
        comp_rows = [
            {
                "Algorithm": ALGO_1,
                "Index / Penalty": f"G_R = {gr_1_s:,.4g}" if np.isfinite(gr_1_s) else "Invalid",
                "Details": (
                    f"Thresholds: {b1_1_s:,.2f} | {b2_1_s:,.2f} kW/m²"
                    if b1_1_s is not None
                    else "G_R <= 0"
                ),
                "Predicted Class": cls_1_s if cls_1_s is not None else "Invalid G_R <= 0",
            },
            {
                "Algorithm": ALGO_2,
                "Index / Penalty": f"G_R = {gr_2_s:,.4g}" if np.isfinite(gr_2_s) else "Invalid",
                "Details": (
                    f"Thresholds: {b1_2_s:,.2f} | {b2_2_s:,.2f} kW/m²"
                    if b1_2_s is not None
                    else "G_R <= 0"
                ),
                "Predicted Class": cls_2_s if cls_2_s is not None else "Invalid G_R <= 0",
            },
        ]
        if ord_single_probs is not None:
            comp_rows.append(
                {
                    "Algorithm": ALGO_3,
                    "Index / Penalty": f"lambda = {ordinal_fit['optimal_lambda']:.3f}",
                    "Details": (
                        f"P(Minor/Mod/Large): {ord_single_probs[0]*100:.1f}% / "
                        f"{ord_single_probs[1]*100:.1f}% / {ord_single_probs[2]*100:.1f}%"
                    ),
                    "Predicted Class": ord_single_cls,
                }
            )
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)
