import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Spillway Erosion Classifier",
    layout="wide",
)

st.title("Spillway Erosion Classifier")
st.write(
    "Switch between **Algorithm 1 (Shifted Edoa + Geometric Midpoint, 2 decimals)** "
    "and **Algorithm 2 (2nd Code Best Model: `10^(Edoa/10)` + Conservative Envelope, 3 decimals)**. "
    "Single-case predictions use the locked baseline constants below, and uploading `spillway_V.csv` "
    "computes `G_R` directly from `Kb`, `Kd`, `Edoa`, and `Jo (mm)` with accuracy and confusion matrices."
)

CLASSES = ["Minor", "Moderate", "Large"]

ALGO_1 = "Algorithm 1: Shifted Edoa + Geometric Midpoint"
ALGO_2 = "Algorithm 2: 10^(Edoa/10) + Conservative Envelope (Best)"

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
        [ALGO_1, ALGO_2],
        index=1,
    )
    prof = DEFAULT_PROFILES[selected_algo]
    dec = prof["decimals"]
    b_exp = float(prof["b"])
    a1_default = float(prof["a1"])
    a2_default = float(prof["a2"])

    st.caption(f"`{prof['formula_label']}`")
    shift_const = st.number_input(
        "Algorithm 1 Edoa shift constant",
        value=30.0,
        step=5.0,
        format="%.1f",
        help="Use 30.0 for the 2nd script baseline (Shift +30) or 25.0 when min(Edoa) > -25 in the 1st script.",
    )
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
    compare_both = st.checkbox("Compare both algorithms side by side", value=True)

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

gr_active = compute_gr(kb, kd, edoa, jo_mm, selected_algo, shift_const=shift_const)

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

    other_algo = ALGO_1 if selected_algo == ALGO_2 else ALGO_2
    other_prof = DEFAULT_PROFILES[other_algo]
    other_dec = other_prof["decimals"]
    gr_other = compute_gr(kb, kd, edoa, jo_mm, other_algo, shift_const=shift_const)
    other_cls, other_b1, other_b2 = classify_pa(
        pa, gr_other, float(other_prof["a1"]), float(other_prof["a2"]), float(other_prof["b"])
    )

    if compare_both:
        comp_df = pd.DataFrame(
            [
                {
                    "Algorithm": selected_algo,
                    "G_R": round(gr_active, 4) if np.isfinite(gr_active) else None,
                    "a1": f"{a1_default:.{dec}f}",
                    "a2": f"{a2_default:.{dec}f}",
                    "Minor / Mod Pa (kW/m²)": round(b1_val, 3),
                    "Mod / Large Pa (kW/m²)": round(b2_val, 3),
                    "Predicted Class": pred_cls,
                },
                {
                    "Algorithm": other_algo,
                    "G_R": round(gr_other, 4) if np.isfinite(gr_other) else None,
                    "a1": f"{float(other_prof['a1']):.{other_dec}f}",
                    "a2": f"{float(other_prof['a2']):.{other_dec}f}",
                    "Minor / Mod Pa (kW/m²)": round(other_b1, 3) if other_b1 is not None else None,
                    "Mod / Large Pa (kW/m²)": round(other_b2, 3) if other_b2 is not None else None,
                    "Predicted Class": other_cls if other_cls is not None else "Invalid G_R <= 0",
                },
            ]
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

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

st.divider()
st.subheader("Batch Evaluation & Classification (`spillway_V.csv`)")
uploaded_file = st.file_uploader(
    "Upload spillway dataset CSV (for example spillway_V.csv)",
    type=["csv"],
)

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

            summary_table = pd.DataFrame(
                [
                    {
                        "Algorithm": f"{ALGO_1} (shift +{used_shift:g})",
                        "a1": f"{use_a1_1:.2f}",
                        "a2": f"{use_a2_1:.2f}",
                        "Accuracy_%": round(acc_1, 1),
                        "Large_Caught_%": round(rec_1, 1),
                        "Large_as_Minor": under_1,
                    },
                    {
                        "Algorithm": ALGO_2,
                        "a1": f"{use_a1_2:.3f}",
                        "a2": f"{use_a2_2:.3f}",
                        "Accuracy_%": round(acc_2, 1),
                        "Large_Caught_%": round(rec_2, 1),
                        "Large_as_Minor": under_2,
                    },
                ]
            )
            st.dataframe(summary_table, use_container_width=True, hide_index=True)

            active_preds = preds_1 if selected_algo == ALGO_1 else preds_2
            active_gr = gr_1 if selected_algo == ALGO_1 else gr_2
            st.markdown(f"#### Confusion Matrix — {selected_algo}")
            cm = pd.crosstab(
                pd.Series(actual, name="Actual"),
                pd.Series(active_preds, name="Predicted"),
            ).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
            st.dataframe(cm, use_container_width=True)

            out_df = df_clean.drop(columns=["_target"]).copy()
            out_df["G_R_Algo1"] = gr_1
            out_df["Pred_Algo1"] = preds_1
            out_df["G_R_Algo2"] = gr_2
            out_df["Pred_Algo2"] = preds_2
            out_df["Active_G_R"] = active_gr
            out_df["Active_Predicted_Class"] = active_preds

            st.dataframe(out_df.head(25), use_container_width=True)
            st.download_button(
                "Download classified CSV",
                data=out_df.to_csv(index=False).encode("utf-8"),
                file_name="spillway_classified.csv",
                mime="text/csv",
            )
