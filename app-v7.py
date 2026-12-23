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
    "Switch between **First code model** (`med(Pa) / med(G_R)^0.75`, 2 decimals) "
    "and **Second code best model** (`med(Pa / G_R^0.75)`, 3 decimals), locked to "
    "their original calculated multipliers (`a1 = 0.15 / 0.150`, `a2 = 1.24 / 1.240`, "
    "exponent `0.75`). Upload `spillway_V.csv` below to inspect or classify rows."
)

# Fixed original best calculated model constants (not overwritten by CSV uploads)
MODEL_PROFILES = {
    "First code model": {
        "a1": 0.15,
        "a2": 1.24,
        "exponent": 0.75,
        "decimals": 2,
        "formula_label": "med(Pa) / med(G_R)^exp",
    },
    "Second code best model": {
        "a1": 0.150,
        "a2": 1.240,
        "exponent": 0.75,
        "decimals": 3,
        "formula_label": "med(Pa / G_R^exp)",
    },
}

GR_MODES = [
    "Exponential Edoa (exp(c * Edoa))",
    "Direct Edoa product (|Kb * Kd * Edoa / Jo|)",
]


def compute_gr(
    kb: float,
    kd: float,
    edoa: float,
    jo_mm: float,
    gr_mode: str,
    edoa_coeff: float,
    jo_in_meters: bool,
    use_abs_gr: bool,
):
    """Return (raw_gr, effective_gr) so negative Edoa can either scale exponentially or linearly."""
    jo_val = max((jo_mm / 1000.0) if jo_in_meters else jo_mm, 1e-6)
    if gr_mode == GR_MODES[0]:
        exponent_arg = float(np.clip(edoa_coeff * edoa, -50.0, 50.0))
        raw = (kb * kd * float(np.exp(exponent_arg))) / jo_val
    else:
        raw = (kb * kd * edoa) / jo_val
    eff = abs(raw) if use_abs_gr else raw
    return float(raw), float(eff)


def classify_pa(pa: float, gr: float, b1: float, b2: float, exp: float):
    if gr <= 0:
        return None, None, None
    scale = gr ** exp
    pa_minor_max = b1 * scale
    pa_moderate_max = b2 * scale
    if pa < pa_minor_max:
        label = "Minor"
    elif pa < pa_moderate_max:
        label = "Moderate"
    else:
        label = "Large"
    return label, pa_minor_max, pa_moderate_max


def normalize_class_label(val) -> str:
    text = str(val).strip().lower()
    if "minor" in text:
        return "Minor"
    if "mod" in text:
        return "Moderate"
    if "large" in text or "major" in text or "severe" in text:
        return "Large"
    return str(val).strip()


def summarize_dataset_ratios(df: pd.DataFrame, c_pa: str, c_gr: str, c_cls: str, exp: float):
    """Read-only comparison of Script 1 (2 dec) and Script 2 (3 dec) ratios on an uploaded CSV."""
    work = df[[c_pa, c_gr, c_cls]].copy()
    work["_pa"] = pd.to_numeric(work[c_pa], errors="coerce")
    work["_gr"] = pd.to_numeric(work[c_gr], errors="coerce")
    work["_cls"] = work[c_cls].map(normalize_class_label)
    work = work.dropna(subset=["_pa", "_gr"])
    work = work[work["_gr"] > 0]

    per_class = {}
    for cls_name in ("Minor", "Moderate", "Large"):
        sub = work[work["_cls"] == cls_name]
        if sub.empty:
            continue
        s1_val = round(float(sub["_pa"].median() / (sub["_gr"].median() ** exp)), 2)
        s2_val = round(float((sub["_pa"] / (sub["_gr"] ** exp)).median()), 3)
        per_class[cls_name] = {
            "count": len(sub),
            "s1": s1_val,
            "s2": s2_val,
        }
    return per_class


with st.sidebar:
    st.header("Model Selection")
    selected_model = st.radio(
        "Active model",
        list(MODEL_PROFILES.keys()),
        index=1,
    )
    profile = MODEL_PROFILES[selected_model]
    dec = profile["decimals"]
    a1 = float(profile["a1"])
    a2 = float(profile["a2"])
    exponent = float(profile["exponent"])

    st.caption(f"Baseline definition: `{profile['formula_label']}` ({dec} decimals)")
    st.markdown("**Fixed original best parameters**")
    st.text_input("G_R exponent (dimensionless, fixed)", value=f"{exponent:.2f}", disabled=True)
    st.text_input(
        f"a1 — Minor / Moderate ({selected_model}, fixed)",
        value=f"{a1:.{dec}f}",
        disabled=True,
    )
    st.text_input(
        f"a2 — Moderate / Large ({selected_model}, fixed)",
        value=f"{a2:.{dec}f}",
        disabled=True,
    )

    st.divider()
    st.markdown("**How `Edoa` enters `G_R`**")
    gr_mode = st.radio(
        "Edoa formulation",
        GR_MODES,
        index=0,
        help=(
            "With exp(c * Edoa), more negative Edoa sharply shrinks G_R and lowers the "
            "Minor/Moderate/Large Pa thresholds so erosion-prone cases classify as Large "
            "instead of Minor."
        ),
    )
    edoa_coeff = 1.0
    if gr_mode == GR_MODES[0]:
        edoa_coeff = st.number_input(
            "Edoa coefficient c in exp(c * Edoa) (dimensionless)",
            value=1.0,
            step=0.1,
            format="%.3f",
            help="Positive c means more negative Edoa produces smaller G_R (weaker rock resistance).",
        )
    jo_in_meters = st.checkbox(
        "Convert Jo from mm to m (Jo / 1000)",
        value=False,
        help="Dividing by Jo in meters multiplies G_R by 1,000x, which pushes thresholds upward.",
    )
    use_abs_gr = st.checkbox(
        "Use magnitude |G_R| when raw G_R is negative",
        value=True,
        help="Fractional exponents like G_R^0.75 require a positive base.",
    )
    compare_both = st.checkbox("Compare both models side by side", value=True)

jo_unit = "m" if jo_in_meters else "mm"
gr_unit_tag = f"index, Jo in {jo_unit}"

st.subheader("Single Case Prediction")
col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    kb = st.number_input("Kb (dimensionless)", min_value=0.01, value=10.0, step=0.5)
with col2:
    kd = st.number_input("Kd (dimensionless)", min_value=0.01, value=2.0, step=0.1)
with col3:
    edoa = st.number_input("Edoa (dimensionless)", value=-1.0, step=0.25, format="%.3f")
with col4:
    jo_mm = st.number_input("Jo (mm)", min_value=0.1, value=50.0, step=1.0)
with col5:
    pa = st.number_input("Pa (kW/m²)", min_value=0.0, value=150.0, step=5.0)

use_direct_gr = st.checkbox("Override computed G_R with a direct value", value=False)
if use_direct_gr:
    raw_gr = st.number_input(f"Direct G_R ({gr_unit_tag})", value=400.0, step=10.0)
    g_r = abs(raw_gr) if use_abs_gr else raw_gr
else:
    raw_gr, g_r = compute_gr(
        kb=kb,
        kd=kd,
        edoa=edoa,
        jo_mm=jo_mm,
        gr_mode=gr_mode,
        edoa_coeff=edoa_coeff,
        jo_in_meters=jo_in_meters,
        use_abs_gr=use_abs_gr,
    )

if g_r <= 0:
    st.warning(
        f"Computed `G_R` is `{raw_gr:,.4f}` ({gr_unit_tag}, not positive). Because `G_R^{exponent:.2f}` is "
        "not real for negative bases, turn on **Use magnitude |G_R| when raw G_R is negative** "
        "in the sidebar or enter a positive direct `G_R`."
    )
else:
    if raw_gr < 0 and use_abs_gr:
        st.caption(
            f"Signed `G_R` = `{raw_gr:,.4f}` ({gr_unit_tag}); using `|G_R|` = `{g_r:,.4f}` for `G_R^{exponent:.2f}`."
        )

    pred_class, bound_1, bound_2 = classify_pa(pa, g_r, a1, a2, exponent)
    ratio_val = pa / (g_r ** exponent)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Class ({selected_model})", pred_class)
    m2.metric(
        f"|G_R| ({gr_unit_tag})" if (raw_gr < 0 and use_abs_gr) else f"G_R ({gr_unit_tag})",
        f"{g_r:,.4g}",
    )
    m3.metric("Pa / G_R^exp (kW/m² per G_R^exp)", f"{ratio_val:.{dec}f}")
    m4.metric("Thresholds Minor | Mod (kW/m²)", f"{bound_1:,.2f} | {bound_2:,.2f}")

    other_name = (
        "Second code best model"
        if selected_model == "First code model"
        else "First code model"
    )
    other_prof = MODEL_PROFILES[other_name]
    other_a1 = float(other_prof["a1"])
    other_a2 = float(other_prof["a2"])
    other_exp = float(other_prof["exponent"])
    other_dec = other_prof["decimals"]

    if compare_both:
        other_cls, other_b1, other_b2 = classify_pa(pa, g_r, other_a1, other_a2, other_exp)
        comp_df = pd.DataFrame(
            [
                {
                    "Model": selected_model,
                    "Formula": profile["formula_label"],
                    "a1 (fixed)": f"{a1:.{dec}f}",
                    "a2 (fixed)": f"{a2:.{dec}f}",
                    "Minor / Mod Pa (kW/m²)": round(bound_1, 3),
                    "Mod / Large Pa (kW/m²)": round(bound_2, 3),
                    "Predicted Class": pred_class,
                },
                {
                    "Model": other_name,
                    "Formula": other_prof["formula_label"],
                    "a1 (fixed)": f"{other_a1:.{other_dec}f}",
                    "a2 (fixed)": f"{other_a2:.{other_dec}f}",
                    "Minor / Mod Pa (kW/m²)": round(other_b1, 3),
                    "Mod / Large Pa (kW/m²)": round(other_b2, 3),
                    "Predicted Class": other_cls,
                },
            ]
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    gr_min = max(g_r * 0.25, 1e-4)
    gr_max = max(g_r * 1.75, gr_min * 4.0)
    gr_grid = np.linspace(gr_min, gr_max, 200)
    y1 = a1 * (gr_grid ** exponent)
    y2 = a2 * (gr_grid ** exponent)

    ax.plot(gr_grid, y1, label=f"{selected_model} Minor/Mod (a1 = {a1:.{dec}f})", color="#2b8a3e")
    ax.plot(gr_grid, y2, label=f"{selected_model} Mod/Large (a2 = {a2:.{dec}f})", color="#c92a2a")
    ax.fill_between(gr_grid, 0, y1, color="#d3f9d8", alpha=0.45)
    ax.fill_between(gr_grid, y1, y2, color="#fff3bf", alpha=0.45)

    if compare_both:
        ax.plot(
            gr_grid,
            other_a1 * (gr_grid ** other_exp),
            linestyle="--",
            color="#0b7285",
            alpha=0.8,
            label=f"{other_name} a1 = {other_a1:.{other_dec}f}",
        )
        ax.plot(
            gr_grid,
            other_a2 * (gr_grid ** other_exp),
            linestyle="--",
            color="#862e9c",
            alpha=0.8,
            label=f"{other_name} a2 = {other_a2:.{other_dec}f}",
        )

    ax.scatter([g_r], [pa], color="#1864ab", s=80, zorder=5, label=f"Input ({pred_class})")
    ax.axvline(g_r, color="#1864ab", linestyle=":", linewidth=1.0, alpha=0.6)
    ax.axhline(pa, color="#1864ab", linestyle=":", linewidth=1.0, alpha=0.6)

    gr_label = (
        f"|G_R| = {g_r:,.4g} ({gr_unit_tag}; signed {raw_gr:,.4g})"
        if (raw_gr < 0 and use_abs_gr)
        else f"G_R = {g_r:,.4g} ({gr_unit_tag})"
    )
    if use_direct_gr:
        callout_lines = [
            f"Direct G_R = {raw_gr:,.4g} ({gr_unit_tag})",
            f"Plotted {gr_label}",
            f"Pa = {pa:,.4g} kW/m²",
            f"Class: {pred_class}",
        ]
    else:
        callout_lines = [
            f"Kb = {kb:g} (-), Kd = {kd:g} (-)",
            f"Edoa = {edoa:g} (-), Jo = {jo_mm:g} mm",
            f"Pa = {pa:g} kW/m²",
            gr_label,
            f"Class: {pred_class}",
        ]

    ax.annotate(
        "\n".join(callout_lines),
        xy=(g_r, pa),
        xytext=(14, 14),
        textcoords="offset points",
        fontsize=8,
        color="#102a43",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#1864ab", alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#1864ab", lw=1.0),
        zorder=6,
    )

    top_y = max(float(y2.max()), pa * 1.28, 1.0)
    ax.set_xlim(gr_min, gr_max)
    ax.set_ylim(0, top_y)
    ax.set_xlabel(
        f"|G_R| ({gr_unit_tag})" if (raw_gr < 0 and use_abs_gr) else f"G_R ({gr_unit_tag})"
    )
    ax.set_ylabel("Pa (kW/m²)")
    ax.set_title(f"Power-Law Erosion Class Boundaries — {selected_model}")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.35)
    st.pyplot(fig)
    plt.close(fig)

st.divider()
st.subheader("Batch Classification with Fixed Models (CSV)")
uploaded_file = st.file_uploader(
    "Upload spillway dataset CSV (for example spillway_V.csv)",
    type=["csv"],
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.write(f"Loaded **{len(df)}** rows and **{len(df.columns)}** columns.")
    st.dataframe(df.head(10), use_container_width=True)

    cols = list(df.columns)
    c_pa = st.selectbox(
        "Pa column (kW/m²)",
        cols,
        index=cols.index("Pa") if "Pa" in cols else 0,
    )
    c_gr = st.selectbox(
        f"G_R column ({gr_unit_tag})",
        cols,
        index=cols.index("G_R") if "G_R" in cols else min(1, len(cols) - 1),
    )
    class_options = ["(None)"] + cols
    default_cls_idx = 0
    for candidate in ("Class", "Erosion_Class", "Erosion"):
        if candidate in cols:
            default_cls_idx = class_options.index(candidate)
            break
    c_cls = st.selectbox("Optional observed class column", class_options, index=default_cls_idx)

    work = df[[c_pa, c_gr]].copy()
    work[c_pa] = pd.to_numeric(work[c_pa], errors="coerce")
    work[c_gr] = pd.to_numeric(work[c_gr], errors="coerce")
    if use_abs_gr:
        work[c_gr] = work[c_gr].abs()
    valid_mask = work[c_pa].notna() & work[c_gr].notna() & (work[c_gr] > 0)
    clean = df.loc[valid_mask].copy()

    if clean.empty:
        st.warning("No valid numeric rows with positive G_R were found in the selected columns.")
    else:
        if c_cls != "(None)":
            st.markdown("#### Uploaded Dataset Class Medians (Read-Only Reference)")
            fit_df = clean.copy()
            if use_abs_gr:
                fit_df[c_gr] = work.loc[valid_mask, c_gr]
            per_class = summarize_dataset_ratios(fit_df, c_pa, c_gr, c_cls, exponent)
            summary_rows = []
            for cls_name, stats in per_class.items():
                summary_rows.append(
                    {
                        "Class": cls_name,
                        "Rows": stats["count"],
                        "First code model (med ratio, 2 dec)": f"{stats['s1']:.2f}",
                        "Second code best model (pointwise med, 3 dec)": f"{stats['s2']:.3f}",
                    }
                )
            if summary_rows:
                st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

        pa_vals = work.loc[valid_mask, c_pa]
        gr_vals = work.loc[valid_mask, c_gr]
        scale_vals = gr_vals ** exponent
        clean["ratio_Pa_over_GR_exp"] = pa_vals / scale_vals
        clean["Predicted_Class"] = np.where(
            pa_vals < a1 * scale_vals,
            "Minor",
            np.where(pa_vals < a2 * scale_vals, "Moderate", "Large"),
        )

        st.dataframe(clean.head(25), use_container_width=True)
        csv_bytes = clean.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download classified CSV",
            data=csv_bytes,
            file_name="spillway_classified.csv",
            mime="text/csv",
        )
