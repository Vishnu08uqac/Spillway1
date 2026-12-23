import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Spillway Erosion Classifier",
    layout="wide",
)

st.title("Spillway Erosion Non-ML Classifier")
st.write(
    "Estimate spillway erosion class (`Minor`, `Moderate`, or `Large`) using "
    "rock mass resistance (`G_R`) and stream power (`Pa`), or compare baseline "
    "definitions across an uploaded dataset."
)

PRESETS = {
    "Script 1 — Class-median ratios (2 decimals)": (0.15, 1.24),
    "Script 2 — Pointwise medians (3 decimals)": (0.150, 1.240),
}

with st.sidebar:
    st.header("Boundary Settings")
    preset_label = st.selectbox(
        "Boundary baseline",
        list(PRESETS.keys()) + ["Custom multipliers"],
    )
    if preset_label in PRESETS:
        default_a1, default_a2 = PRESETS[preset_label]
    else:
        default_a1, default_a2 = 0.15, 1.24

    a1 = st.number_input(
        "a1 (Minor / Moderate multiplier)",
        min_value=0.001,
        value=float(default_a1),
        step=0.005,
        format="%.3f",
    )
    a2 = st.number_input(
        "a2 (Moderate / Large multiplier)",
        min_value=0.002,
        value=float(default_a2),
        step=0.010,
        format="%.3f",
    )
    exponent = st.number_input(
        "G_R exponent",
        min_value=0.10,
        max_value=2.00,
        value=0.75,
        step=0.05,
        format="%.2f",
    )


def compute_gr(kb: float, kd: float, edoa: float, jo_mm: float) -> float:
    jo_m = max(jo_mm / 1000.0, 1e-6)
    return float((kb * kd * edoa) / jo_m)


def classify_pa(pa: float, gr: float, b1: float, b2: float, exp: float):
    scale = max(gr, 1e-9) ** exp
    pa_minor_max = b1 * scale
    pa_moderate_max = b2 * scale
    if pa < pa_minor_max:
        label = "Minor"
    elif pa < pa_moderate_max:
        label = "Moderate"
    else:
        label = "Large"
    return label, pa_minor_max, pa_moderate_max


st.subheader("Single Case Prediction")
col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    kb = st.number_input("Kb", min_value=0.01, value=10.0, step=0.5)
with col2:
    kd = st.number_input("Kd", min_value=0.01, value=2.0, step=0.1)
with col3:
    edoa = st.number_input("Edoa", min_value=0.01, value=1.0, step=0.1)
with col4:
    jo_mm = st.number_input("Jo (mm)", min_value=0.1, value=50.0, step=1.0)
with col5:
    pa = st.number_input("Pa", min_value=0.0, value=150.0, step=5.0)

if a2 <= a1:
    st.error("Set `a2` greater than `a1` so the erosion class boundaries stay ordered.")
else:
    use_direct_gr = st.checkbox("Override computed G_R with a direct value", value=False)
    if use_direct_gr:
        g_r = st.number_input("Direct G_R", min_value=0.001, value=400.0, step=10.0)
    else:
        g_r = compute_gr(kb, kd, edoa, jo_mm)

    pred_class, bound_1, bound_2 = classify_pa(pa, g_r, a1, a2, exponent)
    ratio_val = pa / (max(g_r, 1e-9) ** exponent)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Predicted Class", pred_class)
    m2.metric("G_R", f"{g_r:,.2f}")
    m3.metric("Pa / G_R^exp", f"{ratio_val:.3f}")
    m4.metric("Thresholds (Minor | Mod)", f"{bound_1:,.1f} | {bound_2:,.1f}")

    fig, ax = plt.subplots(figsize=(8, 3.8))
    gr_grid = np.linspace(max(g_r * 0.25, 1.0), max(g_r * 1.75, 10.0), 200)
    y1 = a1 * (gr_grid ** exponent)
    y2 = a2 * (gr_grid ** exponent)

    ax.plot(gr_grid, y1, label=f"Minor / Moderate (a1 = {a1:.3f})", color="#2b8a3e")
    ax.plot(gr_grid, y2, label=f"Moderate / Large (a2 = {a2:.3f})", color="#c92a2a")
    ax.fill_between(gr_grid, 0, y1, color="#d3f9d8", alpha=0.45)
    ax.fill_between(gr_grid, y1, y2, color="#fff3bf", alpha=0.45)
    ax.scatter([g_r], [pa], color="#1864ab", s=70, zorder=5, label=f"Input ({pred_class})")
    ax.set_xlabel("G_R")
    ax.set_ylabel("Pa")
    ax.set_title("Power-Law Erosion Class Boundaries")
    ax.legend(loc="upper left")
    ax.grid(True, linestyle="--", alpha=0.35)
    st.pyplot(fig)
    plt.close(fig)

st.divider()
st.subheader("Batch Classification & Baseline Comparison (CSV)")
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
        "Pa column",
        cols,
        index=cols.index("Pa") if "Pa" in cols else 0,
    )
    c_gr = st.selectbox(
        "G_R column",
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
    valid_mask = work[c_pa].notna() & work[c_gr].notna() & (work[c_gr] > 0)
    clean = df.loc[valid_mask].copy()

    if clean.empty:
        st.warning("No valid numeric rows with positive G_R were found in the selected columns.")
    else:
        pa_vals = work.loc[valid_mask, c_pa]
        gr_vals = work.loc[valid_mask, c_gr]
        scale_vals = gr_vals ** exponent
        clean["ratio_Pa_over_GR_exp"] = pa_vals / scale_vals
        clean["Predicted_Class"] = np.where(
            pa_vals < a1 * scale_vals,
            "Minor",
            np.where(pa_vals < a2 * scale_vals, "Moderate", "Large"),
        )

        if c_cls != "(None)":
            st.markdown("#### Script 1 vs Script 2 Baseline Summary by Observed Class")
            summary_rows = []
            for cls_name, grp in clean.groupby(c_cls):
                g_pa = pd.to_numeric(grp[c_pa], errors="coerce")
                g_gr = pd.to_numeric(grp[c_gr], errors="coerce")
                class_median_ratio = g_pa.median() / (g_gr.median() ** exponent)
                pointwise_median = (g_pa / (g_gr ** exponent)).median()
                summary_rows.append(
                    {
                        "Class": str(cls_name),
                        "Rows": len(grp),
                        "Script 1 (med ratio, 2 dec)": round(float(class_median_ratio), 2),
                        "Script 2 (pointwise med, 3 dec)": round(float(pointwise_median), 3),
                    }
                )
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)

        st.dataframe(clean.head(25), use_container_width=True)
        csv_bytes = clean.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download classified CSV",
            data=csv_bytes,
            file_name="spillway_classified.csv",
            mime="text/csv",
        )
