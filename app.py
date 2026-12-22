import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Spillway Erosion Non-ML Classifier",
    layout="wide",
)

CLASSES = ["Minor", "Moderate", "Large"]
COLORS = {"Minor": "#2ca02c", "Moderate": "#ff7f0e", "Large": "#d62728"}
MARKERS = {"Minor": "o", "Moderate": "s", "Large": "^"}

PRESET_COLS = [
    "Source",
    "Edoa_Transform",
    "Slope_b",
    "Boundary_Method",
    "a1",
    "a2",
    "Accuracy_%",
    "Large_Caught_%",
    "Large_as_Minor",
]

PRESET_MODELS = [
    ("Script 1 Baseline (Class-Median Ratio)", "Shift +30", 0.75, "Class-Median Ratio", 0.15, 1.24, 63.5, 66.7, 0),
    ("Script 2", "Base-10 Exp: 10^(Edoa/10)", 0.75, "Conservative Envelope", 14.041, 121.366, 68.9, 83.3, 0),
    ("Script 2", "Base-10 Exp: 10^(Edoa/10)", 0.75, "Geometric Midpoint", 11.099, 149.568, 67.6, 75.0, 0),
    ("Script 2", "Base-10 Exp: 10^(Edoa/10)", 0.55, "Geometric Midpoint", 11.057, 111.392, 64.9, 66.7, 0),
    ("Script 2", "Base-10 Exp: 10^(Edoa/10)", 0.55, "Conservative Envelope", 14.703, 63.007, 63.5, 83.3, 0),
    ("Script 2", "Base-10 Exp: 10^(Edoa/10)", 0.45, "Geometric Midpoint", 11.879, 95.388, 63.5, 66.7, 0),
    ("Script 2", "Shift +30", 0.75, "Geometric Midpoint", 0.206, 1.424, 62.2, 66.7, 0),
    ("Script 2", "Shift +45", 0.75, "Geometric Midpoint", 0.132, 0.777, 62.2, 66.7, 0),
    ("Script 2", "Base-10 Exp: 10^(Edoa/10)", 0.35, "Geometric Midpoint", 11.970, 72.729, 62.2, 66.7, 0),
    ("Script 2", "Base-10 Exp: 10^(Edoa/10)", 0.20, "Conservative Envelope", 16.845, 36.848, 60.8, 83.3, 2),
    ("Script 2", "Shift +30", 0.55, "Geometric Midpoint", 0.607, 3.420, 60.8, 66.7, 0),
    ("Script 2", "Shift +30", 0.75, "Conservative Envelope", 0.381, 1.103, 59.5, 83.3, 0),
    ("Script 2", "Base-10 Exp: 10^(Edoa/10)", 0.45, "Conservative Envelope", 15.898, 54.749, 59.5, 83.3, 0),
    ("Script 2", "Shift +45", 0.55, "Geometric Midpoint", 0.441, 2.140, 59.5, 66.7, 0),
    ("Script 2", "Base-10 Exp: 10^(Edoa/10)", 0.20, "Geometric Midpoint", 10.698, 44.006, 58.1, 83.3, 2),
    ("Script 2", "Shift +45", 0.55, "Conservative Envelope", 0.669, 1.452, 56.8, 83.3, 0),
    ("Script 2", "Shift +45", 0.75, "Conservative Envelope", 0.251, 0.638, 56.8, 83.3, 0),
    ("Script 2", "Shift +30", 0.35, "Geometric Midpoint", 1.608, 7.255, 56.8, 75.0, 0),
    ("Script 2", "Shift +30", 0.45, "Geometric Midpoint", 0.995, 5.178, 56.8, 66.7, 0),
    ("Script 2", "Shift +30", 0.23, "Geometric Midpoint", 3.050, 10.721, 55.4, 83.3, 2),
    ("Script 2", "Shift +30", 0.23, "Conservative Envelope", 5.279, 8.671, 55.4, 83.3, 2),
    ("Script 2", "Shift +30", 0.35, "Conservative Envelope", 2.857, 5.202, 55.4, 83.3, 2),
    ("Script 2", "Shift +30", 0.45, "Conservative Envelope", 1.617, 3.421, 55.4, 83.3, 0),
    ("Script 2", "Shift +30", 0.55, "Conservative Envelope", 0.895, 2.126, 55.4, 83.3, 0),
    ("Script 2", "Shift +45", 0.24, "Conservative Envelope", 4.496, 6.858, 55.4, 83.3, 2),
    ("Script 2", "Shift +45", 0.35, "Conservative Envelope", 2.354, 3.942, 55.4, 83.3, 2),
    ("Script 2", "Shift +45", 0.45, "Conservative Envelope", 1.211, 2.418, 55.4, 83.3, 0),
    ("Script 2", "Base-10 Exp: 10^(Edoa/10)", 0.35, "Conservative Envelope", 16.851, 48.937, 55.4, 83.3, 0),
    ("Script 2", "Shift +45", 0.35, "Geometric Midpoint", 1.285, 5.257, 55.4, 75.0, 0),
    ("Script 2", "Shift +45", 0.45, "Geometric Midpoint", 0.746, 3.412, 55.4, 66.7, 0),
    ("Script 2", "Shift +45", 0.24, "Geometric Midpoint", 2.520, 8.347, 54.1, 83.3, 2),
]


def parse_jo(val):
    text = str(val).strip()
    if text.startswith("<"):
        return float(text[1:]) / 2.0
    if text.startswith(">"):
        return float(text[1:])
    if "-" in text:
        low, high = text.split("-")
        return (float(low) + float(high)) / 2.0
    try:
        return float(text)
    except ValueError:
        return np.nan


def compute_f_doa(edoa, transform_name):
    if transform_name.startswith("Shift +"):
        offset = float(transform_name.split("+", 1)[1])
        return edoa + offset
    if transform_name == "Base-10 Exp: 10^(Edoa/10)":
        return 10.0 ** (edoa / 10.0)
    raise ValueError("Unknown Edoa transform: " + str(transform_name))


def classify_point(gr, pa, b, a1, a2):
    lower = a1 * (gr ** b)
    upper = a2 * (gr ** b)
    if pa < lower:
        return "Minor"
    if pa < upper:
        return "Moderate"
    return "Large"


def build_models_from_csv(uploaded_file):
    df = pd.read_csv(uploaded_file)
    df.columns = df.columns.str.strip()
    target_col = [c for c in df.columns if "Erosion" in c][0]
    df[target_col] = df[target_col].astype(str).str.strip()
    df["Jo_numeric"] = df["Jo (mm)"].apply(parse_jo)

    df_active = df[df[target_col].isin(CLASSES)].copy()
    pa_col = [c for c in df_active.columns if c.startswith("Pa")][0]
    req_cols = ["Kb", "Kd", "Edoa", "Jo_numeric", pa_col]
    df_clean = df_active.dropna(subset=req_cols).copy()
    df_clean["Jo_safe"] = df_clean["Jo_numeric"].replace(0, 0.05)
    df_clean = df_clean[
        (df_clean["Kb"] > 0) & (df_clean["Kd"] > 0) & (df_clean[pa_col] > 0)
    ].copy()

    rows = []

    min_edoa = df_clean["Edoa"].min()
    shift_const = 25.0 if min_edoa > -25 else np.ceil(abs(min_edoa) / 5.0) * 5.0 + 5.0
    s1_trans = f"Shift +{int(shift_const)}"
    gr_s1 = (df_clean["Kb"] * df_clean["Kd"] * (df_clean["Edoa"] + shift_const)) / df_clean["Jo_safe"]
    med_a = {}
    for c in CLASSES:
        mask = df_clean[target_col] == c
        med_a[c] = df_clean.loc[mask, pa_col].median() / (gr_s1[mask].median() ** 0.75)
    a1_s1 = round(float(np.sqrt(med_a["Minor"] * med_a["Moderate"])), 2)
    a2_s1 = round(float(np.sqrt(med_a["Moderate"] * med_a["Large"])), 2)
    preds_s1 = np.where(
        df_clean[pa_col] < a1_s1 * (gr_s1 ** 0.75),
        "Minor",
        np.where(df_clean[pa_col] < a2_s1 * (gr_s1 ** 0.75), "Moderate", "Large"),
    )
    actual = df_clean[target_col].values
    large_mask = actual == "Large"
    rows.append({
        "Source": "Script 1 Baseline (Class-Median Ratio)",
        "Edoa_Transform": s1_trans,
        "Slope_b": 0.75,
        "Boundary_Method": "Class-Median Ratio",
        "a1": a1_s1,
        "a2": a2_s1,
        "Accuracy_%": round(float(np.mean(preds_s1 == actual) * 100.0), 1),
        "Large_Caught_%": round(float(np.mean(preds_s1[large_mask] == "Large") * 100.0), 1),
        "Large_as_Minor": int(np.sum((actual == "Large") & (preds_s1 == "Minor"))),
    })

    for trans_name in ["Shift +30", "Shift +45", "Base-10 Exp: 10^(Edoa/10)"]:
        f_doa = compute_f_doa(df_clean["Edoa"], trans_name)
        gr_series = (df_clean["Kb"] * df_clean["Kd"] * f_doa) / df_clean["Jo_safe"]
        if (gr_series <= 0).any() or not np.isfinite(gr_series).all():
            continue

        log_x = np.log10(gr_series)
        log_y = np.log10(df_clean[pa_col])
        num, den = 0.0, 0.0
        for c in CLASSES:
            mask = df_clean[target_col] == c
            lx_c, ly_c = log_x[mask], log_y[mask]
            num += float(np.sum((lx_c - lx_c.mean()) * (ly_c - ly_c.mean())))
            den += float(np.sum((lx_c - lx_c.mean()) ** 2))
        b_within = round(num / den, 2)

        for b in sorted(set([0.35, 0.45, 0.55, b_within, 0.75])):
            a_vals = df_clean[pa_col] / (gr_series ** b)
            a_minor = a_vals[df_clean[target_col] == "Minor"]
            a_mod = a_vals[df_clean[target_col] == "Moderate"]
            a_large = a_vals[df_clean[target_col] == "Large"]

            strategies = {
                "Geometric Midpoint": (
                    round(float(np.sqrt(a_minor.median() * a_mod.median())), 3),
                    round(float(np.sqrt(a_mod.median() * a_large.median())), 3),
                ),
                "Conservative Envelope": (
                    round(float(np.percentile(a_minor, 75)), 3),
                    round(float(np.percentile(a_large, 15)), 3),
                ),
            }
            for bound_name, (a1, a2) in strategies.items():
                if a1 >= a2:
                    continue
                preds = np.where(
                    df_clean[pa_col] < a1 * (gr_series ** b),
                    "Minor",
                    np.where(df_clean[pa_col] < a2 * (gr_series ** b), "Moderate", "Large"),
                )
                rows.append({
                    "Source": "Script 2",
                    "Edoa_Transform": trans_name,
                    "Slope_b": b,
                    "Boundary_Method": bound_name,
                    "a1": a1,
                    "a2": a2,
                    "Accuracy_%": round(float(np.mean(preds == actual) * 100.0), 1),
                    "Large_Caught_%": round(float(np.mean(preds[large_mask] == "Large") * 100.0), 1),
                    "Large_as_Minor": int(np.sum((actual == "Large") & (preds == "Minor"))),
                })

    model_df = (
        pd.DataFrame(rows)
        .sort_values(by=["Accuracy_%", "Large_Caught_%"], ascending=[False, False])
        .reset_index(drop=True)
    )
    return model_df, df_clean, target_col, pa_col
    def make_label(row):
    prefix = "S1" if row["Source"].startswith("Script 1") else "S2"
    return (
        f"[{prefix}] {row['Edoa_Transform']} | b={row['Slope_b']} | "
        f"{row['Boundary_Method']} ({row['Accuracy_%']:.1f}% acc)"
    )


st.title("Spillway Erosion Non-ML Classification Explorer")
st.caption(
    "Compare Script 1 and Script 2 closed-form equations and classify a spillway site "
    "from geomechanical resistance parameters and unit stream power."
)

with st.sidebar:
    st.header("1. Dataset (Optional)")
    uploaded = st.file_uploader("Upload spillway_V.csv", type=["csv"])

    if uploaded is not None:
        models_df, df_clean, target_col, pa_col = build_models_from_csv(uploaded)
    else:
        models_df = pd.DataFrame(PRESET_MODELS, columns=PRESET_COLS)
        df_clean, target_col, pa_col = None, None, None

    models_df["Label"] = models_df.apply(make_label, axis=1)

    st.header("2. Select Model")
    default_idx = int(models_df["Accuracy_%"].idxmax())
    selected_label = st.selectbox(
        "Classification equation",
        options=models_df["Label"].tolist(),
        index=default_idx,
    )
    selected = models_df.loc[models_df["Label"] == selected_label].iloc[0]

    st.header("3. Site Parameters & Stream Power")
    kb = st.number_input("Block size index, Kb", min_value=0.001, value=10.0, step=1.0, format="%.3f")
    kd = st.number_input("Inter-block shear strength, Kd", min_value=0.001, value=1.5, step=0.1, format="%.3f")
    edoa = st.number_input("Discontinuity orientation adjustment, Edoa", value=-5.0, step=1.0, format="%.2f")
    jo_input = st.text_input("Joint opening, Jo (mm) - number or range (e.g., <1, 1-2)", value="1.0")
    pa = st.number_input("Unit stream power dissipation, Pa (kW/m2)", min_value=0.01, value=25.0, step=1.0, format="%.2f")

jo_parsed = parse_jo(jo_input)
if np.isnan(jo_parsed) or jo_parsed < 0:
    st.error("Enter a valid positive number or range (such as 0.5, <1, or 1-2) for Jo (mm).")
    st.stop()

jo_safe = 0.05 if jo_parsed == 0 else jo_parsed
f_doa_val = float(compute_f_doa(edoa, selected["Edoa_Transform"]))
if f_doa_val <= 0:
    st.error(
        f"F_doa = {f_doa_val:.3f} is non-positive for {selected['Edoa_Transform']}. "
        "Choose a larger Edoa or switch to 10^(Edoa/10)."
    )
    st.stop()

gr_val = (kb * kd * f_doa_val) / jo_safe
b = float(selected["Slope_b"])
a1 = float(selected["a1"])
a2 = float(selected["a2"])
lower_pa = a1 * (gr_val ** b)
upper_pa = a2 * (gr_val ** b)
pred_class = classify_point(gr_val, pa, b, a1, a2)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Predicted Erosion Class", pred_class)
c2.metric("Resistance Index (G_R)", f"{gr_val:.3g}")
c3.metric("Minor / Mod Threshold (kW/m2)", f"{lower_pa:.2f}")
c4.metric("Mod / Large Threshold (kW/m2)", f"{upper_pa:.2f}")

st.markdown(
    f"Active equation: Minor/Moderate: Pa = {a1} * G_R^{b} | "
    f"Moderate/Large: Pa = {a2} * G_R^{b} | "
    f"Dataset accuracy: {selected['Accuracy_%']:.1f}% | "
    f"Large caught: {selected['Large_Caught_%']:.1f}% | "
    f"Large as Minor: {int(selected['Large_as_Minor'])}"
)

fig, ax = plt.subplots(figsize=(9.5, 6.0), dpi=180)
x_candidates = [gr_val * 0.4, gr_val * 2.5]

if df_clean is not None:
    f_doa_series = compute_f_doa(df_clean["Edoa"], selected["Edoa_Transform"])
    gr_series = (df_clean["Kb"] * df_clean["Kd"] * f_doa_series) / df_clean["Jo_safe"]
    x_candidates.extend([float(gr_series.min()) * 0.7, float(gr_series.max()) * 1.4])
    for cls in CLASSES:
        mask = df_clean[target_col] == cls
        ax.scatter(
            gr_series[mask],
            df_clean.loc[mask, pa_col],
            c=COLORS[cls],
            marker=MARKERS[cls],
            s=55,
            alpha=0.82,
            edgecolors="black",
            linewidth=0.5,
            label=f"{cls} (n={int(mask.sum())})",
        )
elif selected["Edoa_Transform"] == "Base-10 Exp: 10^(Edoa/10)":
    x_candidates.extend([5e-3, 60.0])
else:
    x_candidates.extend([1.5, 1.2e4])

gr_min, gr_max = max(min(x_candidates), 1e-4), max(x_candidates)
x_vals = np.logspace(np.log10(gr_min), np.log10(gr_max), 250)
y1 = a1 * (x_vals ** b)
y2 = a2 * (x_vals ** b)

ax.plot(x_vals, y1, "k--", linewidth=1.6, label=f"Minor / Mod: Pa = {a1} * G_R^{b}")
ax.plot(x_vals, y2, "k-", linewidth=1.8, label=f"Mod / Large: Pa = {a2} * G_R^{b}")

y_bot = min(float(y1.min()) * 0.5, pa * 0.4, 0.1)
y_top = max(float(y2.max()) * 1.4, pa * 2.0, 1000.0)
if df_clean is not None:
    y_bot = min(y_bot, float(df_clean[pa_col].min()) * 0.5)
    y_top = max(y_top, float(df_clean[pa_col].max()) * 2.0)

ax.fill_between(x_vals, y_bot, y1, color=COLORS["Minor"], alpha=0.07)
ax.fill_between(x_vals, y1, y2, color=COLORS["Moderate"], alpha=0.07)
ax.fill_between(x_vals, y2, y_top, color=COLORS["Large"], alpha=0.07)

ax.scatter(
    [gr_val],
    [pa],
    c="gold",
    marker="*",
    s=320,
    edgecolors="black",
    linewidth=1.1,
    zorder=10,
    label=f"Input Case ({pred_class})",
)

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(gr_min, gr_max)
ax.set_ylim(y_bot, y_top)
ax.set_xlabel(f"Composite Geomechanical Resistance Index, G_R ({selected['Edoa_Transform']})")
ax.set_ylabel("Unit Stream Power Dissipation, Pa (kW/m2)")
ax.set_title(f"{selected['Boundary_Method']} | b = {b} | Accuracy: {selected['Accuracy_%']:.1f}%")
ax.grid(True, which="major", linestyle="-", alpha=0.4)
ax.grid(True, which="minor", linestyle=":", alpha=0.25)
ax.legend(loc="best", frameon=True, fontsize=8.5)
plt.tight_layout()
st.pyplot(fig)

with st.expander("View Full Non-ML Model Comparison Table"):
    st.dataframe(
        models_df.drop(columns=["Label"]),
        use_container_width=True,
        hide_index=True,
    )

