from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Sleep Health & Lifestyle Analytics",
    page_icon="🌙",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    div[data-testid="stMetric"] {
        background-color: rgba(100, 116, 139, 0.08);
        border: 1px solid rgba(100, 116, 139, 0.2);
        border-radius: 0.75rem;
        padding: 0.85rem 1rem;
    }
    div[data-testid="stMetricLabel"] p {
        font-size: 0.85rem;
        font-weight: 600;
        opacity: 0.85;
    }
    .insight-box {
        background: linear-gradient(135deg, rgba(14, 165, 233, 0.10), rgba(99, 102, 241, 0.10));
        border-left: 4px solid #0ea5e9;
        border-radius: 0.5rem;
        padding: 0.9rem 1.1rem;
        margin-top: 0.5rem;
        margin-bottom: 1rem;
    }
    .insight-box h4 {
        margin: 0 0 0.4rem 0;
        font-size: 1rem;
    }
    .insight-box ul {
        margin: 0;
        padding-left: 1.2rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

DATA_FILE = Path(__file__).parent / "Sleep_health_and_lifestyle_dataset.csv"
COLOR_SEQUENCE = px.colors.qualitative.Set2


# ---------------------------------------------------------------------------
# Data Loading & Preprocessing
# ---------------------------------------------------------------------------
def classify_bp(systolic: float, diastolic: float) -> str:
    """Classify blood pressure using standard AHA categories."""
    if pd.isna(systolic) or pd.isna(diastolic):
        return "Unknown"
    if systolic >= 140 or diastolic >= 90:
        return "Hypertension Stage 2"
    if systolic >= 130 or diastolic >= 80:
        return "Hypertension Stage 1"
    if 120 <= systolic < 130 and diastolic < 80:
        return "Elevated"
    return "Normal"


def preprocess_dataframe(raw_df: pd.DataFrame, normalize_bmi: bool = True) -> pd.DataFrame:
    df = raw_df.copy()
    df.columns = [col.strip() for col in df.columns]

    if normalize_bmi and "BMI Category" in df.columns:
        df["BMI Category"] = df["BMI Category"].replace({"Normal Weight": "Normal"})

    if "Blood Pressure" in df.columns:
        bp_split = df["Blood Pressure"].astype(str).str.split("/", expand=True)
        df["Systolic BP"] = pd.to_numeric(bp_split[0], errors="coerce")
        df["Diastolic BP"] = pd.to_numeric(bp_split[1], errors="coerce")
        df["BP Category"] = [
            classify_bp(s, d) for s, d in zip(df["Systolic BP"], df["Diastolic BP"])
        ]

    if "Age" in df.columns:
        bins = [0, 34, 44, 54, 120]
        labels = ["27–34", "35–44", "45–54", "55+"]
        df["Age Group"] = pd.cut(df["Age"], bins=bins, labels=labels, right=True).astype(str)

    return df


@st.cache_data
def load_local_data(file_path: str, normalize_bmi: bool) -> pd.DataFrame:
    df = pd.read_csv(file_path)
    return preprocess_dataframe(df, normalize_bmi=normalize_bmi)


@st.cache_data
def load_uploaded_data(file_bytes: bytes, normalize_bmi: bool) -> pd.DataFrame:
    from io import BytesIO

    df = pd.read_csv(BytesIO(file_bytes))
    return preprocess_dataframe(df, normalize_bmi=normalize_bmi)


def build_insights(filtered: pd.DataFrame) -> list[str]:
    insights: list[str] = []
    if filtered.empty:
        return insights

    if "Occupation" in filtered.columns and filtered["Occupation"].nunique() > 1:
        occ_sleep = filtered.groupby("Occupation")["Sleep Duration"].mean()
        best_occ = occ_sleep.idxmax()
        worst_occ = occ_sleep.idxmin()
        insights.append(
            f"**Sleep Duration by Occupation:** **{best_occ}** averages the most sleep "
            f"({occ_sleep[best_occ]:.2f} hrs), while **{worst_occ}** averages the least "
            f"({occ_sleep[worst_occ]:.2f} hrs)."
        )

    if {"Stress Level", "Quality of Sleep"}.issubset(filtered.columns) and len(filtered) > 2:
        corr = filtered["Stress Level"].corr(filtered["Quality of Sleep"])
        if pd.notna(corr):
            strength = "strong" if abs(corr) >= 0.7 else "moderate" if abs(corr) >= 0.4 else "weak"
            direction = "negative" if corr < 0 else "positive"
            insights.append(
                f"**Stress vs. Sleep Quality:** Shows a **{strength} {direction}** correlation "
                f"(r = {corr:.2f})."
            )

    if "BP Category" in filtered.columns:
        hypertension_pct = (
            filtered["BP Category"].isin(["Hypertension Stage 1", "Hypertension Stage 2"]).mean()
            * 100
        )
        insights.append(
            f"**Blood Pressure Snapshot:** **{hypertension_pct:.1f}%** of filtered individuals "
            "fall into Hypertension Stage 1 or Stage 2."
        )

    if "Physical Activity Level" in filtered.columns:
        active_pct = (filtered["Physical Activity Level"] >= 60).mean() * 100
        insights.append(
            f"**Physical Activity:** **{active_pct:.1f}%** report an activity level of 60 or higher."
        )

    return insights


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
st.sidebar.title("⚙️ Dashboard Controls")

uploaded_file = st.sidebar.file_uploader(
    "Upload custom CSV (optional)",
    type=["csv"],
    help="Upload a dataset matching Sleep_health_and_lifestyle_dataset.csv columns.",
)

normalize_bmi = st.sidebar.checkbox(
    "Merge 'Normal Weight' into 'Normal'",
    value=True,
    help="Combines synonymous BMI labels for cleaner grouping.",
)

if uploaded_file is not None:
    df = load_uploaded_data(uploaded_file.getvalue(), normalize_bmi=normalize_bmi)
    data_source_label = f"Uploaded file: {uploaded_file.name}"
else:
    if not DATA_FILE.exists():
        st.error(f"Dataset not found at `{DATA_FILE}`. Please upload a CSV file in the sidebar.")
        st.stop()
    df = load_local_data(str(DATA_FILE), normalize_bmi=normalize_bmi)
    data_source_label = DATA_FILE.name

st.sidebar.markdown("---")
st.sidebar.subheader("🔍 Filters")

genders = sorted(df["Gender"].dropna().unique().tolist())
selected_genders = st.sidebar.multiselect("Gender", genders, default=genders)

occupations = sorted(df["Occupation"].dropna().unique().tolist())
selected_occupations = st.sidebar.multiselect("Occupation", occupations, default=occupations)

bmi_categories = sorted(df["BMI Category"].dropna().unique().tolist())
selected_bmi = st.sidebar.multiselect("BMI Category", bmi_categories, default=bmi_categories)

bp_order = ["Normal", "Elevated", "Hypertension Stage 1", "Hypertension Stage 2", "Unknown"]
bp_present = [c for c in bp_order if c in df["BP Category"].unique()]
selected_bp = st.sidebar.multiselect("Blood Pressure Category", bp_present, default=bp_present)

min_age, max_age = int(df["Age"].min()), int(df["Age"].max())
age_range = st.sidebar.slider("Age Range", min_age, max_age, (min_age, max_age))

st.sidebar.markdown("---")
st.sidebar.caption(f"Source: `{data_source_label}`")
st.sidebar.caption(f"Total records: **{len(df):,}**")

# Apply filters
filtered_df = df[
    df["Gender"].isin(selected_genders)
    & df["Occupation"].isin(selected_occupations)
    & df["BMI Category"].isin(selected_bmi)
    & df["BP Category"].isin(selected_bp)
    & df["Age"].between(age_range[0], age_range[1])
].copy()

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🌙 Sleep Health & Lifestyle Analytics Dashboard")
st.markdown(
    "Explore patterns connecting **sleep duration**, **sleep quality**, **stress**, "
    "**physical activity**, **BMI**, and **blood pressure** across occupations and age groups."
)

if filtered_df.empty:
    st.warning("No records match the current filter selection. Please widen your filters in the sidebar.")
    st.stop()

# ---------------------------------------------------------------------------
# KPI Metrics Row
# ---------------------------------------------------------------------------
k1, k2, k3, k4, k5, k6 = st.columns(6)

pct_total = len(filtered_df) / len(df) * 100
k1.metric("Individuals", f"{len(filtered_df):,}", f"{pct_total:.0f}% of total")

avg_sleep = filtered_df["Sleep Duration"].mean()
k2.metric(
    "Avg Sleep Duration",
    f"{avg_sleep:.2f} hrs",
    f"{avg_sleep - df['Sleep Duration'].mean():+.2f} vs all",
)

avg_quality = filtered_df["Quality of Sleep"].mean()
k3.metric(
    "Avg Sleep Quality",
    f"{avg_quality:.2f} / 10",
    f"{avg_quality - df['Quality of Sleep'].mean():+.2f} vs all",
)

avg_stress = filtered_df["Stress Level"].mean()
k4.metric(
    "Avg Stress Level",
    f"{avg_stress:.2f} / 10",
    f"{avg_stress - df['Stress Level'].mean():+.2f} vs all",
    delta_color="inverse",
)

avg_activity = filtered_df["Physical Activity Level"].mean()
k5.metric(
    "Avg Physical Activity",
    f"{avg_activity:.1f}",
    f"{avg_activity - df['Physical Activity Level'].mean():+.1f} vs all",
)

avg_sys = filtered_df["Systolic BP"].mean()
avg_dia = filtered_df["Diastolic BP"].mean()
k6.metric("Avg Blood Pressure", f"{avg_sys:.0f}/{avg_dia:.0f} mmHg")

# Dynamic Insights Box
insights = build_insights(filtered_df)
if insights:
    bullet_html = "".join(f"<li>{item}</li>" for item in insights)
    # Convert simple **bold** markdown inside bullets to <strong>
    import re

    bullet_html = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", bullet_html)
    st.markdown(
        f"""
        <div class="insight-box">
            <h4>💡 Key Insights (Filtered Selection)</h4>
            <ul>{bullet_html}</ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_overview, tab_lifestyle, tab_bp, tab_data = st.tabs(
    [
        "📊 Overview & Demographics",
        "🔗 Lifestyle & Correlations",
        "❤️ Blood Pressure & Health",
        "🗂️ Data Explorer",
    ]
)

# ================= TAB 1: OVERVIEW & DEMOGRAPHICS =================
with tab_overview:
    col_a, col_b = st.columns(2)

    with col_a:
        fig_sleep_dist = px.histogram(
            filtered_df,
            x="Sleep Duration",
            color="Gender",
            nbins=20,
            barmode="overlay",
            opacity=0.72,
            marginal="box",
            title="Sleep Duration Distribution by Gender",
            color_discrete_sequence=COLOR_SEQUENCE,
        )
        fig_sleep_dist.update_layout(height=400, legend_title_text="Gender")
        st.plotly_chart(fig_sleep_dist, use_container_width=True)

    with col_b:
        occ_metric = st.selectbox(
            "Compare Occupations by:",
            ["Sleep Duration", "Quality of Sleep", "Stress Level", "Physical Activity Level", "Systolic BP"],
            index=0,
        )
        occ_summary = (
            filtered_df.groupby("Occupation", as_index=False)[occ_metric]
            .mean()
            .sort_values(occ_metric, ascending=True)
        )
        fig_occ = px.bar(
            occ_summary,
            x=occ_metric,
            y="Occupation",
            orientation="h",
            text_auto=".2f",
            title=f"Average {occ_metric} by Occupation",
            color=occ_metric,
            color_continuous_scale="Tealgrn",
        )
        fig_occ.update_layout(height=360, coloraxis_showscale=False)
        st.plotly_chart(fig_occ, use_container_width=True)

    col_c, col_d = st.columns(2)

    with col_c:
        bmi_counts = (
            filtered_df["BMI Category"]
            .value_counts()
            .reset_index()
            .rename(columns={"count": "Count"})
        )
        bmi_counts.columns = ["BMI Category", "Count"]
        fig_bmi = px.pie(
            bmi_counts,
            names="BMI Category",
            values="Count",
            hole=0.45,
            title="BMI Category Distribution",
            color_discrete_sequence=COLOR_SEQUENCE,
        )
        fig_bmi.update_traces(textposition="inside", textinfo="percent+label")
        fig_bmi.update_layout(height=380)
        st.plotly_chart(fig_bmi, use_container_width=True)

    with col_d:
        fig_stress_box = px.box(
            filtered_df,
            x="Quality of Sleep",
            y="Stress Level",
            color="Gender",
            title="Stress Level Distribution by Sleep Quality Score",
            color_discrete_sequence=COLOR_SEQUENCE,
        )
        fig_stress_box.update_layout(height=380)
        st.plotly_chart(fig_stress_box, use_container_width=True)

# ================= TAB 2: LIFESTYLE & CORRELATIONS =================
with tab_lifestyle:
    numeric_cols = [
        "Age",
        "Sleep Duration",
        "Quality of Sleep",
        "Physical Activity Level",
        "Stress Level",
        "Systolic BP",
        "Diastolic BP",
    ]
    numeric_cols = [c for c in numeric_cols if c in filtered_df.columns]

    col_left, col_right = st.columns([1.05, 1.15])

    with col_left:
        corr_matrix = filtered_df[numeric_cols].corr()
        fig_corr = px.imshow(
            corr_matrix,
            text_auto=".2f",
            aspect="auto",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Correlation Matrix of Health & Sleep Metrics",
        )
        fig_corr.update_layout(height=470)
        st.plotly_chart(fig_corr, use_container_width=True)

    with col_right:
        sc1, sc2, sc3 = st.columns(3)
        x_var = sc1.selectbox("X-axis", numeric_cols, index=numeric_cols.index("Stress Level"))
        y_var = sc2.selectbox("Y-axis", numeric_cols, index=numeric_cols.index("Sleep Duration"))
        color_var = sc3.selectbox(
            "Color by",
            ["BMI Category", "Gender", "Occupation", "BP Category", "Age Group"],
            index=0,
        )
        show_trend = st.checkbox("Show linear trendline (Pearson r)", value=True)

        fig_scatter = px.scatter(
            filtered_df,
            x=x_var,
            y=y_var,
            color=color_var,
            hover_data=["Person ID", "Age", "Occupation", "Blood Pressure"],
            title=f"{y_var} vs. {x_var}",
            color_discrete_sequence=COLOR_SEQUENCE,
            opacity=0.82,
        )
        if show_trend and len(filtered_df) > 2:
            valid = filtered_df[[x_var, y_var]].dropna()
            if valid[x_var].nunique() > 1:
                slope, intercept = np.polyfit(valid[x_var], valid[y_var], 1)
                x_line = np.linspace(valid[x_var].min(), valid[x_var].max(), 100)
                y_line = slope * x_line + intercept
                r_val = valid[x_var].corr(valid[y_var])
                fig_scatter.add_trace(
                    go.Scatter(
                        x=x_line,
                        y=y_line,
                        mode="lines",
                        name=f"Trend (r={r_val:.2f})",
                        line=dict(color="#334155", dash="dash", width=2),
                    )
                )
        fig_scatter.update_layout(height=390)
        st.plotly_chart(fig_scatter, use_container_width=True)

    st.subheader("Trends Across Age Groups")
    age_order = ["27–34", "35–44", "45–54", "55+"]
    age_summary = (
        filtered_df.groupby("Age Group", as_index=False)[
            ["Sleep Duration", "Quality of Sleep", "Stress Level", "Physical Activity Level"]
        ]
        .mean()
    )
    age_summary["Age Group"] = pd.Categorical(age_summary["Age Group"], categories=age_order, ordered=True)
    age_summary = age_summary.sort_values("Age Group")

    age_melted = age_summary.melt(
        id_vars="Age Group",
        value_vars=["Sleep Duration", "Quality of Sleep", "Stress Level"],
        var_name="Metric",
        value_name="Average Value",
    )
    fig_age = px.bar(
        age_melted,
        x="Age Group",
        y="Average Value",
        color="Metric",
        barmode="group",
        text_auto=".2f",
        title="Average Sleep Duration, Quality & Stress by Age Group",
        color_discrete_sequence=COLOR_SEQUENCE,
    )
    fig_age.update_layout(height=380)
    st.plotly_chart(fig_age, use_container_width=True)

# ================= TAB 3: BLOOD PRESSURE & HEALTH =================
with tab_bp:
    bp_c1, bp_c2 = st.columns(2)

    with bp_c1:
        bp_color = st.selectbox(
            "Color BP scatter by:",
            ["BP Category", "BMI Category", "Gender", "Occupation"],
            index=0,
        )
        fig_bp_scatter = px.scatter(
            filtered_df,
            x="Systolic BP",
            y="Diastolic BP",
            color=bp_color,
            size="Age",
            hover_data=["Person ID", "Occupation", "Sleep Duration", "Quality of Sleep", "Stress Level"],
            title="Systolic vs. Diastolic Blood Pressure (bubble size = Age)",
            color_discrete_sequence=COLOR_SEQUENCE,
            opacity=0.82,
        )
        fig_bp_scatter.update_layout(height=400)
        st.plotly_chart(fig_bp_scatter, use_container_width=True)

    with bp_c2:
        group_by_dim = st.selectbox("Break down BP Categories by:", ["BMI Category", "Occupation", "Gender"], index=0)
        bp_grouped = (
            filtered_df.groupby([group_by_dim, "BP Category"])
            .size()
            .reset_index(name="Count")
        )
        fig_bp_bar = px.bar(
            bp_grouped,
            x=group_by_dim,
            y="Count",
            color="BP Category",
            barmode="stack",
            title=f"Blood Pressure Categories by {group_by_dim}",
            category_orders={"BP Category": bp_order},
            color_discrete_sequence=px.colors.qualitative.Safe,
        )
        fig_bp_bar.update_layout(height=400, xaxis_tickangle=-25)
        st.plotly_chart(fig_bp_bar, use_container_width=True)

    bp_sleep = (
        filtered_df.groupby("BP Category", as_index=False)[
            ["Sleep Duration", "Quality of Sleep", "Stress Level", "Physical Activity Level"]
        ]
        .mean()
    )
    bp_sleep["BP Category"] = pd.Categorical(bp_sleep["BP Category"], categories=bp_order, ordered=True)
    bp_sleep = bp_sleep.sort_values("BP Category")
    fig_bp_compare = px.bar(
        bp_sleep.melt(
            id_vars="BP Category",
            value_vars=["Sleep Duration", "Quality of Sleep", "Stress Level"],
            var_name="Metric",
            value_name="Average",
        ),
        x="BP Category",
        y="Average",
        color="Metric",
        barmode="group",
        text_auto=".2f",
        title="Average Sleep & Stress Metrics by Blood Pressure Category",
        color_discrete_sequence=COLOR_SEQUENCE,
    )
    fig_bp_compare.update_layout(height=360)
    st.plotly_chart(fig_bp_compare, use_container_width=True)

# ================= TAB 4: DATA EXPLORER =================
with tab_data:
    st.subheader("Filtered Dataset")

    search_text = st.text_input("Search table (Occupation, Gender, BMI, BP Category, etc.)", "")
    display_df = filtered_df.copy()
    if search_text.strip():
        mask = display_df.astype(str).apply(
            lambda col: col.str.contains(search_text.strip(), case=False, na=False)
        ).any(axis=1)
        display_df = display_df[mask]

    st.dataframe(display_df, use_container_width=True, height=380)

    dl_col, info_col = st.columns([1, 2])
    with dl_col:
        csv_bytes = display_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Filtered Data as CSV",
            data=csv_bytes,
            file_name="filtered_sleep_health_data.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with info_col:
        missing_count = int(display_df.isna().sum().sum())
        dup_count = int(display_df.duplicated().sum())
        st.info(
            f"Showing **{len(display_df):,}** rows × **{display_df.shape[1]}** columns "
            f"| Missing cells: **{missing_count}** | Duplicate rows: **{dup_count}**"
        )

    with st.expander("📈 Summary Statistics (Numeric Columns)"):
        st.dataframe(display_df.describe().T.round(2), use_container_width=True)
