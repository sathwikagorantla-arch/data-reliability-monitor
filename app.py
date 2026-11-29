import io

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import IsolationForest


st.set_page_config(
    page_title="Data Reliability Monitor",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Data Reliability Monitor")


def calculate_psi(expected, actual, bins=10):
    expected = pd.to_numeric(pd.Series(expected), errors="coerce")
    actual = pd.to_numeric(pd.Series(actual), errors="coerce")

    expected = expected.replace([np.inf, -np.inf], np.nan).dropna().to_numpy()
    actual = actual.replace([np.inf, -np.inf], np.nan).dropna().to_numpy()

    if len(expected) == 0 or len(actual) == 0:
        return np.nan

    edges = np.unique(
        np.quantile(expected, np.linspace(0, 1, bins + 1))
    )

    if len(edges) < 2:
        return 0.0

    edges = edges.astype(float)
    edges[0] = -np.inf
    edges[-1] = np.inf

    expected_counts = np.histogram(expected, bins=edges)[0]
    actual_counts = np.histogram(actual, bins=edges)[0]

    expected_percentage = expected_counts / len(expected)
    actual_percentage = actual_counts / len(actual)

    expected_percentage = np.clip(expected_percentage, 0.0001, None)
    actual_percentage = np.clip(actual_percentage, 0.0001, None)

    return float(
        np.sum(
            (actual_percentage - expected_percentage)
            * np.log(actual_percentage / expected_percentage)
        )
    )


def drift_label(score):
    if pd.isna(score):
        return "Unknown"

    if score < 0.10:
        return "Low"
    if score < 0.25:
        return "Moderate"

    return "High"


baseline_column, current_column = st.columns(2)

with baseline_column:
    baseline_file = st.file_uploader(
        "Upload baseline CSV",
        type=["csv"],
        key="baseline",
    )

with current_column:
    current_file = st.file_uploader(
        "Upload current CSV",
        type=["csv"],
        key="current",
    )

if baseline_file is None or current_file is None:
    st.info("Upload both a baseline and a current CSV to begin.")
    st.stop()

try:
    baseline = pd.read_csv(io.BytesIO(baseline_file.getvalue()))
    current = pd.read_csv(io.BytesIO(current_file.getvalue()))
except Exception as error:
    st.error(f"Could not read a CSV file: {error}")
    st.stop()

if baseline.empty or current.empty:
    st.error("Both CSV files must contain at least one row.")
    st.stop()


st.subheader("Dataset overview")

columns = st.columns(4)
columns[0].metric("Baseline rows", f"{len(baseline):,}")
columns[1].metric("Current rows", f"{len(current):,}")
columns[2].metric("Baseline columns", len(baseline.columns))
columns[3].metric("Current columns", len(current.columns))

baseline_columns = set(baseline.columns)
current_columns = set(current.columns)
shared_columns = sorted(baseline_columns & current_columns)
added_columns = sorted(current_columns - baseline_columns)
removed_columns = sorted(baseline_columns - current_columns)


st.subheader("Schema check")

left_column, right_column = st.columns(2)

left_column.write("**New columns:**")
left_column.write(added_columns if added_columns else "None")

right_column.write("**Missing columns:**")
right_column.write(removed_columns if removed_columns else "None")

type_changes = []

for column in shared_columns:
    baseline_type = str(baseline[column].dtype)
    current_type = str(current[column].dtype)

    if baseline_type != current_type:
        type_changes.append(
            {
                "Feature": column,
                "Baseline type": baseline_type,
                "Current type": current_type,
            }
        )

if type_changes:
    st.warning("Some columns have changed data types.")
    st.dataframe(pd.DataFrame(type_changes), use_container_width=True)
else:
    st.success("No data-type changes found.")


st.subheader("Missing values")

missing_rows = []

for column in shared_columns:
    baseline_missing = baseline[column].isna().mean() * 100
    current_missing = current[column].isna().mean() * 100

    missing_rows.append(
        {
            "Feature": column,
            "Baseline missing %": round(baseline_missing, 2),
            "Current missing %": round(current_missing, 2),
            "Change": round(current_missing - baseline_missing, 2),
        }
    )

missing_report = pd.DataFrame(missing_rows)

missing_report = missing_report.sort_values(
    "Change",
    ascending=False,
)

st.dataframe(missing_report, use_container_width=True)


st.subheader("Numerical feature drift")

numeric_columns = sorted(
    set(
        baseline.select_dtypes(include=np.number).columns
        & current.select_dtypes(include=np.number).columns
    )
)

drift_rows = []

for column in numeric_columns:
    score = calculate_psi(
        baseline[column],
        current[column],
    )

    drift_rows.append(
        {
            "Feature": column,
            "PSI": round(score, 4) if not pd.isna(score) else np.nan,
            "Drift level": drift_label(score),
        }
    )

drift_report = pd.DataFrame(drift_rows)

if drift_report.empty:
    st.info("No shared numerical columns were found.")
else:
    drift_report = drift_report.sort_values(
        "PSI",
        ascending=False,
    )

    st.dataframe(drift_report, use_container_width=True)

    chart_data = drift_report.dropna(subset=["PSI"]).set_index("Feature")

    if not chart_data.empty:
        st.bar_chart(chart_data["PSI"])

st.caption(
    "PSI guide: below 0.10 = low; 0.10–0.25 = moderate; "
    "above 0.25 = high."
)


st.subheader("Unusual rows")

if not numeric_columns:
    st.info("No numerical columns are available for anomaly detection.")
elif len(baseline) < 20:
    st.info("At least 20 baseline rows are required.")
else:
    baseline_features = (
        baseline[numeric_columns]
        .replace([np.inf, -np.inf], np.nan)
    )

    current_features = (
        current[numeric_columns]
        .replace([np.inf, -np.inf], np.nan)
    )

    medians = baseline_features.median().fillna(0)

    baseline_features = baseline_features.fillna(medians).fillna(0)
    current_features = current_features.fillna(medians).fillna(0)

    detector = IsolationForest(
        n_estimators=100,
        contamination="auto",
        random_state=42,
    )

    detector.fit(baseline_features)

    prediction = detector.predict(current_features)
    anomaly_mask = prediction == -1

    anomaly_count = int(anomaly_mask.sum())
    anomaly_percentage = anomaly_count / len(current) * 100

    first_column, second_column = st.columns(2)

    first_column.metric(
        "Unusual rows",
        f"{anomaly_count:,}",
    )

    second_column.metric(
        "Unusual percentage",
        f"{anomaly_percentage:.1f}%",
    )

    if anomaly_count > 0:
        st.write("Example unusual rows:")
        st.dataframe(
            current.loc[anomaly_mask].head(20),
            use_container_width=True,
        )
    else:
        st.success("No unusual rows were detected.")


st.subheader("Overall health")

high_drift_count = (
    int((drift_report["PSI"] >= 0.25).sum())
    if not drift_report.empty
    else 0
)

missing_increase_count = int(
    (missing_report["Change"] >= 10).sum()
)

schema_changed = bool(
    added_columns
    or removed_columns
    or type_changes
)

if schema_changed or high_drift_count or missing_increase_count:
    st.warning(
        "Review recommended. Schema changes, high drift, or a large "
        "missing-value increase were detected."
    )
else:
    st.success("No major reliability issues were detected.")

if not drift_report.empty:
    st.download_button(
        "Download drift report",
        data=drift_report.to_csv(index=False).encode("utf-8"),
        file_name="drift-report.csv",
        mime="text/csv",
    )