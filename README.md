# 📊 Data Reliability Monitor

<p align="center">
  <strong>Detect. Analyze. Prevent.</strong><br>
  A Streamlit-powered platform for monitoring dataset quality and ML data reliability.
</p>

---

## 🚀 Overview

Incoming data can quietly break machine learning pipelines. **Data Reliability Monitor** compares a baseline dataset with a current dataset to identify missing values, schema changes, numerical drift, and anomalous records.

Upload two CSV files and receive an interactive health report within seconds.

---

## ✨ Features

- ✅ Missing-value analysis
- ✅ Baseline versus current schema comparison
- 📈 Population Stability Index (PSI) calculations
- 🤖 Isolation Forest anomaly detection
- 🔍 Feature-level drift analysis
- 📊 Interactive Plotly visualizations
- 🟢 Dataset health summary
- 📥 Downloadable drift and anomaly reports
- ⚡ Fast, user-friendly Streamlit interface

---

## 🧠 How It Works

1. Upload a trusted baseline CSV.
2. Upload the current dataset.
3. Review the overall health score.
4. Explore missing values, schema changes, and PSI drift.
5. Identify anomalous records using Isolation Forest.
6. Download the generated reports.

---

## 🛠️ Tech Stack

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Plotly

---

## ▶️ Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
