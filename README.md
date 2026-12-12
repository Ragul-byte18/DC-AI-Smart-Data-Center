⚡ SMART DATA CENTER (DC-A.I) — Powered by AETHER-DC
===================================================

**AETHER-DC** (*Adaptive Energy & Thermal Resource Engine for Data Centers*) is an interactive machine-learning prototype for predictive server overload detection, thermal and power estimation, automated workload redistribution, and 3D rack visualization.

> **Project Status:** Academic prototype using simulated 5-server cluster telemetry and a trained scikit-learn classifier.

---

🚀 Key Features
---------------

* **Predictive Overload Detection:** Uses a trained `RandomForestClassifier` (`overload_model.pkl`) trained on 6,000 synthetic telemetry snapshots (`CPU`, `RAM`, `GPU`, and `Network`) to predict per-node overload probability.
* **3D Data Center Digital Twin:** Interactive 3D Plotly server room rendering 5 color-coded server racks with live **Before Optimization** vs. **After Optimization** state toggling.
* **Adaptive Workload Redistribution & Burst Deferral:** Balances excess `CPU`, `RAM`, `GPU`, and `Network` workloads across low-risk peer servers and queues non-urgent burst jobs when cluster headroom is tight.
* **Thermal & Power Estimation:** Models per-rack temperature (°C) and power draw (Watts) across pre- and post-optimization states.
* **AETHER-DC Operations Advisor:** Generates a structured root-cause bottleneck diagnosis and projected post-migration impact for flagged racks.

---

🛠️ Tech Stack
-------------

* **Language:** Python 3.14
* **Machine Learning:** scikit-learn (`RandomForestClassifier`), pandas, NumPy, joblib
* **Frontend & 3D Visualization:** Streamlit, Plotly (`graph_objects`), custom glassmorphism & claymorphism CSS

---

📁 Project Structure
--------------------

```text
DC-A.I/
├── app.py                 (Streamlit dashboard, 3D Digital Twin & AETHER-DC advisor)
├── train_model.py         (Synthetic dataset generator & ML model training pipeline)
├── overload_model.pkl     (Serialized Random Forest model artifact)
├── server_telemetry.csv   (Generated 6,000-row training dataset)
├── requirements.txt       (Python dependencies)
├── .gitignore             (Excludes local .venv and cache files)
└── README.md              (Project documentation)