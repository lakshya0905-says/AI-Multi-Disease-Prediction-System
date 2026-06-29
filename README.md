# 🏥 AI-Powered Multi-Disease Prediction System (MDPS)

An end-to-end Machine Learning web application that predicts the risk of **Diabetes**, **Heart Disease**, **Liver Disease**, and **Kidney Disease** simultaneously — with SHAP explainability, downloadable PDF health reports, and a doctor appointment booking interface.

---

## ✨ Features

| Feature | Details |
|---------|---------|
| 🩺 Multi-disease prediction | Diabetes · Heart · Liver · Kidney |
| 🔍 SHAP explainability | Visual + plain-English feature impact |
| 📄 PDF report download | Risk scores, SHAP table, recommendations |
| 💊 Lifestyle recommendations | Tailored by disease and risk level |
| 👨‍⚕️ Doctor appointment booking | Specialist selection + form validation |
| 📊 Model performance dashboard | Confusion matrix, ROC, feature importance |
| 🧬 Lifestyle habit inputs | Smoking, exercise, alcohol, diet captured |

---

## 📁 Project Structure

```
mdps/
├── app.py                      # Streamlit entry point
├── requirements.txt            # Python dependencies
├── .streamlit/
│   └── config.toml             # Streamlit deployment config
│
├── pages/
│   ├── Home.py                 # Landing page
│   ├── Disease_Prediction.py   # Main prediction form + PDF download
│   ├── Model_Performance.py    # EDA & model evaluation plots
│   ├── Doctor_Appointment.py   # Appointment booking
│   └── About.py                # Project overview & tech stack
│
├── utils/
│   ├── predict.py              # Pipeline loader & inference
│   ├── preprocessing.py        # Dataset loaders & sklearn pipelines
│   ├── train.py                # Model training & comparison
│   ├── shap_utils.py           # SHAP computation & plotting
│   └── pdf_report.py           # PDF health summary generator ← NEW
│
├── models/                     # Trained .pkl pipelines (pre-built)
│   ├── diabetes.pkl
│   ├── heart.pkl
│   ├── liver.pkl
│   └── kidney.pkl
│
├── datasets/                   # Raw CSVs from UCI / Kaggle
│   ├── diabetes.csv
│   ├── heart.csv
│   ├── liver.csv
│   └── kidney.csv
│
├── outputs/                    # Pre-generated EDA & evaluation plots
│   └── *.png
│
├── notebooks/
│   └── complete_eda.ipynb      # Full exploratory data analysis
│
├── run_training.py             # Retrain all models from scratch
└── build_notebook.py           # Regenerate EDA notebook
```

---

## 🚀 Quick Start

### 1. Prerequisites

- Python **3.9 – 3.12**
- `pip` (or `conda`)

### 2. Clone / unzip the project

```bash
unzip mdps.zip
cd mdps
```

### 3. Create a virtual environment (recommended)

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the app

```bash
streamlit run app.py
```

The app opens automatically at **http://localhost:8501**

---

## 🔄 Retrain Models (optional)

Pre-trained `.pkl` models are included. To retrain from scratch using the bundled datasets:

```bash
python run_training.py
```

This will:
- Load and clean all four datasets
- Compare 7 ML algorithms per disease
- Tune hyperparameters with GridSearchCV
- Save the best pipeline to `models/<disease>.pkl`
- Generate EDA and evaluation plots in `outputs/`

> ⏱ Approximate training time: 5–15 minutes depending on hardware.

---

## 📄 PDF Report Generation

After making a prediction on the **Disease Prediction** page:

1. Fill in the patient form (including optional lifestyle fields)
2. Click **🔍 Predict Risk**
3. A **📥 Download PDF Health Report** button appears below the results
4. The PDF includes:
   - Patient information & lifestyle habits
   - Risk level banner (Low / Moderate / High)
   - All input values used
   - SHAP feature impact table (top 10 features)
   - Personalised lifestyle recommendations
   - Visual risk score bar
   - Medical disclaimer

---

## 🧬 Datasets

| Disease | Dataset | Source | Rows | Features |
|---------|---------|--------|------|----------|
| Diabetes | Pima Indian Diabetes | [Kaggle / UCI NIDDK](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) | 768 | 8 |
| Heart Disease | UCI Heart Disease (multi-centre) | [UCI ML Repository](https://archive.ics.uci.edu/dataset/45/heart+disease) | ~900 | 13 |
| Liver Disease | Indian Liver Patient Dataset (ILPD) | [UCI ML Repository](https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset) | 583 | 10 |
| Kidney Disease | Chronic Kidney Disease Dataset | [UCI ML Repository](https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease) | 400 | 24 |

---

## 🧠 ML Pipeline

Each disease uses a scikit-learn `Pipeline`:

```
ColumnTransformer
├── Numeric cols  → SimpleImputer(median) → StandardScaler
└── Categorical   → SimpleImputer(mode)   → OneHotEncoder

Best Classifier (auto-selected by F1 on test set from):
  Logistic Regression · Decision Tree · Random Forest
  Gradient Boosting · SVM · KNN · Naive Bayes
```

**Model performance (approximate):**

| Disease | Accuracy | F1 Score | ROC AUC |
|---------|----------|----------|---------|
| Diabetes | ~77% | ~73% | ~0.83 |
| Heart Disease | ~88% | ~88% | ~0.94 |
| Liver Disease | ~75% | ~74% | ~0.79 |
| Kidney Disease | ~98% | ~98% | ~0.99 |

---

## 🌐 Deployment

### Streamlit Community Cloud (free)

1. Push the project to a public GitHub repository
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your repo and set **Main file path** to `app.py`
4. Click **Deploy**

> The `.streamlit/config.toml` is pre-configured for cloud deployment.

### Local network (LAN)

```bash
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

### Docker

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir -r requirements.txt
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address", "0.0.0.0"]
```

```bash
docker build -t mdps .
docker run -p 8501:8501 mdps
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | Streamlit 1.32+ |
| ML | scikit-learn, SHAP |
| Data | Pandas, NumPy |
| Visualisation | Matplotlib, Seaborn, Plotly |
| PDF generation | ReportLab |
| Serialisation | Joblib |

---

## ⚕️ Disclaimer

This system is intended for **educational and informational purposes only**.  
It does **not** constitute a medical diagnosis or clinical advice.  
Always consult a qualified healthcare professional for medical decisions.

---

## 📜 License

MIT License — free to use, modify, and distribute with attribution.

---
## live working link of the app

https://ai-multi-disease-prediction-system-hvrlf95gwophznvdqlyebd.streamlit.app/

---
