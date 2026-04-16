# 🚀 Employee Performance Predictor using Data Analytics

## 📌 Overview

Employee Performance Predictor is an **AI-powered HR Analytics system** that predicts whether an employee is likely to be a **High**, **Medium**, or **Low performer**.

This project simulates a **real-world company environment** using synthetic data and demonstrates how organizations can use **machine learning + data analytics** for smarter HR decision-making.

💡 It combines:

* Data Science
* Machine Learning
* Business Understanding
* Interactive Dashboard

---

## 🎯 Problem Statement

Employee performance evaluation is often:

* manual
* biased
* delayed

HR teams struggle to:

* identify high performers early
* support low performers
* make data-driven promotion decisions

👉 This project solves that using **predictive analytics**.

---

## 💼 Business Value

This system helps organizations:

* 🔍 Identify high-performing employees
* 📉 Detect low performers early
* 📚 Plan training & upskilling
* 📈 Improve promotion decisions
* 🤝 Support manager feedback systems
* 🧠 Make HR decisions data-driven

---

## 🛠️ Tech Stack

| Category         | Tools Used                         |
| ---------------- | ---------------------------------- |
| Language         | Python                             |
| Data Handling    | Pandas, NumPy                      |
| Visualization    | Matplotlib, Seaborn                |
| Machine Learning | Scikit-learn                       |
| Models           | Logistic Regression, Random Forest |
| Backend          | Flask                              |
| Frontend         | HTML, CSS                          |
| Version Control  | Git, GitHub                        |

---

## 🏗️ Project Architecture

```text
Synthetic Data
   ↓
Data Cleaning
   ↓
Feature Engineering
   ↓
Model Training
   ↓
Model Evaluation
   ↓
Prediction
   ↓
HR Recommendations
   ↓
Dashboard Visualization
```

---

## 📁 Folder Structure

```text
Employee-Performance-Predictor/
│
├── app/
│   ├── app.py
│   ├── templates/
│   └── static/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── outputs/
│   ├── charts/
│   └── reports/
│
├── src/
│   ├── generate_data.py
│   ├── preprocess.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   ├── insights.py
│   ├── recommend.py
│   └── predict.py
│
├── images/
├── main.py
├── requirements.txt
└── README.md
```

---

## 🧪 How the Simulation Works

1. 🏢 A virtual company environment is created
2. 👨‍💼 Employee data is generated (experience, salary, training, etc.)
3. 📊 Performance score is calculated using business logic
4. ⚖️ Employees are categorized into:

   * Low
   * Medium
   * High
5. 🤖 Machine Learning model is trained
6. 🧠 Model predicts performance for new employees
7. 📊 Dashboard shows HR insights and trends

---

## ⚙️ How to Run the Project

### 🔹 Step 1: Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/employee-performance-predictor-hr-analytics.git
cd employee-performance-predictor-hr-analytics
```

---

### 🔹 Step 2: Create Virtual Environment

#### 🪟 Windows

```bash
python -m venv venv
venv\Scripts\activate
```

#### 🍎 Mac/Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

---

### 🔹 Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

---

### 🔹 Step 4: Run Full Pipeline

```bash
python main.py
```

---

### 🔹 Step 5: Run Flask App

```bash
python app/app.py
```

Open in browser:

```text
http://127.0.0.1:5000
```

---

## 📊 Model Results

* 🎯 Accuracy: **0.8292**
* 📈 Macro F1 Score: **0.83**

### Class-wise Performance

| Class  | F1 Score |
| ------ | -------- |
| High   | 0.85     |
| Medium | 0.78     |
| Low    | 0.87     |

---

## 🔍 Key Insight

👉 The **Medium performance class is hardest to predict**
because it overlaps with both High and Low performers.

👉 Balanced dataset improved **real-world reliability**
instead of fake high accuracy.

---

## 📸 Screenshots

### 🏠 Homepage

![Homepage](images/1_homepage-hero.png)

---

### 📝 Employee Input Form

![Input Form](images/2_employee-input-form.png)

---

### 📊 Prediction Result

![Prediction Result](images/3_prediction-result.png)

---

### 📈 Dashboard Overview

![Dashboard](images/4_dashboard-overview.png)

---

### 📊 Performance Charts

![Charts](images/5_dashboard-performance-charts.png)

---

### 📉 HR Insights Charts

![Insights](images/6_dashboard-insights-charts.png)

---

### 🧠 Confusion Matrix

![Confusion Matrix](images/7_model-confusion-matrix.png)

---

## 📚 Key Learnings

* Building **synthetic datasets for real-world simulation**
* Handling **class imbalance**
* Feature engineering for HR analytics
* Comparing ML models
* Building **end-to-end ML pipeline**
* Integrating ML with **Flask UI**
* Designing a **professional dashboard**

---

## 🚀 Future Improvements

* 🔗 Use real HR datasets
* 🤖 Add advanced models (XGBoost, LightGBM)
* 🧠 Add explainable AI (SHAP)
* 📉 Add employee attrition prediction
* 🌐 Deploy on cloud
* 🔐 Add login system
* ⚡ Real-time HR analytics

---

## 👩‍💻 Author

**Vaidehi Deore**

---

## ⭐ If you like this project

Give it a ⭐ on GitHub and connect on LinkedIn!
