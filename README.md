# 🏠 California Housing Price Prediction

A Machine Learning web application that predicts historical housing values in California using location, population, income, and housing data.

## 🚀 Live Website

**Try the project directly:**

https://california-housing-price-prediction-aec4.onrender.com/

No installation is required to use the live website.

## 📊 Model Performance

| Metric | Result |
|---|---:|
| Dataset Size | 20,640 records |
| Model | LightGBM Ensemble |
| R² Score | 0.8715 |
| Test Error (MAPE) | 12.68% |
| Cross-Validation Error (MAPE) | 12.26% |

## 🛠️ Technologies Used

- Python
- NumPy & Pandas
- Scikit-learn
- LightGBM
- Joblib
- HTML, CSS & JavaScript
- Git & GitHub
- Render

## 📥 How to Download

### Option 1: Download ZIP

1. Click the green **Code** button on this repository.
2. Click **Download ZIP**.
3. Extract the downloaded ZIP file.
4. Open the project folder in VS Code.

### Option 2: Clone Repository

Open your terminal and run:

```
git clone https://github.com/vedantargade220808-art/california-housing-price-prediction.git
```

```
cd california-housing-price-prediction
```

## ⚙️ How to Run Locally

### Step 1: Install Dependencies

```
pip install -r requirements.txt
```

### Step 2: Download Dataset

```
python model/fetch_data.py
```

### Step 3: Train the Model

```
python model/step_03_train_model.py
```

### Step 4: Start the Website

```
python web/server.py --port 8000
```

### Step 5: Open in Browser

```
http://localhost:8000
```

## ✨ Project Features

- Data Cleaning and Preprocessing
- Feature Engineering
- Hyperparameter Tuning
- Cross-Validation
- Ensemble Learning
- Real-time Model Prediction
- Responsive Web Design
- Cloud Deployment

## 📁 Project Structure

```
california-housing-price-prediction/
├── data/
├── model/
├── web/
│   ├── assets/
│   ├── index.html
│   ├── styles.css
│   ├── app.js
│   └── server.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 📝 Important Note

This project uses the 1990 California Housing dataset. Predictions represent historical housing values, not current market prices.

The live website is hosted on Render's free tier, so the first request may take longer.

## 👨‍💻 Developer

**Vedant**

[GitHub Profile](https://github.com/vedantargade220808-art)
