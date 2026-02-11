#  Multilabel Industrial Fault Classification (Machine Learning)

##  Overview
This project implements a multilabel machine learning system to detect multiple types of surface defects in steel plates using classical ML models.

Each steel plate sample may contain multiple defect labels simultaneously, making this a multilabel classification problem.

---

##  Problem Type
- Multilabel Classification
- Classical Machine Learning (No Deep Learning)
- One-vs-Rest (OvR) Strategy

---

##  Dataset
- Public industrial fault dataset (Kaggle)
- Files used:
  - `train.csv`
  - `test.csv`
- Each sample may contain multiple defect labels

###  Target Labels
- Pastry
- Z_Scratch
- K_Scatch
- Stains
- Dirtiness
- Bumps
- Other_Faults

---

##  Models Used
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Naive Bayes (GaussianNB)
- Decision Tree
- One-vs-Rest strategy for multilabel learning

All models are wrapped using `OneVsRestClassifier` and trained after applying `StandardScaler` for feature scaling.

---

##  Evaluation Metrics
Models are evaluated using macro-averaged metrics:

- Accuracy
- Precision (Macro)
- Recall (Macro)
- F1-Score (Macro)

---

##  Model Selection
The best-performing model is selected based on the highest **Macro F1-score** on validation data.

---

##  Project Structure
```
multilabel-industrial-fault-classification/
│
├── data/
│   ├── train.csv
│   └── test.csv
│
├── main.py
├── fault_predictions.csv
└── README.md
```

---

## 🚀 How to Run

###  Install Dependencies
```
pip install pandas numpy scikit-learn
```

###  Place dataset inside `data/` folder

###  Run the script
```
python main.py
```

###  Output
The predictions file will be generated as:
```
fault_predictions.csv
```

---

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn

---

##  Output
- Prints model performance summary
- Displays best-performing model
- Saves multilabel predictions for test dataset
