# Project 2: Data Classification Using AI

## 📌 Overview
This project is part of **DecodeLabs' AI Engineering Track**. It demonstrates the
fundamental **Supervised Learning** pipeline — teaching a machine to recognize
patterns in data and classify new, unseen samples.

## 🎯 Objective
Build a basic classification model using a small dataset, covering:
- Loading and understanding a dataset
- Splitting data into training and testing sets
- Applying a simple classification algorithm
- Evaluating model performance

## 📊 Dataset
**Iris Flower Dataset** (built into `scikit-learn`)
- 150 samples
- 4 features: sepal length, sepal width, petal length, petal width
- 3 target classes: Setosa, Versicolor, Virginica

## 🧠 Algorithm Used
**K-Nearest Neighbors (KNN)** with `k=3`

## ⚙️ Pipeline
1. **Load Data** — Load the Iris dataset and inspect its shape, features, and class balance.
2. **Split Data** — 80% training / 20% testing split (stratified, `random_state=42`).
3. **Train Model** — Fit a KNN classifier on the training set.
4. **Evaluate** — Measure accuracy, precision, recall, F1-score, and confusion matrix on the test set.
5. **Bonus** — Predict the class of a brand-new, unseen flower sample.

## 📈 Results
- **Test Accuracy:** 100%
- Precision / Recall / F1-score: 1.00 across all three classes

## 🛠️ Tech Stack
- Python 3
- scikit-learn
- pandas

## ▶️ How to Run
```bash
# 1. Clone the repository
git clone <your-repo-url>
cd project2-data-classification

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the script
python project2_classification.py
```

## 📂 File Structure
```
project2-data-classification/
├── project2_classification.py   # Main source code
├── README.md                    # Project documentation
└── requirements.txt             # Python dependencies
```

## ✍️ Author
DecodeLabs AI Engineering Intern
