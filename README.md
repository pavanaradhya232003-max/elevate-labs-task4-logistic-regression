# Task 4: Classification with Logistic Regression

## Objective
Build and evaluate a binary classification model using **Logistic Regression** on the Breast Cancer Wisconsin dataset.

## Tools & Libraries
- Python
- Scikit-learn
- NumPy
- Matplotlib

## What Was Done
1. **Loaded Dataset:** Used `load_breast_cancer` from `sklearn.datasets` (569 samples, 30 features, binary target: Malignant vs. Benign).
2. **Preprocessing:** Split the data into 80% training and 20% testing sets, and standardized features using `StandardScaler`.
3. **Model Training:** Fitted a `LogisticRegression` classifier on the scaled training data.
4. **Evaluation:** Measured performance using a Confusion Matrix, Precision, Recall, and ROC-AUC score.
5. **Threshold Tuning & Visualization:** Tested decision thresholds (`0.3`, `0.5`, `0.7`) to observe the precision–recall tradeoff, and plotted the ROC Curve alongside the Sigmoid Function.

## Results (Default Threshold = 0.5)
- **Confusion Matrix:** `[[41, 2], [1, 70]]`
- **Precision:** `0.97`
- **Recall:** `0.99`
- **ROC-AUC:** `1.00`

### Threshold Tuning
| Threshold | Precision | Recall |
|-----------|-----------|--------|
| 0.3       | 0.97      | 1.00   |
| 0.5       | 0.97      | 0.99   |
| 0.7       | 0.99      | 0.96   |

## Output Plot
![ROC Curve and Sigmoid Function](results.png)

## How to Run
```bash
pip install scikit-learn numpy matplotlib
python logistic_regression.py