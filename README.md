# Credit Card Fraud Detection
By Meet Sahu — MBA Tech (CS), NMIMS Indore

Predicts whether a credit card transaction is fraud or normal. Learning project, not a real banking system.

## Result (real run, 18 Dec 2026)
Dataset: credit card transactions, fraud is about 0.17% of data. 80/20 train-test split, stratified.

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| XGBoost (best) | 0.891 | 0.837 | 0.863 | 0.980 |
| Random Forest | 0.961 | 0.755 | 0.846 | 0.947 |
| Logistic Regression | 0.061 | 0.918 | 0.114 | 0.972 |

Best model: XGBoost. It caught 82 of 98 fraud cases in test data, with only 10 false alarms.

## Why accuracy is not used
Fraud is very rare. A model that always says "normal" gets high accuracy but catches zero fraud. Precision, recall, F1 and ROC-AUC are the correct measures.

## How it works
1. Load transaction data, split train/test keeping fraud ratio same
2. Scale features, train 3 models with class weights for imbalance
3. Compare precision/recall/F1/ROC-AUC, save best model
4. Streamlit app gives fraud risk percentage

## Run
Run CreditCardFraud_Colab.ipynb in Google Colab, download model files into this folder, then:
pip install -r requirements.txt
py -m streamlit run app.py
