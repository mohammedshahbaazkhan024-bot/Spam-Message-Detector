
# AI Spam Message Detector

## Project Overview

An NLP-based machine learning application
that identifies whether a text message is
spam or legitimate.

## Technologies

- Python
- Pandas
- NLP
- TF-IDF
- Logistic Regression
- Scikit-learn
- Streamlit
- Joblib

## Features

- Spam and legitimate message classification
- Text input interface
- TF-IDF text vectorization
- Logistic Regression model
- Prediction probability scores
- Dataset statistics dashboard
- Model evaluation

## Dataset

UCI SMS Spam Collection Dataset.

Total original messages: 5,574.

Source:
https://archive.ics.uci.edu/dataset/228/sms+spam+collection

## Machine Learning

TF-IDF + Logistic Regression.

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

## Project Structure

```text
02-Spam-Message-Detector/
│
├── data/
│   └── SMSSpamCollection
│
├── models/
│   └── spam_detector.joblib
│
├── train_model.py
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

```bash
python -m venv .venv
```

Windows activation:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Train Model

```bash
python train_model.py
```

## Run Application

```bash
streamlit run app.py
```

## Limitations

This model was trained on an English SMS
dataset and may not detect every spam message.

Its predictions should not be treated as
a guarantee that a message is safe.

## Author

Your Name
