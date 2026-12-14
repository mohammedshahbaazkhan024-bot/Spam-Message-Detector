# 🤖 AI Spam Message Detector

An NLP-based Machine Learning application that automatically detects whether an SMS message is **Spam** or **Ham (Legitimate)** using TF-IDF vectorization and Logistic Regression.

The application provides an interactive interface built with Streamlit, allowing users to enter messages and receive real-time predictions with probability scores.

## 📌 Project Overview

Spam messages are commonly used for fraudulent activities, unwanted advertisements, and phishing attempts.

This project uses Natural Language Processing (NLP) and Machine Learning to classify SMS messages into two categories:

- **Spam:** Unwanted or suspicious messages.
- **Ham:** Genuine or legitimate messages.

## 🚀 Features

- Real-time spam message detection.
- Interactive Streamlit web interface.
- Text preprocessing and TF-IDF vectorization.
- Logistic Regression classification model.
- Prediction probability scores.
- Dataset statistics dashboard.
- Model evaluation and performance metrics.
- Confusion matrix visualization.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning |
| NLP | Text processing |
| TF-IDF | Text feature extraction |
| Logistic Regression | Classification |
| Streamlit | Web application |
| Joblib | Model serialization |
| Matplotlib / Seaborn | Data visualization |

## 📂 Dataset

**UCI SMS Spam Collection Dataset**

- Total original messages: 5,574
- Spam messages: Unwanted messages
- Ham messages: Legitimate messages
- Data type: English SMS messages

Dataset source:

https://archive.ics.uci.edu/dataset/228/sms+spam+collection

## 🧠 Machine Learning Workflow

1. Load the SMS Spam Collection dataset.
2. Perform data cleaning and preprocessing.
3. Convert text messages into numerical features using TF-IDF.
4. Split the dataset into training and testing sets.
5. Train a Logistic Regression classifier.
6. Evaluate the model using classification metrics.
7. Save the trained model using Joblib.
8. Deploy the model using Streamlit.

### Model Architecture

**TF-IDF Vectorization → Logistic Regression → Spam / Ham Prediction**

## 📊 Evaluation Metrics

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

## 📁 Project Structure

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

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/mohammedshahbaazkhan024-bot/spam-message-detector.git
```

### 2. Navigate to the Project Directory

```bash
cd spam-message-detector
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

## ▶️ Run the Project

### Train the Machine Learning Model

```bash
python train_model.py
```

### Launch the Streamlit Application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal to access the application.

## 🔍 Example Predictions

| Input Message | Expected Classification |
|---|---|
| Congratulations! You won a free prize. | Spam |
| Hey, are we meeting today? | Ham |
| Claim your free reward now! | Spam |
| I'll call you when I reach home. | Ham |

*These are illustrative examples, not measured model outputs.*

## ⚠️ Limitations

- The model is trained on an English SMS dataset.
- It may not identify every type of spam message.
- Performance may vary on messages outside the training dataset.
- Predictions are not a guarantee that a message is safe.

## 🔮 Future Improvements

- Support for multiple languages.
- Improve detection of phishing messages.
- Experiment with advanced NLP models.
- Deploy the application online.
- Improve model performance using larger datasets.

## 👨‍💻 Author

**Mohammed Shahbaaz Khan**

B.Tech 3rd Year | KITSW

**Area of Interest:** Artificial Intelligence and Machine Learning

---

⭐ If you find this project useful, consider giving the repository a star!