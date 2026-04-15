# Spam Message Classification (Budget-Friendly, No Paid APIs)

This project builds a spam detector with a pure Python Naive Bayes implementation.

## What it does

- Pre-processes message text
- Uses token frequencies with Laplace smoothing
- Trains a Naive Bayes classifier implemented from scratch
- Evaluates performance with accuracy, confusion matrix, and classification report

## Project structure

```
spam classification/
  data/
    sample_messages.csv
  src/
    train.py
    predict.py
  requirements.txt
  README.md
```

## Setup

```powershell
cd "c:\Users\Anmol\Desktop\resu\spam classification"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The project uses Python standard library only.

## Train the model

```powershell
python src\train.py
```

Expected output includes:
- Accuracy score
- Classification report (precision, recall, f1-score)
- Confusion matrix
- Saved model path (`model/spam_nb.pkl`)

## Test a prediction

```powershell
python src\predict.py --text "Congratulations! You won a free gift card, click now"
```

Example output:
- Predicted label: `spam` or `ham`
- Class probabilities

## Use your own data

Provide a CSV with these columns:
- `label` (`ham` or `spam`)
- `text` (message content)

Run training with custom data:

```powershell
python src\train.py --data data\your_messages.csv
```

## Why this stack

- No paid APIs or tokens required.
- No large model downloads.
- Works on low-spec machines with fast setup.
