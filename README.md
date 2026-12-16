# Cyberbullying Detection Using Deep Learning

An AI-powered web application for detecting and classifying cyberbullying-related tweet content using Natural Language Processing (NLP) and a Regularized LSTM (Long Short-Term Memory) neural network.

The trained model classifies text into six categories and returns the predicted category, confidence score, and probability distribution for all classes.

---

## Project Overview

Cyberbullying on social media platforms is an important problem because harmful, abusive, threatening, and disrespectful content can spread rapidly.

This project develops an end-to-end deep learning system that analyzes tweet text and classifies it into one of six categories:

- Age
- Ethnicity
- Gender
- Not Cyberbullying
- Other Cyberbullying
- Religion

The trained LSTM model is integrated with a FastAPI backend and an interactive HTML/CSS/JavaScript frontend.

---

## Features

- Six-class cyberbullying classification
- Regularized LSTM deep learning model
- Text tokenization and sequence padding
- Confidence score for predictions
- Probability distribution for all six classes
- FastAPI REST API
- Interactive Swagger API documentation
- Web-based frontend
- Responsive user interface
- Saved trained model for local inference
- Model information and prediction visualization

---

## Model Architecture

The final model uses a Regularized LSTM architecture:

```text
Input
  ↓
Embedding Layer
  ↓
LSTM Layer
  ↓
Dropout
  ↓
Dense Layer
  ↓
Softmax
  ↓
6 Classes
```

### Model Configuration

| Component | Configuration |
|---|---|
| Vocabulary Size | 20,000 |
| Maximum Sequence Length | 50 |
| Embedding Dimension | 128 |
| LSTM Units | 128 |
| Number of Classes | 6 |
| Output Activation | Softmax |
| Dropout | 0.5 |
| Embedding Masking | `mask_zero=True` |

Dropout is used during training for regularization and is inactive during inference.

The tokenizer converts tweet text into integer sequences. The sequences are padded or truncated to a maximum length of 50 before being passed to the model.

---

## Dataset

The project uses a labeled cyberbullying tweet dataset containing six target categories:

```text
age
ethnicity
gender
not_cyberbullying
other_cyberbullying
religion
```

The original dataset file is `cyberbullying_tweets.csv`. Dataset ownership remains with its original rights holders. Obtain the dataset from its original source and follow its attribution and redistribution terms; if redistribution is not permitted, download it separately before running the training notebook. The dataset is not required for inference.

The dataset was divided using stratified train/validation/test splitting.

Final dataset split:

| Set | Samples |
|---|---:|
| Training | 35,502 |
| Validation | 4,438 |
| Testing | 4,438 |
| Total | 44,378 |

The splits were created with stratification so that the class distribution was preserved across the datasets.

Overlap checks between the training, validation, and test sets produced zero detected overlap.

---

## Model Performance

The final model was evaluated on the held-out test set containing 4,438 samples.

| Metric | Score |
|---|---:|
| Test Accuracy | **86.57%** |
| Macro F1 Score | **85.10%** |
| Weighted F1 Score | **86.38%** |

### Classification Report

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Age | 0.9526 | 0.9788 | 0.9655 | 800 |
| Ethnicity | 0.9661 | 0.9673 | 0.9667 | 795 |
| Gender | 0.9000 | 0.8571 | 0.8780 | 777 |
| Not Cyberbullying | 0.7010 | 0.5723 | 0.6301 | 643 |
| Other Cyberbullying | 0.6662 | 0.7772 | 0.7175 | 624 |
| Religion | 0.9323 | 0.9650 | 0.9483 | 799 |

The model performs particularly well on the Age, Ethnicity, and Religion classes.

The more difficult distinction is between `not_cyberbullying` and `other_cyberbullying`, which is expected because those categories can contain semantically similar text.

---

## System Architecture

```text
                         USER
                           │
                           ▼
                 ┌──────────────────┐
                 │   Web Frontend   │
                 │   HTML/CSS/JS    │
                 └────────┬─────────┘
                          │
                     POST /predict
                          │
                          ▼
                 ┌──────────────────┐
                 │     FastAPI      │
                 │     Backend      │
                 └────────┬─────────┘
                          │
                          ▼
                 ┌──────────────────┐
                 │     Tokenizer    │
                 │   tokenizer.pkl  │
                 └────────┬─────────┘
                          │
                          ▼
                 ┌──────────────────┐
                 │ Regularized LSTM │
                 │   Lstm_model.h5  │
                 └────────┬─────────┘
                          │
                          ▼
                 ┌──────────────────┐
                 │ 6-Class Output   │
                 │   Probabilities  │
                 └────────┬─────────┘
                          │
                          ▼
                 ┌──────────────────┐
                 │ JSON API Response│
                 └────────┬─────────┘
                          │
                          ▼
                 Results on Frontend
```

---

## Prediction Pipeline

```text
Raw Tweet
   ↓
Text Tokenization
   ↓
Integer Sequence
   ↓
Sequence Padding
   ↓
Embedding
   ↓
LSTM
   ↓
Dense + Softmax
   ↓
Six Class Probabilities
   ↓
Predicted Category
```

---

## Project Structure

```text
Cyberbullying-Detection-DL/
│
├── Lstm_model.h5
├── tokenizer.pkl
├── cyberbullying_tweets.csv
├── train.ipynb
├── main.py
├── predict.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── templates/
│   └── index.html
│
└── static/
    ├── style.css
    ├── script.js
    └── images/
        ├── hero.png
        ├── cyberbullying.jpg
        └── harmful-content.jpg
```

The `venv/` virtual environment, Python caches and notebook checkpoints are excluded using `.gitignore`. Create a new virtual environment after cloning.

---

## Technologies Used

### Machine Learning / Deep Learning

- Python
- TensorFlow
- Keras
- NumPy
- Pandas
- Scikit-learn
- h5py

### Natural Language Processing

- Text tokenization
- Integer sequence conversion
- Sequence padding
- LSTM-based text classification

### Backend

- FastAPI
- Uvicorn
- Jinja2
- Pydantic

### Frontend

- HTML5
- CSS3
- JavaScript

---

## Installation

Tested locally with Python 3.12.13 on Ubuntu.

### 1. Clone the repository

```bash
git clone https://github.com/shahriyarali89-spec/cyberbullying-detection-dl.git
cd cyberbullying-detection-dl
```

### 2. Create a virtual environment

Linux/macOS:

```bash
python3 -m venv venv
```

Windows:

```bash
python -m venv venv
```

### 3. Activate the virtual environment

Linux/macOS:

```bash
source venv/bin/activate
```

Windows Command Prompt:

```cmd
venv\Scripts\activate
```

Windows PowerShell:

```powershell
venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
python -m pip check
```

The requirements file pins the directly listed dependencies to versions tested locally. The saved model and tokenizer allow inference without retraining.

---

## Running the Application

Make sure the virtual environment is activated.

Start the FastAPI server:

```bash
uvicorn main:app --reload
```

The terminal should show:

```text
Uvicorn running on http://127.0.0.1:8000
```

Open the application in a browser:

```text
http://127.0.0.1:8000/
```

---

## Command-Line Prediction

With the virtual environment activated, run from the repository root:

```bash
python predict.py
```

Enter a tweet when prompted to obtain its predicted class and confidence.

---

## Model Training and Reproducibility

The `train.ipynb` notebook documents the model development and evaluation workflow. To inspect or rerun it, place the original dataset in the repository root, activate the virtual environment and launch:

```bash
jupyter notebook train.ipynb
```

Select the project environment as the notebook kernel. Retraining is optional and may produce different results. The application uses the supplied `Lstm_model.h5` and `tokenizer.pkl` files; load model and pickle artifacts only from trusted sources.

---

## API

### Home

```http
GET /
```

Returns the web application.

### Prediction

```http
POST /predict
```

Example request:

```json
{
    "tweet": "Your religion is stupid and people like you should be ashamed."
}
```

Example response:

```json
{
    "tweet": "Your religion is stupid and people like you should be ashamed.",
    "prediction": "religion",
    "confidence": 91.4,
    "probabilities": {
        "age": 0.58,
        "ethnicity": 0.57,
        "gender": 0.92,
        "not_cyberbullying": 6.19,
        "other_cyberbullying": 0.34,
        "religion": 91.4
    }
}
```

The probabilities in the API response are represented as percentages.

---

## Interactive API Documentation

FastAPI provides automatic interactive API documentation.

After starting the server, open:

```text
http://127.0.0.1:8000/docs
```

The `/predict` endpoint can be tested directly from the Swagger interface.

---

## Example Prediction

### Input

```text
Your religion is stupid and people like you should be ashamed.
```

### Example Output

```text
Prediction: religion
Confidence: 91.40%
```

The frontend also displays the probability distribution across all six classes.

---

## Manual Testing

The application can be tested with tweets representing different categories, including:

```text
Age-related content
Ethnicity-related content
Gender-related content
Religion-related content
Other cyberbullying
Normal / non-cyberbullying content
```

Individual predictions may occasionally be incorrect, particularly for ambiguous or context-dependent tweets. The reported test-set metrics are the primary evaluation of the trained model.

---

## Limitations

The model is trained on a specific labeled dataset and therefore performs best on text that resembles the data used during training.

Potential limitations include:

- Ambiguous language
- Sarcasm
- Very short text
- Slang and misspellings
- Unseen expressions
- Context that is not contained in the tweet itself
- Out-of-distribution text

The confidence score represents the model's predicted probability distribution and should not be interpreted as a guarantee that a prediction is correct.

---

## Future Improvements

Possible future improvements include:

- Larger and more diverse datasets
- Better handling of slang and misspellings
- Improved emoji and URL processing
- Multilingual cyberbullying detection
- Transformer-based models such as BERT
- Model explainability
- Database integration
- User authentication
- Cloud deployment
- Real-time social media monitoring
- Improved contextual understanding

---

## End-to-End Development Pipeline

```text
Dataset
   ↓
Data Cleaning / Preprocessing
   ↓
Label Encoding
   ↓
Train / Validation / Test Split
   ↓
Tokenization
   ↓
Sequence Padding
   ↓
LSTM Model
   ↓
Regularization
   ↓
Model Training
   ↓
Model Evaluation
   ↓
Saved Model
   ↓
FastAPI Backend
   ↓
Web Frontend
   ↓
Real-Time User Prediction
```

---

## Academic Project Summary

This project demonstrates an end-to-end application of Deep Learning and Natural Language Processing for cyberbullying detection.

The system combines:

- NLP preprocessing
- LSTM deep learning
- Regularization
- Multi-class classification
- Model evaluation
- FastAPI backend development
- HTML/CSS/JavaScript frontend development

The final application allows a user to submit tweet text and receive a predicted cyberbullying category together with its confidence and class probabilities.

---

## Author

**Shahriyar Ali**

GitHub: [shahriyarali89-spec](https://github.com/shahriyarali89-spec)

**Project:** Cyberbullying Detection Using Deep Learning and LSTM
