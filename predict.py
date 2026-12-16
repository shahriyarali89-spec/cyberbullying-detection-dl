import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


# Configuration
MAX_LEN = 50


# Load trained model
model = load_model("Lstm_model.h5")


# Load tokenizer
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)


class_names = [
    "age",
    "ethnicity",
    "gender",
    "not_cyberbullying",
    "other_cyberbullying",
    "religion"
]


def predict_cyberbullying(tweet):

    # Convert tweet to sequence
    sequence = tokenizer.texts_to_sequences([tweet])

    # Pad sequence
    padded = pad_sequences(
        sequence,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post"
    )

    # Make prediction
    prediction = model.predict(padded, verbose=0)

    # Get predicted class
    predicted_index = np.argmax(prediction[0])

    # Get confidence
    confidence = prediction[0][predicted_index]

    predicted_label = class_names[predicted_index]

    return predicted_label, confidence


# Test
tweet = input("Enter a tweet: ")

label, confidence = predict_cyberbullying(tweet)

print("\nPrediction:", label)
print(f"Confidence: {confidence * 100:.2f}%")