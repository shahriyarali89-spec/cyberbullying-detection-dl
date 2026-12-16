import pickle
import numpy as np

from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


MAX_LEN = 50

class_names = [
    "age",
    "ethnicity",
    "gender",
    "not_cyberbullying",
    "other_cyberbullying",
    "religion"
]


# Load trained model
model = load_model("Lstm_model.h5")


# Load tokenizer
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)


app = FastAPI(
    title="Cyberbullying Detection API",
    description="6-class cyberbullying detection using a regularized LSTM model",
    version="1.0.0"
)


# Static files
app.mount(
    "/static",
    StaticFiles(directory="static"),
    name="static"
)


# Templates
templates = Jinja2Templates(
    directory="templates"
)


class TweetRequest(BaseModel):
    tweet: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="Tweet text to classify"
    )


# Homepage
@app.get("/")
def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )


# Prediction API
@app.post("/predict")
def predict(request: TweetRequest):

    tweet = request.tweet.strip()

    if not tweet:
        raise HTTPException(
            status_code=400,
            detail="Tweet cannot be empty."
        )

    sequence = tokenizer.texts_to_sequences([tweet])

    padded = pad_sequences(
        sequence,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post"
    )

    prediction = model.predict(
        padded,
        verbose=0
    )[0]

    predicted_index = int(np.argmax(prediction))

    predicted_label = class_names[predicted_index]

    confidence = float(
        prediction[predicted_index]
    )

    probabilities = {
        class_names[i]: round(
            float(prediction[i]) * 100,
            2
        )
        for i in range(len(class_names))
    }

    return {
        "tweet": tweet,
        "prediction": predicted_label,
        "confidence": round(
            confidence * 100,
            2
        ),
        "probabilities": probabilities
    }
