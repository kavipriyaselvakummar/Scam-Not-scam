from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import pickle

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



model = pickle.load(open("model.pkl","rb"))
vectorizer = pickle.load(open("vectorizer.pkl","rb"))
@app.get("/")
def home():
    return {"message": "API is working!"}

class Message(BaseModel):
    text:str

@app.post("/predict")
def predict(msg:Message):
    text = msg.text
    text_vec = vectorizer.transform([text])

    result = model.predict(text_vec)[0]
    prob = model.predict_proba(text_vec)[0][1]

    if result == 1:
        return {"prediction":"SCAM","probability":float(prob)}
    
    else:
        return {"prediction":"SAFE","probability":float(1-prob)}