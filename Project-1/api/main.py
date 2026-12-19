
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import pandas as pd

# Create FastAPI application
app = FastAPI(
    title="Lead Scoring API",
    description="ML based customer lead classification",
    version="1.0"
)

# Load trained ML model
model = joblib.load("models/lead_classifier.pkl")


# Define input data structure
class LeadData(BaseModel):
    budget_tier: str
    service_category: str
    company_size: str
    message_length: int = Field(ge=0)
    inquiry_source: str


# Home route
@app.get("/")
def home():
    return {
        "message": "Lead Scoring API is running!"
    }


# Lead scoring endpoint
@app.post("/api/score-lead")
def score_lead(lead: LeadData):

    try:
        # Convert input into DataFrame
        input_data = pd.DataFrame([lead.model_dump()])

        # Predict lead priority
        prediction = model.predict(input_data)[0]

        # Get prediction probabilities
        probabilities = model.predict_proba(input_data)[0]

        # Find probability of predicted class
        classes = model.classes_
        index = list(classes).index(prediction)

        probability = float(probabilities[index] * 100)

        return {
            "lead_priority": str(prediction),
            "conversion_probability": round(probability, 2),
            "status": "success"
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
