from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib


# Create FastAPI application
app = FastAPI(
    title="Student Performance Prediction API",
    description="API for predicting whether a student will Pass or Fail"
)


# Load trained model
model = joblib.load("model.pkl")


# ==========================================
# Input Data Structure
# ==========================================

class StudentData(BaseModel):
    attendance: float
    assignment_score: float
    midterm_score: float
    final_score: float


# ==========================================
# Prediction Endpoint
# ==========================================

@app.post("/predict")
def predict_student(data: StudentData):

    # Validate values
    if data.attendance < 0 or data.attendance > 100:
        return {
            "error": "Attendance must be between 0 and 100"
        }

    if data.assignment_score < 0 or data.assignment_score > 100:
        return {
            "error": "Assignment score must be between 0 and 100"
        }

    if data.midterm_score < 0 or data.midterm_score > 100:
        return {
            "error": "Midterm score must be between 0 and 100"
        }

    if data.final_score < 0 or data.final_score > 100:
        return {
            "error": "Final score must be between 0 and 100"
        }


    # Create input DataFrame
    input_data = pd.DataFrame(
        [
            {
                "Attendance": data.attendance,
                "Assignment Score": data.assignment_score,
                "Midterm Score": data.midterm_score
            }
        ]
    )


    # Make prediction
    prediction = model.predict(input_data)[0]


    # Get probability
    probabilities = model.predict_proba(input_data)[0]

    probability = probabilities[prediction]


    # Convert prediction to text
    if prediction == 1:
        result = "Pass"
    else:
        result = "Fail"


    return {
        "prediction": result,
        "probability": round(float(probability), 2)
    }