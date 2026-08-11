# Day 7 - Student Performance Prediction API

## Project Description

This project deploys a Machine Learning model as a REST API using FastAPI.

The API predicts whether a student is likely to Pass or Fail.

## Features

The trained model uses:

- Attendance
- Assignment Score
- Midterm Score

The Final Score is accepted by the API as requested by the task,
but it is not used as a model feature because it was used to create
the Pass/Fail target.

## Machine Learning Model

The project uses Logistic Regression with:

- StandardScaler
- GridSearchCV
- Hyperparameter tuning

The complete preprocessing and model are saved together using a
Scikit-learn Pipeline.

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt