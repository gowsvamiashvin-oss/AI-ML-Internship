
import numpy as np
import pandas as pd
import sklearn
import flask
import fastapi
import joblib

print("================================")
print("AI & ML ENVIRONMENT READY!")
print("================================")

print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Scikit-learn:", sklearn.__version__)
print("Flask:", flask.__version__ if hasattr(flask, "__version__") else "Installed")
print("FastAPI:", fastapi.__version__)
print("Joblib:", joblib.__version__)

print("================================")
print("All libraries installed successfully!")

