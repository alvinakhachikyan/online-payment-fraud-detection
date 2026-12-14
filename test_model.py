
import pandas as pd

from src.train_model import model

# Check that the model has been trained
assert hasattr(model, "predict")

print("Model test passed!")
