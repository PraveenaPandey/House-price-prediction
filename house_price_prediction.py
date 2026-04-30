# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
data = pd.read_csv("train.csv")

# Display first 5 rows
print("First 5 Rows of Dataset:")
print(data.head())

# Select important features
features = ['GrLivArea', 'BedroomAbvGr', 'FullBath', 'GarageCars']

X = data[features]
y = data['SalePrice']

# Handle missing values
X = X.fillna(X.mean())

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Linear Regression model
model = LinearRegression()

# Train model
model