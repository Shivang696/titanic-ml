import pandas as pd

data = {
    'Age': [22, 38, 26, 35, 28],
    'Sex': ['male', 'female', 'female', 'female', 'male'],
    'Pclass': [3, 1, 3, 1, 2],
    'Fare': [7.25, 71.83, 7.92, 53.1, 13.0],
    'Survived': [0, 1, 1, 1, 0]
}

df = pd.DataFrame(data)

print(df.head())
df.info()
# Data Preprocessing
print("\nData Preprocessing (Improved):")

# Handle missing values (even if none exist)
df['Age'].fillna(df['Age'].mean(), inplace=True)
df['Fare'].fillna(df['Fare'].median(), inplace=True)

# Encode categorical
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

print(df.head())
# EDA (Improved)
print("\nEDA (Improved):")

# Basic statistics
print(df.describe())

# Check correlations
print("\nCorrelation Matrix:")
print(df.corr(numeric_only=True))

# Survival rate by Sex
print("\nSurvival rate by Sex:")
print(df.groupby('Sex')['Survived'].mean())

# Survival rate by Pclass
print("\nSurvival rate by Pclass:")
print(df.groupby('Pclass')['Survived'].mean())
# Feature Engineering (Improved)
print("\nFeature Engineering (Improved):")

# Create FamilySize properly (simulate siblings/spouse + parents/children)
df['SibSp'] = [1, 0, 1, 2, 0]
df['Parch'] = [0, 1, 0, 1, 0]
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1

# Create IsAlone feature
df['IsAlone'] = df['FamilySize'].apply(lambda x: 1 if x == 1 else 0)

# Fare per person
df['Fare_per_person'] = df['Fare'] / df['FamilySize']

print(df.head())
# Model Training (Improved)
print("\nModel Training (Improved):")

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Features & target
X = df.drop('Survived', axis=1)
y = df['Survived']

# Better split (fixed random state for consistency)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model with better params
model = LogisticRegression(max_iter=200)

model.fit(X_train, y_train)

print("Model trained successfully (improved)")
# Model Evaluation (Improved)
print("\nModel Evaluation (Improved):")

from sklearn.metrics import accuracy_score, confusion_matrix

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))