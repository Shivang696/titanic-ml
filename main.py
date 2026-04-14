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
# Handle missing values (just in case)
df.fillna(df.mean(numeric_only=True), inplace=True)

# Encode categorical data
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

print("\nAfter Preprocessing:")
print(df.head())
print("\nEDA Analysis:")

# Summary statistics
print(df.describe())

# Survival rate by gender
print("\nSurvival rate by Sex:")
print(df.groupby('Sex')['Survived'].mean())

# Survival rate by class
print("\nSurvival rate by Pclass:")
print(df.groupby('Pclass')['Survived'].mean())
print("\nFeature Engineering:")

# Create new feature
df['FamilySize'] = [1, 2, 1, 3, 1]

# Transform existing feature
df['Fare_per_person'] = df['Fare'] / df['FamilySize']

print(df.head())
print("\nModel Training:")

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Features and target
X = df.drop('Survived', axis=1)
y = df['Survived']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

print("Model trained successfully")
print("\nModel Evaluation:")

from sklearn.metrics import accuracy_score

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)