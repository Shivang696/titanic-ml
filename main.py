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