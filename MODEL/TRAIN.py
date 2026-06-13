import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib
import os

df = pd.read_csv(r"C:\Users\asus\Documents\study\ML_CREDIT_CARD\MODEL\UCI_Credit_Card.csv")
X = df.drop(columns=['ID', 'default.payment.next.month'])
y = df['default.payment.next.month']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

pipeline_v1 = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression(random_state=42, max_iter=1000))
])
pipeline_v1.fit(X_train, y_train)

pipeline_v2 = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression(random_state=42, class_weight='balanced', max_iter=1000))
])
pipeline_v2.fit(X_train, y_train)

os.makedirs('SERVER_1/models', exist_ok=True)
os.makedirs('SERVER_2/models', exist_ok=True)

joblib.dump(pipeline_v1, 'SERVER_1/models/model_v1.joblib')
joblib.dump(pipeline_v2, 'SERVER_2/models/model_v2.joblib')

print("Модели сохранены.")