import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import xgboost as xgb
import joblib
import os

#1. Dataset Load
data_path=os.path.join("data","Crop_recommendation.csv")
if not os.path.exists(data_path):
    print(f"Error: '{data_path}' not founded ! please upload csv file on 'data' folder")
    exit()

df=pd.read_csv(data_path)
print("Dataset successfullt loaded! shape:",df.shape)
print("Columns: ",list(df.columns))

#2. Features (X) and Target (y) seperet 
X=df[['N','P','K','temperature','humidity','ph','rainfall']]
y=df['label']

#3. for XGBoost Convert the name into numerical value of Labels(crop names)
le=LabelEncoder()
y_encoded=le.fit_transform(y)

#4. Data split into Training 80% and Testing 20% 

X_train,X_test,y_train, y_test=train_test_split(
    X, y_encoded,test_size=0.2,random_state=42, stratify=y_encoded
)

#5. XGBoost Model trained
print("\nModel training....")
model=xgb.XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    random_state=42,
    eval_metric='mlogloss'
) 
model.fit(X_train, y_train)

#6. Check model accuracy
y_pred=model.predict(X_test)
acc=accuracy_score(y_test, y_pred)
print(f"\nModel Test Accuracy: {acc * 100:.2f}%")

#7. save into 'models' folder of Model and LabelEncoder
os.makedirs("models", exist_ok=True)
joblib.dump(model, os.path.join("models","crop_model.pkl"))
joblib.dump(le, os.path.join("models","crop_label_encoder.pkl"))

print("\nSaved the Model and LabelEncoder into 'models/' folder !")

#8. A Quick TEst prediction
sample = pd.DataFrame([[90,42,43,20.8,82.0,6.5,202.9]],columns=['N','P','K','temperature','humidity','ph','rainfall'])
pred_idx=model.predict(sample)[0]
pred_crop=le.inverse_transform([pred_idx])[0]
print(f"Quick test prediction (Sample Data): {pred_crop}")