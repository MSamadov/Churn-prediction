import pandas as pd
import joblib

model = joblib.load('churn_model.pkl')
model_columns = joblib.load('model_columns.pkl')

new_customer = pd.DataFrame([{
    'gender': 'Female',
    'SeniorCitizen': 0,
    'Partner': 'No',
    'Dependents': 'No',
    'tenure': 10,
    'PhoneService': 'Yes',
    'MultipleLines': 'No',
    'InternetService': 'Fiber optic',
    'OnlineSecurity': 'yes',
    'OnlineBackup': 'yes',
    'DeviceProtection': 'yes',
    'TechSupport': 'No',
    'StreamingTV': 'No',
    'StreamingMovies': 'No',
    'Contract': 'Month-to-month',
    'PaperlessBilling': 'Yes',
    'PaymentMethod': 'Electronic check',
    'MonthlyCharges': 150.0,
    'TotalCharges': 1500.0
}])

print(new_customer) 

new_customer_encoded=pd.get_dummies(new_customer)
new_customer_encoded=new_customer_encoded.reindex(columns=model_columns, fill_value=0)
print(new_customer_encoded)

prediction=model.predict(new_customer_encoded)
probability=model.predict_proba(new_customer_encoded)

print("Will churn:", "Yes" if prediction[0]==1 else "No")
print("Churn probability:", round(probability[0][1]*100, 1), "%")