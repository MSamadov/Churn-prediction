import streamlit as st
import pandas as pd 
import joblib

model=joblib.load('churn_model.pkl')
model_columns=joblib.load('model_columns.pkl')

st.title('Customer Churn Predictor')
st.write('Enter a customer\'s details to predict their likelyhood of churning.')

tenure = st.slider('Tenure (months)', 0, 72, 12)
monthly_charges = st.slider('Monthly Charges ($)', 18.0, 120.0, 70.0)
total_charges = st.number_input('Total Charges ($)', min_value=0.0, value=840.0)

contract = st.selectbox('Contract', ['Month-to-month', 'One year', 'Two year'])
internet_service = st.selectbox('Internet Service', ['DSL', 'Fiber optic', 'No'])
payment_method = st.selectbox('Payment Method', ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'])

if st.button('Predict Churn'):
    new_customer = pd.DataFrame([{
        'gender': 'Female',
        'SeniorCitizen': 0,
        'Partner': 'No',
        'Dependents': 'No',
        'tenure': tenure,
        'PhoneService': 'Yes',
        'MultipleLines': 'No',
        'InternetService': internet_service,
        'OnlineSecurity': 'No',
        'OnlineBackup': 'No',
        'DeviceProtection': 'No',
        'TechSupport': 'No',
        'StreamingTV': 'No',
        'StreamingMovies': 'No',
        'Contract': contract,
        'PaperlessBilling': 'Yes',
        'PaymentMethod': payment_method,
        'MonthlyCharges': monthly_charges,
        'TotalCharges': total_charges
    }])

    new_customer_encoded = pd.get_dummies(new_customer)
    new_customer_encoded = new_customer_encoded.reindex(columns=model_columns, fill_value=0)

    prediction = model.predict(new_customer_encoded)
    probability = model.predict_proba(new_customer_encoded)

    if prediction[0] == 1:
        st.error(f'⚠️ Likely to churn — {round(probability[0][1]*100, 1)}% probability')
    else:
        st.success(f'✅ Likely to stay — {round(probability[0][0]*100, 1)}% probability')