import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

df=pd.read_csv('data/churn.csv')
print(df.shape)
print(df.head())
print(df.info())

print(df['TotalCharges'].unique()[:20])
bad_rows=df[pd.to_numeric(df['TotalCharges'], errors='coerce').isna()]
print(bad_rows[['customerID', 'tenure', 'TotalCharges']])

df['TotalCharges']=pd.to_numeric(df["TotalCharges"], errors='coerce')
df['TotalCharges']=df['TotalCharges'].fillna(df['MonthlyCharges'])

print(df['TotalCharges'].isna().sum())
print(df.info())

print(df['Churn'].value_counts())
print(df['Contract'].value_counts())
print(df['InternetService'].value_counts())

print(df.groupby('Contract')['Churn'].value_counts(normalize=True))

print(df.groupby('Churn')['tenure'].mean())

df=df.drop('customerID', axis=1)
df['Churn']=df['Churn'].map({'Yes':1, 'No':0})

print(df['Churn'].value_counts())
print(df.columns.tolist())

df=pd.get_dummies(df, drop_first=True)
print(df.shape)
print(df.columns.tolist())


X=df.drop('Churn', axis=1)
y=df['Churn']

X_train, X_test, y_train, y_test=train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(X_train.shape, X_test.shape)


model=LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred=model.predict(X_test)

print(accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))


scaler=StandardScaler()
X_train_scaled=scaler.fit_transform(X_train)
X_test_scaled=scaler.transform(X_test)

model=LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

y_pred=model.predict(X_test_scaled)

print(accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))


rf_model=RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)

y_pred_rf=rf_model.predict(X_test)

print(accuracy_score(y_test, y_pred_rf ))
print(classification_report(y_test, y_pred_rf))

print("Train accuracy:", rf_model.score(X_train, y_train))
print("Test accuracy:", rf_model.score(X_test, y_test))

rf_model=RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    min_samples_leaf=20,
    random_state=42,
    class_weight='balanced'
)
rf_model.fit(X_train, y_train)

y_pred_rf=rf_model.predict(X_test)

print("Train accuracy:", rf_model.score(X_train, y_train))
print("Test accuracy:", rf_model.score(X_test, y_test))
print(classification_report(y_test, y_pred_rf))

importances=pd.Series(rf_model.feature_importances_, index=X_train.columns)
print(importances.sort_values(ascending=False).head(10))


ConfusionMatrixDisplay.from_estimator(rf_model, X_test, y_test, cmap='Blues')
plt.title('Confusion Matrix - random Forest (Tuned)')
plt.savefig('confusion_matrix.png', dpi=120, bbox_inches='tight')
plt.show()

importances=pd.Series(rf_model.feature_importances_, index=X_train.columns)
top10=importances.sort_values(ascending=False).head(10)

plt.figure(figsize=(8, 6))
top10.sort_values().plot(kind='barh', color='steelblue')
plt.title('Top 10 Feature Importances - Random Forest')
plt.xlabel('Importance')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=120)
plt.show()

import joblib
joblib.dump(rf_model, 'churn_model.pkl')
joblib.dump(X_train.columns.tolist(), 'model_columns.pkl')