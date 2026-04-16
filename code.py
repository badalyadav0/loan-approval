import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
data=pd.read_csv('loan_approval_data.csv')
data.isnull().sum()
data.info()
data.describe()
data.head()
data.head()
# handle missing values
numerical_cols=data.select_dtypes(include=['number']).columns
categorical_cols=data.select_dtypes(include=['object']).columns
from sklearn.impute import SimpleImputer
num_imp=SimpleImputer(strategy="mean")
data[numerical_cols]=num_imp.fit_transform(data[numerical_cols])
data.head()
cat_imp=SimpleImputer(strategy="most_frequent")
data[categorical_cols]=cat_imp.fit_transform(data[categorical_cols])
data.head()
# EDA
classes_count=data['Loan_Approved'].value_counts()

plt.pie(classes_count,labels=['yes','no'],autopct="%1.1f%%",shadow=True,explode=[0,.1] ,wedgeprops={'edgecolor':'black','linestyle':'--'})
plt.subplot(2,3,1)
gender_count=data['Gender'].value_counts()
ax=sns.barplot(gender_count)
ax.bar_label(ax.containers[0])
plt.subplot(2,3,2)
edu_count=data['Education_Level'].value_counts()
ax=sns.barplot(edu_count)
ax.bar_label(ax.containers[0])
plt.subplot(2,3,3)

ax=sns.barplot(classes_count)
ax.bar_label(ax.containers[0])

plt.subplot(2,3,4)
income_count=data['Applicant_Income'].value_counts()
ax=sns.barplot(data=data,x='Loan_Approved',y='Applicant_Income')
plt.subplot(2,3,5)

ax=sns.boxplot(data=data,x='Loan_Approved',y='Applicant_Income')
plt.tight_layout()
plt.subplot(2,3,6)
ax=sns.boxplot(data=data,x='Loan_Approved',y='Credit_Score')
plt.tight_layout()
from sklearn.preprocessing import LabelEncoder,OneHotEncoder

le=LabelEncoder()
data['Education_Level']=le.fit_transform(data['Education_Level'])
data['Loan_Approved']=le.fit_transform(data['Loan_Approved'])
one=OneHotEncoder()
cols=['Employment_Status','Marital_Status','Loan_Purpose','Property_Area','Gender','Employer_Category']
encoded=one.fit_transform(data[cols])
col=one.get_feature_names_out(cols)
cols = ["Employment_Status", "Marital_Status", "Loan_Purpose", "Property_Area", "Gender", "Employer_Category"]

ohe = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")

encoded = ohe.fit_transform(data[cols])

encoded_df = pd.DataFrame(encoded, columns=ohe.get_feature_names_out(cols), index=data.index)

data = pd.concat([data.drop(columns=cols), encoded_df], axis=1)
# corelation heatmap
nums_col=data.select_dtypes(include="number")
corr_matrix=nums_col.corr()
plt.figure(figsize=(25,20))
sns.heatmap(corr_matrix,annot=True,cmap="coolwarm",fmt=".2f")
plt.savefig("badal.png")
# relation of all feature with output
nums_col.corr()["Loan_Approved"].sort_values(ascending=False)
x=data.drop(columns=['Loan_Approved'])
y=data['Loan_Approved']
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=45)
# preprocessing the data
from sklearn.preprocessing import StandardScaler
scaler=StandardScaler()
x_train_s=scaler.fit_transform(x_train)
x_test_S=scaler.transform(x_test)
# use LogisticRegression model
from sklearn.linear_model import LogisticRegression
lr=LogisticRegression()
lr.fit(x_train_s,y_train)
y_pred=lr.predict(x_test_S)
print(accuracy_score(y_pred,y_test))
print(precision_score(y_pred,y_test))
print(recall_score(y_pred,y_test))
print(confusion_matrix(y_pred,y_test))
# GaussianNB
from sklearn.naive_bayes import GaussianNB
GB=GaussianNB()
GB.fit(x_train_s,y_train)

y_pred=GB.predict(x_test_S)
print(accuracy_score(y_pred,y_test))
print(precision_score(y_pred,y_test))
print(recall_score(y_pred,y_test))
print(confusion_matrix(y_pred,y_test))
# KNeighborsClassifier
from sklearn.neighbors import KNeighborsClassifier
knn=KNeighborsClassifier()
knn.fit(x_train,y_train)
y_pred=knn.predict(x_test)
print(accuracy_score(y_pred,y_test))
print(precision_score(y_pred,y_test))
print(recall_score(y_pred,y_test))
print(confusion_matrix(y_pred,y_test))
# feature engineering
# tansfroming feature
import numpy as np
data['DTI_Ratio_sq']=data['DTI_Ratio']**2
data['Credit_Score']=data['Credit_Score']**2
# for skwed data we take log
# data['Applicant_Income_sq']=np.log1p(data['Applicant_Income'])
x=data.drop(columns=['Loan_Approved','DTI_Ratio','Credit_Score'])
y=data['Loan_Approved']
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
x_train.head()
# from sklearn.naive_bayes import GaussianNB
scaler=StandardScaler()
x_train_s=scaler.fit_transform(x_train)
x_test_s=scaler.transform(x_test)
GB=GaussianNB()
GB.fit(x_train_s,y_train)

y_pred=GB.predict(x_test_s)
print(accuracy_score(y_pred,y_test))
print("precision",precision_score(y_pred,y_test))
print("recall",recall_score(y_pred,y_test))
print(confusion_matrix(y_pred,y_test))

