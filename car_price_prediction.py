import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('car_price.csv')

print(df.head())
print("------")
print(df.shape)
print("------")
print(df.info())
print("------")
print(df.describe())
print("------")
print(df.isnull().sum())
print("------")

### EDA ###

sns.histplot(df['price'], kde=True)
plt.show()
print(df.corr(numeric_only=True))
sns.heatmap(df.corr(numeric_only=True),annot=True)
plt.show()
sns.boxplot(data=df,x='year',y='price')
plt.show()
sns.scatterplot(data=df,x='mileage',y='price')
plt.show()
sns.boxplot(data=df,x='engineSize',y='price')
plt.show()
print(df.columns)
sns.boxplot(data=df,x='transmission',y='price')
plt.show()
sns.boxplot(data=df,x='fuelType',y='price')
plt.show()
sns.boxplot(data=df,x='model',y='price')
plt.show()

X = df.drop(columns=['price'])
Y = df['price']
print(X)
print("------")
print(Y)
print("------")

X_one_encode = pd.get_dummies(X, columns=['model','transmission','fuelType'])
print(X_one_encode)

from sklearn.preprocessing import LabelEncoder
encode = LabelEncoder()
columns = ['model','transmission','fuelType']
Xlable = X.copy()
for i in columns:
    Xlable[i] = encode.fit_transform(Xlable[i])

print(Xlable)

from sklearn.preprocessing import StandardScaler

numerical_cols = ['year','mileage','engineSize']
scaler = StandardScaler()
X_one_encode[numerical_cols] = scaler.fit_transform(X_one_encode[numerical_cols])
print(X_one_encode)

print(Xlable.columns)

Xlable[['model','year','transmission','mileage','fuelType','tax','mpg','engineSize']]
print(Xlable)

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

X_train, X_test, Y_train, Y_test = train_test_split(X_one_encode, Y, test_size=0.33, random_state=42)
model = LinearRegression()
model.fit(X_train,Y_train)

Y_pred = model.predict(X_test)
print(Y_pred)
r2=r2_score(Y_test,Y_pred)
print("R2 Score:",r2)

n = X_test.shape[0]
p = X_test.shape[1]
adjusted_r2 = 1 - ((1-r2)*(n-1)/(n-p-1))
print("Adjusted R2 Score:",adjusted_r2)

X_train, X_test, Y_train, Y_test = train_test_split(Xlable, Y, test_size=0.33, random_state=42)

model2 = LinearRegression()
model2.fit(X_train,Y_train)

Y_pred = model2.predict(X_test)
print(Y_pred)
