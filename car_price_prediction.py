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
