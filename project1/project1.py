import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer
from scipy.stats import zscore

df=pd.read_excel("dataset.xlsx")
print(df.head())
print(df.info())
print(df.describe(include='all'))

print("\nMissing values:")
print(df.isnull().sum())

# Mean/Median imputation
num_cols=df.select_dtypes(include=np.number).columns
for c in num_cols:
    if df[c].isnull().sum():
        df[c]=df[c].fillna(df[c].median())

# IQR outlier capping
for c in num_cols:
    Q1=df[c].quantile(0.25)
    Q3=df[c].quantile(0.75)
    IQR=Q3-Q1
    lower=Q1-1.5*IQR
    upper=Q3+1.5*IQR
    df[c]=df[c].clip(lower,upper)

# Feature Engineering
if 'Date' in df.columns:
    df['Date']=pd.to_datetime(df['Date'])
    df['OrderMonth']=df['Date'].dt.month
if set(['TotalPrice','Quantity']).issubset(df.columns):
    df['AvgPricePerItem']=df['TotalPrice']/df['Quantity'].replace(0,np.nan)
if 'CouponCode' in df.columns:
    df['UsedCoupon']=df['CouponCode'].notna().map({True:'Yes',False:'No'})

df.to_csv("cleaned_dataset.csv",index=False)
print("Done")
