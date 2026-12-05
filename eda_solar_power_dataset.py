import pandas as pd

dataset="cleaned_data/Solar_Power_Cleaned.csv"

data=pd.read_csv(dataset)

print("print data information:")
print(data.info())

print("=" * 50)

print("data shape:", data.shape)

print("=" * 50)

print ("data columns:", data.columns.tolist()[:5])

print("=" * 50)

print("data rows:", data.index.tolist()[:5])

print("=" * 50)

print ("data head:", data.head())

print("=" * 50)

print("this are the information about the data set")