import pandas as pd

print("Weather Data Analysis")

# Load dataset
data1 = pd.read_csv(
    "india_solar_datasets/kaggle_indian_plants/Plant_1_Weather_Sensor_Data.csv"
)

# Clean column names
data1.columns = data1.columns.str.strip()

# Convert timestamps
data1["DATE_TIME"] = pd.to_datetime(
    data1["DATE_TIME"],
    format="%Y-%m-%d %H:%M:%S"
)

# Dataset analysis
print("\nFirst five rows:")
print(data1.head())

print("\nColumns:")
print(data1.columns.tolist())

print("\nShape:")
print(data1.shape)

print("\nDataset information:")
data1.info()

print("\nDescriptive statistics:")
print(data1.describe())

print("\nMissing values:")
print(data1.isnull().sum())

print("\nUnique values:")
print(data1.nunique())

print("\nDuplicate rows:")
print(data1.duplicated().sum())

# Extract unique timestamps
timestamps = data1["DATE_TIME"].drop_duplicates().sort_values()

# Calculate timestamp differences
difference = timestamps.diff().dt.total_seconds().dropna()

print("\nTimestamp interval distribution:")
print(difference.value_counts().sort_index())

print("\nMost frequent interval:")
print(difference.mode().iloc[0])

# Get start and end dates
start_date = timestamps.min()
end_date = timestamps.max()

print("\nStart date:", start_date)
print("End date:", end_date)

# Generate continuous timestamps
generated_timestamps = pd.date_range(
    start=start_date,
    end=end_date,
    freq="15min"
)

print("\nGenerated timestamps:")
print(generated_timestamps)

print("\nTotal expected timestamps:")
print(len(generated_timestamps))