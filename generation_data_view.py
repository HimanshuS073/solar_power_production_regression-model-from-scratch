import pandas as pd

print("Generation Data Analysis")

# Load dataset
data = pd.read_csv(
    "india_solar_datasets/kaggle_indian_plants/Plant_1_Generation_Data.csv"
)

# Clean column names
data.columns = data.columns.str.strip()

# Convert timestamps
data["DATE_TIME"] = pd.to_datetime(
    data["DATE_TIME"],
    format="%d-%m-%Y %H:%M"
)

# Dataset analysis
print("\nFirst five rows:")
print(data.head())

print("\nColumns:")
print(data.columns.tolist())

print("\nShape:")
print(data.shape)

print("\nDataset information:")
data.info()

print("\nDescriptive statistics:")
print(data.describe())

print("\nMissing values:")
print(data.isnull().sum())

print("\nUnique values:")
print(data.nunique())

print("\nDuplicate rows:")
print(data.duplicated().sum())

# Extract unique timestamps
timestamps = data["DATE_TIME"].drop_duplicates().sort_values()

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


missing_timestamps = generated_timestamps.difference(timestamps)

print(missing_timestamps)
print(len(missing_timestamps))

sotre_missing_with_index={}

for i in range(len(missing_timestamps)):
    indexes = generated_timestamps.get_indexer([missing_timestamps[i]])
    sotre_missing_with_index[missing_timestamps[i]]=indexes[0]

    print(f"Missing timestamp: {missing_timestamps[i]}, Index: {indexes[0]}")