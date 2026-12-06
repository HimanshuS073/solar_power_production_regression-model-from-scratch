import pandas as pd

print("Data View Module Loaded")

# Load datasets
data = pd.read_csv(
    "india_solar_datasets/kaggle_indian_plants/Plant_1_Generation_Data.csv"
)

data1 = pd.read_csv(
    "india_solar_datasets/kaggle_indian_plants/Plant_1_Weather_Sensor_Data.csv"
)

# Clean column names
data.columns = data.columns.str.strip()
data1.columns = data1.columns.str.strip()

# Convert timestamps
data["DATE_TIME"] = pd.to_datetime(
    data["DATE_TIME"],
    format="%d-%m-%Y %H:%M"
)

data1["DATE_TIME"] = pd.to_datetime(
    data1["DATE_TIME"],
    format="%Y-%m-%d %H:%M:%S"
)

# Store datasets for analysis
datasets = {
    "Generation Data": data,
    "Weather Data": data1
}

for name, df in datasets.items():

    print(f"\n{'=' * 50}")
    print(name)
    print("=" * 50)

    print("\nFirst five rows:")
    print(df.head())

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nShape:")
    print(df.shape)

    print("\nDataset information:")
    df.info()

    print("\nDescriptive statistics:")
    print(df.describe())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nUnique values:")
    print(df.nunique())

    print("\nDuplicate rows:")
    print(df.duplicated().sum())

    # Extract unique and sorted timestamps
    timestamps = df["DATE_TIME"].drop_duplicates().sort_values()

    # Calculate timestamp differences
    difference = timestamps.diff().dt.total_seconds().dropna()

    print("\nStart date:")
    print(timestamps.min())

    print("\nEnd date:")
    print(timestamps.max())

    print("\nTimestamp interval distribution (seconds):")
    print(difference.value_counts().sort_index())

    print("\nMost frequent interval (seconds):")
    print(difference.mode().iloc[0])

    #generate time stamp in 15 min intervals for data
    print("\nGenerating timestamps in 15-minute intervals:")
    start_date = data["DATE_TIME"].min()
    end_date = data["DATE_TIME"].max()  
    generated_timestamps = pd.date_range(start=start_date, end=end_date, freq='15min')
    print(generated_timestamps)
    #generate time stamp in 15 min intervals for data1
    print("\nGenerating timestamps in 15-minute intervals for Weather Data:")
    start_date1 = data1["DATE_TIME"].min()
    end_date1 = data1["DATE_TIME"].max()
    generated_timestamps1 = pd.date_range(start=start_date1, end=end_date1, freq='15min')
    print(generated_timestamps1)



    #data
    data['DATE_TIME'].diff()