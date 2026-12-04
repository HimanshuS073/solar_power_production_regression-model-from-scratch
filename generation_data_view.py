
import pandas as pd
import numpy as np


# ============================================================
# Configuration
# ============================================================

DATA_PATH = (
    "india_solar_datasets/kaggle_indian_plants/"
    "Plant_1_Generation_Data.csv"
)

TIME_INTERVAL = "15min"

KEY_COLUMNS = [
    "DATE_TIME",
    "PLANT_ID",
    "SOURCE_KEY"
]

NUMERICAL_COLUMNS = [
    "DC_POWER",
    "AC_POWER",
    "DAILY_YIELD",
    "TOTAL_YIELD"
]


# ============================================================
# 1. Load dataset
# ============================================================

print("=" * 60)
print("Generation Data Analysis")
print("=" * 60)

data = pd.read_csv(DATA_PATH)

# Clean column names
data.columns = data.columns.str.strip()

# Convert timestamps
data["DATE_TIME"] = pd.to_datetime(
    data["DATE_TIME"],
    format="%d-%m-%Y %H:%M"
)

print("\nDataset shape:", data.shape)


# ============================================================
# 2. Missing values and duplicate validation
# ============================================================

print("\nMissing values:")
print(data.isnull().sum())

print("\nCompletely duplicate rows:")
print(data.duplicated().sum())

# Validate composite-key duplicates
duplicate_mask = data.duplicated(
    subset=KEY_COLUMNS,
    keep=False
)

duplicate_records = data[duplicate_mask]

print("\nComposite-key duplicate records:")
print(duplicate_records)

print("Total duplicate records:", len(duplicate_records))


# ============================================================
# 3. Timestamp interval analysis
# ============================================================

# Extract unique and sorted timestamps
timestamps = (
    data["DATE_TIME"]
    .drop_duplicates()
    .sort_values()
)

# Calculate timestamp intervals
time_intervals = (
    timestamps.diff()
    .dt.total_seconds()
    .dropna()
)

print("\nTimestamp interval distribution:")
print(time_intervals.value_counts().sort_index())


# ============================================================
# 4. Missing timestamp analysis
# ============================================================

start_date = timestamps.min()
end_date = timestamps.max()

# Generate continuous timestamps
expected_timestamps = pd.date_range(
    start=start_date,
    end=end_date,
    freq=TIME_INTERVAL
)

# Identify missing timestamps
missing_timestamps = expected_timestamps.difference(
    timestamps
)

print("\nTimestamp Analysis:")
print("Start date:", start_date)
print("End date:", end_date)
print("Expected timestamps:", len(expected_timestamps))
print("Actual timestamps:", len(timestamps))
print("Missing timestamps:", len(missing_timestamps))


# ============================================================
# 5. Unique inverter analysis
# ============================================================

unique_inverters = data["SOURCE_KEY"].unique()

total_inverters = len(unique_inverters)

expected_inverters = set(unique_inverters)

print("\nInverter Analysis:")
print("Unique inverters:", unique_inverters.tolist())
print("Total inverters:", total_inverters)


# ============================================================
# 6. Inverter count distribution
# ============================================================

# Count unique inverters per timestamp
inverter_count = (
    data.groupby("DATE_TIME")["SOURCE_KEY"]
    .nunique()
)

# Calculate frequency distribution
inverter_distribution = (
    inverter_count.value_counts().sort_index()
)

print("\nInverter count distribution:")
print(inverter_distribution)


# ============================================================
# 7. Identify incomplete timestamps
# ============================================================

incomplete_timestamps = inverter_count[
    inverter_count < total_inverters
].index

print("\nIncomplete timestamps:",
      len(incomplete_timestamps))


# ============================================================
# 8. Create missing inverter report
# ============================================================

missing_report = []

for timestamp in incomplete_timestamps:

    # Filter records for the current timestamp
    filtered_data = data[
        data["DATE_TIME"] == timestamp
    ]

    # Extract available inverter IDs
    available_inverters = (
        filtered_data["SOURCE_KEY"].unique()
    )

    # Identify missing inverter IDs
    missing_inverters = expected_inverters.difference(
        available_inverters
    )

    # Store information for the current timestamp
    record = {
        "DATE_TIME": timestamp,
        "AVAILABLE_COUNT": len(available_inverters),
        "MISSING_COUNT": len(missing_inverters),
        "MISSING_INVERTERS": sorted(missing_inverters)
    }

    missing_report.append(record)

# Convert list of dictionaries into a DataFrame
missing_report_df = pd.DataFrame(
    missing_report,
    columns=[
        "DATE_TIME",
        "AVAILABLE_COUNT",
        "MISSING_COUNT",
        "MISSING_INVERTERS"
    ]
)

print("\nMissing inverter report:")
print(missing_report_df.head())

print("\nReport shape:", missing_report_df.shape)

# Calculate partially missing records
partially_missing_records = (
    missing_report_df["MISSING_COUNT"].sum()
)

print("\nPartially missing inverter records:")
print(partially_missing_records)


# ============================================================
# 9. Missing records per inverter
# ============================================================

# Separate individual inverter IDs
individual_ids = (
    missing_report_df["MISSING_INVERTERS"].explode()
)

# Count missing records per inverter
missing_per_inverter = (
    individual_ids.value_counts()
    .reindex(unique_inverters, fill_value=0)
    .sort_values(ascending=False)
)

print("\nMissing records per inverter:")
print(missing_per_inverter)


# ============================================================
# 10. Data quality summary
# ============================================================

expected_records = (
    len(expected_timestamps) * total_inverters
)

completely_missing_records = (
    len(missing_timestamps) * total_inverters
)

total_missing_records = (
    completely_missing_records +
    partially_missing_records
)

data_availability = (
    (expected_records - total_missing_records)
    / expected_records
) * 100

print("\n" + "=" * 60)
print("Data Quality Summary")
print("=" * 60)

print("Actual records:", len(data))
print("Expected records:", expected_records)
print("Total inverters:", total_inverters)

print("Expected timestamps:", len(expected_timestamps))
print("Available timestamps:", len(timestamps))

print("Completely missing timestamps:",
      len(missing_timestamps))

print("Partially incomplete timestamps:",
      len(incomplete_timestamps))

print("Completely missing records:",
      completely_missing_records)

print("Partially missing records:",
      partially_missing_records)

print("Total missing records:", total_missing_records)
print("Duplicate records:", len(duplicate_records))

print(f"Data availability: {data_availability:.2f}%")

print("=" * 60)


# ============================================================
# 11. Numerical value validation
# ============================================================

numerical_data = data[NUMERICAL_COLUMNS]

# Check negative values
negative_counts = (numerical_data < 0).sum()

# Check infinite values
infinite_counts = np.isinf(numerical_data).sum()

# Check null values
null_counts = numerical_data.isnull().sum()

# Create numerical validation report
validation_report = pd.DataFrame({
    "NEGATIVE_COUNT": negative_counts,
    "INFINITE_COUNT": infinite_counts,
    "NULL_COUNT": null_counts,
    "MIN": numerical_data.min(),
    "MAX": numerical_data.max()
})

print("\n" + "=" * 60)
print("Numerical Value Validation")
print("=" * 60)

print(validation_report.round(3).to_string())


# ============================================================
# 12. Outlier detection using IQR
# ============================================================

print("\n" + "=" * 60)
print("Outlier Analysis")
print("=" * 60)

outlier_report = []

for column in NUMERICAL_COLUMNS:

    values = data[column]

    # Calculate quartiles
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)

    # Calculate interquartile range
    iqr = q3 - q1

    # Calculate boundaries
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    # Identify potential outliers
    outlier_mask = (
        (values < lower_bound) |
        (values > upper_bound)
    )

    outlier_count = outlier_mask.sum()

    outlier_percentage = (
        outlier_count / len(values)
    ) * 100

    # Store outlier analysis results
    record = {
        "COLUMN": column,
        "Q1": q1,
        "Q3": q3,
        "IQR": iqr,
        "LOWER_BOUND": lower_bound,
        "UPPER_BOUND": upper_bound,
        "MIN": values.min(),
        "MAX": values.max(),
        "OUTLIER_COUNT": outlier_count,
        "OUTLIER_PERCENTAGE": outlier_percentage
    }

    outlier_report.append(record)

# Convert outlier report into a DataFrame
outlier_report_df = pd.DataFrame(outlier_report)

print(outlier_report_df.round(3).to_string(index=False))

print("=" * 60)
