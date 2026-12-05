import argparse
from pathlib import Path
import numpy as np
import pandas as pd

# ============================================================
# 1. Configuration
# ============================================================
DEFAULT_INPUT = Path('india_solar_datasets/kaggle_indian_plants')
JOIN_KEYS = ['DATE_TIME', 'PLANT_ID']
GEN_KEYS = JOIN_KEYS + ['SOURCE_KEY']
GEN_VALUES = ['DC_POWER', 'AC_POWER', 'DAILY_YIELD', 'TOTAL_YIELD']
WEATHER_VALUES = ['AMBIENT_TEMPERATURE', 'MODULE_TEMPERATURE', 'IRRADIATION']

# ============================================================
# 2. Load, standardize and validate each CSV
# ============================================================
def clean_csv(path, date_format, values, nonnegative):
    df = pd.read_csv(path, dtype={'PLANT_ID': 'string', 'SOURCE_KEY': 'string'})
    df.columns = df.columns.str.strip().str.upper()
    required = GEN_KEYS + values
    if df.columns.duplicated().any() or not set(required).issubset(df.columns):
        raise ValueError(f'{path.name}: invalid columns')
    df = df[required].copy()
    original = len(df)
    df['DATE_TIME'] = pd.to_datetime(df['DATE_TIME'], format=date_format, errors='coerce')
    for col in ['PLANT_ID', 'SOURCE_KEY']:
        df[col] = df[col].str.strip().replace('', pd.NA)
    for col in values:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df[values] = df[values].replace([np.inf, -np.inf], np.nan)

    # Remove invalid keys and off-grid timestamps; never round timestamps.
    bad_key = df[GEN_KEYS].isna().any(axis=1) | (df['DATE_TIME'] != df['DATE_TIME'].dt.floor('15min'))
    df = df.loc[~bad_key].copy()
    # Remove exact duplicates; reject conflicting duplicates rather than guess.
    before = len(df)
    df = df.drop_duplicates()
    duplicates = before - len(df)
    if df.duplicated(GEN_KEYS).any():
        raise ValueError(f'{path.name}: conflicting duplicate keys; inspect manually')
    # Drop invalid measurements. Negative temperatures are not inherently invalid.
    bad_value = df[values].isna().any(axis=1) | df[nonnegative].lt(0).any(axis=1)
    df = df.loc[~bad_value].copy()
    if df.empty:
        raise ValueError(f'{path.name}: no usable rows')
    print(f'{path.name}: {original:,} -> {len(df):,} | invalid keys/time={bad_key.sum()} | duplicates={duplicates} | invalid measurements={bad_value.sum()}')
    return df

# ============================================================
# 3. AC/DC ratio diagnostic (do not alter unverified units)
# ============================================================
def report_power_ratio(gen):
    ratio = gen.loc[gen['DC_POWER'] > 0, 'AC_POWER'] / gen.loc[gen['DC_POWER'] > 0, 'DC_POWER']
    print(f'  Mean raw AC/DC ratio: {ratio.mean():.6f}')

# ============================================================
# 4. Clean and merge generation and weather for each plant
# ============================================================
def prepare_plant(input_dir, plant):
    gen = clean_csv(input_dir / f'Plant_{plant}_Generation_Data.csv',
                    '%d-%m-%Y %H:%M' if plant == 1 else '%Y-%m-%d %H:%M:%S',
                    GEN_VALUES, GEN_VALUES)
    weather = clean_csv(input_dir / f'Plant_{plant}_Weather_Sensor_Data.csv',
                        '%Y-%m-%d %H:%M:%S', WEATHER_VALUES, ['IRRADIATION'])
    report_power_ratio(gen)
    if gen['PLANT_ID'].nunique() != 1 or set(gen['PLANT_ID']) != set(weather['PLANT_ID']):
        raise ValueError(f'Plant {plant}: plant identifiers do not match')
    # Weather has its own sensor ID, not an inverter ID.
    if weather.duplicated(JOIN_KEYS).any():
        raise ValueError(f'Plant {plant}: multiple weather rows per plant/time; inspect before merging')
    merged = gen.merge(weather[JOIN_KEYS + WEATHER_VALUES], on=JOIN_KEYS,
                       how='left', validate='many_to_one', indicator=True)
    unmatched = merged['_merge'].ne('both')
    print(f'  Matched rows: {(~unmatched).sum():,} | unmatched generation rows: {unmatched.sum():,}')
    # Do not fill unknown generation or weather values with zero.
    return merged.loc[~unmatched].drop(columns='_merge')

# ============================================================
# 5. Combine plants, select weather-regression columns
# ============================================================
def main(input_dir, output_dir):
    frames = [prepare_plant(input_dir, plant) for plant in (1, 2)]
    full = pd.concat(frames, ignore_index=True)
    # Preserve identifiers; exclude contemporaneous DC and cumulative yields
    # from weather-based AC prediction to avoid shortcuts and unit ambiguity.
    columns = GEN_KEYS + WEATHER_VALUES + ['AC_POWER']
    result = full[columns].sort_values(GEN_KEYS).reset_index(drop=True)

    # ========================================================
    # 6. Final validation and CSV export
    # ========================================================
    if result.empty or result.isna().any().any() or result.duplicated(GEN_KEYS).any():
        raise ValueError('Final dataset failed integrity validation')
    if not np.isfinite(result[WEATHER_VALUES + ['AC_POWER']].to_numpy()).all():
        raise ValueError('Nonfinite final measurements')
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / 'Solar_Power_Cleaned.csv'
    result.to_csv(output, index=False)
    print('\n' + '=' * 60)
    print('FINAL DATA PREPARATION SUMMARY')
    print('=' * 60)
    print(f'Rows: {len(result):,} | Columns: {len(result.columns)}')
    print(f'Missing cells: {result.isna().sum().sum()}')
    print(f'Duplicate keys: {result.duplicated(GEN_KEYS).sum()}')
    print('Rows per plant:\n' + result.groupby('PLANT_ID').size().to_string())
    print(f'Saved: {output.resolve()}')
    print(result.head().to_string(index=False))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-dir', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output-dir', type=Path, default=Path('cleaned_data'))
    args = parser.parse_args()
    main(args.input_dir, args.output_dir)
