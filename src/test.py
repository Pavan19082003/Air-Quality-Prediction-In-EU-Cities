# !pip install fastparquet
import pandas as pd

import warnings
warnings.filterwarnings("ignore")

# Replace with your actual file path
file_path = "Daily Data\E1a\SP_28007004_9_M.parquet"

# Read parquet file into dataframe
df1 = pd.read_parquet(file_path, engine='fastparquet')

# Show few rows
df1.head()
import pandas as pd

# Replace with your actual file path
file_path = "Daily Data\E1a\SPO.IE.IE0036ASample2_6001.parquet"

# Read parquet file into dataframe
df2 = pd.read_parquet(file_path, engine='fastparquet')

# Show few rows
df2.head()
new_df = pd.concat([df1, df2], axis=0, ignore_index=True)
new_df.Samplingpoint.unique()
import pandas as pd
import glob

# Replace with your folder path
folder_path = r"Daily Data\E1a"

# List all parquet files
parquet_files = glob.glob(folder_path + "\\*.parquet")

# Read and concatenate all files
dfs = [pd.read_parquet(f, engine='fastparquet') for f in parquet_files]
merged_df = pd.concat(dfs, ignore_index=True)

# Check result
print(merged_df.shape)
print(merged_df.head())

merged_df.shape
merged_df.head()
import matplotlib.pyplot as plt
plt.figure(figsize=(6, 4))
plt.title('Boxplot of Values Greater than 0')
plt.boxplot(merged_df[merged_df['Value']>0]['Value'])
plt.show()
merged_df[merged_df['Value']<0]['Value'].value_counts()
merged_df.Samplingpoint.unique()
merged_df.Pollutant.unique()
import pandas as pd
import glob

# Replace with your folder path
folder_path = r"Hourly data\E1a"

# List all parquet files
parquet_files = glob.glob(folder_path + "\\*.parquet")

# Read and concatenate all files
dfs = [pd.read_parquet(f, engine='fastparquet') for f in parquet_files]
merged_df = pd.concat(dfs, ignore_index=True)

# Check result
print(merged_df.shape)
print(merged_df.head())

merged_df.Pollutant.unique()
merged_df.Unit.unique()

metadata = pd.read_csv('DataExtract.csv\DataExtract.csv')
metadata.head(2)
metadata.rename(columns={'Sampling Point Id': 'Samplingpoint'}, inplace=True)
metadata.columns
metadata = metadata[['Country', 'Air Quality Station Name', 'Samplingpoint', 'Air Pollutant', 'Air Quality Station Area', 'Air Quality Station Type']]
metadata.head()
metadata = metadata[metadata["Country"].isin(['Ireland', 'France', 'Germany', 'Spain', 'Italy'])].reset_index(drop=True)
merged_df.Samplingpoint.nunique()
metadata.Samplingpoint.nunique()
metadata.Country.unique()
metadata.head()
merged_df.head()
metadata[metadata['Samplingpoint'] == 'SP_28079057_8_8']
merged_df['Samplingpoint'] = merged_df['Samplingpoint'].str.replace(r'^[^/]+/', '', regex=True)
# Remove duplicates, keeping the first occurrence
metadata_unique = metadata.drop_duplicates(subset='Samplingpoint', keep='first')

# Now merge with the deduplicated metadata
merged_with_metadata = merged_df.merge(metadata_unique, how='left', on='Samplingpoint', validate='m:1')
merged_with_metadata.head()
merged_with_metadata.columns
cleaned_df_hour = merged_with_metadata[['Start', 'Country', 'Air Quality Station Name','Air Pollutant', 'Air Quality Station Area','Air Quality Station Type', 'Value']]
cleaned_df_hour.to_csv('hourly_data_cleaned.csv', index=False)
cleaned_df_hour[cleaned_df_hour['Country']== 'Ireland']['Air Quality Station Name'].unique()
cleaned_df_hour['Country'].unique()
cleaned_df_hour.isna().sum()
#cleaned_df_hour.to_csv('hourly_data_cleaned1.csv', index=False)
# !pip install meteostat
from datetime import datetime
from meteostat import Hourly, Stations
start = datetime(2013, 1, 1)
end = datetime(2023, 12, 31, 23)

cities = {
    'Dublin': (53.3498, -6.2603),
    'Paris': (48.8566, 2.3522),
    'Berlin': (52.5200, 13.4050),
    'Madrid': (40.4168, -3.7038),
    'Rome': (41.9028, 12.4964)
}
all_data = []

for city, (lat, lon) in cities.items():
    # Find nearest station
    stations = Stations()
    station = stations.nearby(lat, lon).fetch(1)

    # Get station ID
    station_id = station.index[0]

    print(f"Fetching data for {city} from station {station_id}")

    # Fetch hourly data
    data = Hourly(station_id, start, end)
    data = data.fetch()

    # Add city column
    data['City'] = city

    all_data.append(data)

# Combine all cities data
weather_df = pd.concat(all_data)
weather_df = weather_df[['temp', 'rhum', 'wspd', 'wdir', 'City']]
weather_df.rename(columns={
    'temp': 'Temperature_C',
    'rhum': 'Humidity_percent',
    'wspd': 'WindSpeed_mps',
    'wdir': 'WindDirection_deg'
}, inplace=True)
weather_df.reset_index(inplace=True)
weather_df.isna().sum()
weather_df['Temperature_C'].fillna(weather_df['Temperature_C'].mean(), inplace=True)
weather_df['Humidity_percent'].fillna(weather_df['Humidity_percent'].mean(), inplace=True)
weather_df['WindSpeed_mps'].fillna(weather_df['WindSpeed_mps'].mean(), inplace=True)
weather_df['WindDirection_deg'].fillna(230.0, inplace=True)
weather_df['WindDirection_deg'].mode()
weather_df.describe()
weather_df.head()
weather_df.isna().sum()
cleaned_df_hour.rename(columns= {'Air Quality Station Name': 'Station' ,
                                  'Air Quality Station Area': 'Station Area', 
                                  'Air Quality Station Type': 'Station Type'}, inplace=True)
weather_df['City'].unique()
weather_df['Country'] = weather_df['City'].map({
    'Dublin': 'Ireland',
    'Paris': 'France',
    'Berlin': 'Germany',
    'Madrid': 'Spain',
    'Rome': 'Italy'
})
print(weather_df.shape)
print(cleaned_df_hour.shape)
cleaned_df_hour[cleaned_df_hour['Country'] == 'Ireland']['Station'].unique()
cleaned_df_hour[cleaned_df_hour['Air Pollutant'] == 'NO2'].shape
cleaned_df_hour[cleaned_df_hour['Air Pollutant'] == 'O3'].shape
weather_df['Country'].unique()
cleaned_df_hour['Start'] = pd.to_datetime(cleaned_df_hour['Start'])
weather_df['time'] = pd.to_datetime(weather_df['time'])
merged_df = pd.merge(
    cleaned_df_hour,
    weather_df.drop_duplicates(subset=['time', 'Country']),
    left_on=['Start', 'Country'],
    right_on=['time', 'Country']
)
merged_df.isna().sum()
merged_df.drop('time', axis=1, inplace=True)
merged_df.rename(columns={'Start': 'DateTime'}, inplace=True)
merged_df.info()
merged_df.to_csv('merged_data.csv', index=False)
merged_df.describe()
merged_df.shape
merged_df['Air Pollutant'].unique()
type(merged_df['DateTime'])
data_18_23 = merged_df[merged_df['DateTime'].dt.year >= 2018].reset_index(drop=True)
data_18_23.to_csv('data_18_23.csv', index=False)
data_18_23.head()
