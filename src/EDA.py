import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns
df =  pd.read_csv("data_18_23.csv")
df.head()
df.shape
df.info()
df.drop('DateTime', axis=1).describe().round(2)
df.isna().sum()
df['DateTime'] = pd.to_datetime(df['DateTime'])
cat_cols = df.select_dtypes(include='object')
for col in cat_cols:
    print(col, df[col].nunique())
    print(df[col].unique())
    print("-"*100)
df['Year'] = df['DateTime'].dt.year
df['Month'] = df['DateTime'].dt.month
df['Hour'] = df['DateTime'].dt.hour
df[df['Value'] < 0]['Value'].nunique()
df[df['Value'] < 0].shape
df.shape
df['Value'] = df['Value'].mask(df['Value'] < 0, other=np.nan)
missing_pct = df['Value'].isna().mean() * 100
print(f"{missing_pct:.2f}% of AQI readings are missing/invalid")
#grouping with airpollutant, city and hour and then fill it with mean of hour 
df['Value'] = (
    df.groupby(['Air Pollutant', 'City', 'Hour'])['Value']
      .transform(lambda grp: grp.fillna(grp.mean()))
)
df['Value'].isna().sum()
## Filtering 2021 onwards
df = df[df['Year'] >= 2021]
df = pd.read_csv("data_cleaned_final_2021.csv", parse_dates=['DateTime'])
df.info()
df.drop(columns='DateTime').describe().round(2)
df['Air Pollutant'].unique()
| **Category**                       | **PM2.5 (µg/m³)** | **NO₂ (µg/m³)** | **O₃ (µg/m³)** |
| ---------------------------------- | ----------------- | --------------- | -------------- |
| **Good**                           | 0 – 12            | 0 – 40          | 0 – 60         |
| **Moderate**                       | 12.1 – 35.4       | 41 – 100        | 61 – 120       |
| **Unhealthy for Sensitive Groups** | 35.5 – 55.4       | 101 – 200       | 121 – 180      |
| **Unhealthy**                      | 55.5 – 150.4      | 201 – 400       | 181 – 240      |
| **Very Unhealthy**                 | 150.5 – 250.4     | 401 – 600       | 241 – 300      |
| **Hazardous**                      | > 250.4           | > 600           | > 300          |

df.head()
# Add Year column
df_dub_daily['Year'] = df_dub_daily['DateTime'].dt.year

# Get unique years sorted
years = sorted(df_dub_daily['Year'].unique())

# Create subplots (one row per year)
fig, axes = plt.subplots(len(years), 1, figsize=(14, 4 * len(years)), sharex=False)

if len(years) == 1:
    axes = [axes]  # ensure iterable when only one subplot

for ax, year in zip(axes, years):
    data_year = df_dub_daily[df_dub_daily['Year'] == year]
    sns.lineplot(data=data_year, x='DateTime', y='Value', hue='Air Pollutant', ax=ax)
    ax.set_title(f'Daily Average AQI in Dublin ({year})')
    ax.set_xlabel("Date")
    ax.set_ylabel("Pollutant Value")
    ax.legend(title='Pollutant')

plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 6))
sns.boxplot(data=df, x='City', y='Value', hue='Air Pollutant')
plt.title('Imputed AQI Distribution by City')
plt.ylabel('Pollutant Value')
plt.ylim(0, 200)   # limit y-axis
plt.tight_layout()
plt.show()

# Rename for readability
rename_map = {
    'Value': 'AQI Value',
    'Temperature_C': 'Temperature (°C)',
    'Humidity_percent': 'Humidity (%)',
    'WindSpeed_mps': 'Wind Speed (m/s)',
    'WindDirection_deg': 'Wind Direction (°)'
}

corr_cols = list(rename_map.keys())

# Select only Dublin and rename
corr_dublin = (
    df[df['City'] == 'Dublin'][corr_cols]
    .rename(columns=rename_map)
    .corr()
)

# Plot heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(corr_dublin, annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Heatmap for Dublin')
plt.tight_layout()
plt.show()

#Ranking most polluted  cities
city_avg = df.groupby('City')['Value'].mean().sort_values(ascending=False).reset_index()
plt.figure(figsize=(8,5))
sns.barplot(data=city_avg, x='City', y='Value')
plt.title('Average AQI by City')
plt.ylabel('Average Pollutant Value (µg/m³)')
plt.tight_layout()
plt.show()
pollutants = df['Air Pollutant'].unique()  
year = 2023

fig, axes = plt.subplots(len(pollutants), 1, figsize=(14, 4 * len(pollutants)), sharex=True)

for i, pollutant in enumerate(pollutants):
    ax = axes[i] if len(pollutants) > 1 else axes
    
    # Filter for pollutant + year
    df_pollutant = df[(df['Air Pollutant'] == pollutant) & (df['DateTime'].dt.year == year)].copy()
    
    # Daily average
    df_daily = (
        df_pollutant.set_index('DateTime')
        .groupby(['City', pd.Grouper(freq='D')])['Value']
        .mean()
        .reset_index()
        .sort_values('DateTime')
    )
    
    # Line plot
    sns.lineplot(data=df_daily, x='DateTime', y='Value', hue='City', errorbar=None, ax=ax)
    
    ax.set_title(f'Daily Average {pollutant} by City — {year}')
    ax.set_ylabel(f'{pollutant} (µg/m³)')
    
    if i == len(pollutants) - 1:
        ax.set_xlabel('Date')
    else:
        ax.set_xlabel('')
    
    ax.legend(title='City')

plt.tight_layout()
plt.show()

weather_vars = ['Temperature_C', 'Humidity_percent', 'WindSpeed_mps']
cities = df['City'].unique()

# Pre-compute overall AQI mean (all cities)
overall_mean = df['Value'].mean()

# Get consistent x-limits per variable across ALL cities
xlims = {}
for var in weather_vars:
    # Use finite values only
    vals = df[var].to_numpy()
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        xlims[var] = (0, 1)  # fallback
    else:
        xlims[var] = (vals.min(), vals.max())

fig, axs = plt.subplots(nrows=len(cities), ncols=3, figsize=(18, 4 * len(cities)), sharey=True)

# Ensure axs is 2D even if there's just one city
if len(cities) == 1:
    axs = np.array([axs])

for i, city in enumerate(cities):
    city_df = df[df['City'] == city]
    city_mean = city_df['Value'].mean()

    for j, var in enumerate(weather_vars):
        ax = axs[i, j]
        sns.scatterplot(
            data=city_df,
            x=var,
            y='Value',
            hue='Air Pollutant',
            alpha=0.4,
            ax=ax,
            palette='Set2',
            edgecolor=None,
            s=20,
            legend=False  # we'll add one shared legend later
        )

        # Titles & labels
        ax.set_title(f'{city} — AQI vs {var}')
        if i == len(cities) - 1:
            ax.set_xlabel(var)
        else:
            ax.set_xlabel('')
        if j == 0:
            ax.set_ylabel(f'{city}\nAQI (µg/m³)')
        else:
            ax.set_ylabel('')

        # Consistent X scale per variable
        ax.set_xlim(xlims[var])

        # Y limit cut to 200
        ax.set_ylim(0, 200)

        # Mean lines: city (dashed) and overall (dotted)
        ax.axhline(city_mean, linestyle='--', linewidth=1)
        ax.axhline(overall_mean, linestyle=':', linewidth=1)

# Build a single, shared legend for pollutants + mean lines
# 1) Pollutant legend (from scatter handles)
handles, labels = axs[-1, -1].get_legend_handles_labels()  # last axis has the artists
pollutant_handles = []
pollutant_labels = []
for h, l in zip(handles, labels):
    # Filter out any automatic matplotlib labels
    if l and l != '_nolegend_':
        pollutant_handles.append(h)
        pollutant_labels.append(l)

# 2) Mean line legend entries
from matplotlib.lines import Line2D
mean_handles = [
    Line2D([0], [0], linestyle='--', linewidth=1, color='black', label='City mean AQI'),
    Line2D([0], [0], linestyle=':', linewidth=1, color='black', label='Overall mean AQI')
]

# Place the combined legend outside the plot area
fig.legend(
    handles=pollutant_handles + mean_handles,
    labels=pollutant_labels + ['City mean AQI', 'Overall mean AQI'],
    loc='upper center',
    ncol=min(6, len(pollutant_labels) + 2),
    bbox_to_anchor=(0.5, 1.02)
)

plt.tight_layout(rect=[0, 0, 1, 0.97])  # leave space for the top legend
plt.show()
# Weather Impact Scatterplots
for city in df['City'].unique():
    corr = df[df['City']==city][['Value','Temperature_C','Humidity_percent','WindSpeed_mps','WindDirection_deg']].corr()
    plt.figure(figsize=(5,4))
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f')
    plt.title(f'Corr Heatmap: {city}')
    plt.tight_layout()
    plt.show()
# FacetGrid Pollutant Distributions
g = sns.FacetGrid(
    df, col='City', row='Air Pollutant', 
    height=4, margin_titles=True, sharey=True
)
g.map(sns.boxplot, 'Month', 'Value')

# Cut scale to 200
for ax in g.axes.flat:
    ax.set_ylim(0, 200)

g.set_axis_labels('Month','AQI (µg/m³)')
plt.subplots_adjust(top=0.9)
g.fig.suptitle('Monthly AQI Distribution by City & Pollutant')
plt.show()

