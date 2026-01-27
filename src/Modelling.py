import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import warnings
warnings.filterwarnings('ignore')

from statsmodels.tsa.seasonal import seasonal_decompose
df = pd.read_csv('data_cleaned_final.csv')
df.drop('Unnamed: 0', axis=1, inplace=True)
df = df[df['Year'] >= 2021].reset_index(drop=True)
df.head()
df.shape
df.to_csv('data_cleaned_final_2021.csv', index=False)
# Time series Decomposition
df = pd.read_csv('data_cleaned_final_2021.csv')
## Each station has its own pollutant level, merging all station data per city for smoother execution
df_grouped = (df.groupby(['City', 'Air Pollutant', 'DateTime'])
                .mean(numeric_only=True)
                .reset_index())

# Sort data
df_grouped = df_grouped.sort_values(['DateTime', 'City', 'Air Pollutant'])

cities = df_grouped['City'].unique()
pollutants = df_grouped['Air Pollutant'].unique()
cities
pollutants
df_grouped.head()
df_grouped.shape
df_grouped.reset_index(drop=True).to_csv('data_cleaned_final_2021', index=False)
df_grouped['DateTime'] = pd.to_datetime(df_grouped['DateTime'])
import os
output_dir = "decomposition_plots_2023"
os.makedirs(output_dir, exist_ok=True)

for city in cities:
    for pollutant in pollutants:
        subset = df_grouped[(df_grouped['City'] == city) &
                            (df_grouped['Air Pollutant'] == pollutant)
                            & (df_grouped['Year'] == 2023)]

        subset = subset.set_index('DateTime')
        subset = subset.asfreq('H')  # hourly frequency
        subset['Value'] = subset['Value'].interpolate()

        series = subset['Value']

        if series.dropna().shape[0] < 48:
            continue

        # Decompose for 2023
        result = seasonal_decompose(series, model='additive', period=24*30)

        # Clear plots
        fig = result.plot()
        fig.set_size_inches(15, 10)
        fig.suptitle(f"Time Series Decomposition - {city} - {pollutant} - 2023", fontsize=18, fontweight='bold')

        # Better spacing
        plt.subplots_adjust(top=0.9, hspace=0.3)
        filename = f"{city}_{pollutant}_2023.png".replace(" ", "_")
        fig.savefig(os.path.join(output_dir, filename), dpi=300)
        plt.show()
        plt.close(fig)
df_grouped.sort_index().head()
df_grouped['DayOfWeek'] = df_grouped['DateTime'].dt.dayofweek
df_grouped['IsWeekend'] = df_grouped['DayOfWeek'].isin([5,6]).astype(int)
pollutants
# Label encoding for categorical variables
city_mapping = {'Berlin':0, 'Dublin':1, 'Paris':2, 'Rome':3, 'Madrid':4}
pollutant_mapping = {'NO2':0, 'O3':1, 'PM2.5':2}

df_grouped['City'] = df_grouped['City'].map(city_mapping)
df_grouped['Air Pollutant'] = df_grouped['Air Pollutant'].map(pollutant_mapping)
df_grouped['lag_1'] = df_grouped.groupby(['City', 'Air Pollutant'])['Value'].shift(1)
df_grouped['lag_24'] = df_grouped.groupby(['City', 'Air Pollutant'])['Value'].shift(24)
df_grouped.dropna(inplace=True)
features = ['City', 'Air Pollutant', 'Temperature_C', 'Humidity_percent',
            'WindSpeed_mps', 'WindDirection_deg', 'Year', 'Month', 'Hour',
            'DayOfWeek', 'IsWeekend', 'lag_1', 'lag_24']
target = 'Value'
X = df_grouped[features]
y = df_grouped[target]
train = df_grouped[df_grouped['Year'] < 2023]
test = df_grouped[df_grouped['Year'] == 2023]
X_train, y_train = train[features], train[target]
X_test, y_test = test[features], test[target]
## Linear Regression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

lr = LinearRegression()
lr.fit(X_train, y_train)

y_pred_lr = lr.predict(X_test)

print("Linear Regression MAE:", mean_absolute_error(y_test, y_pred_lr))
print("Linear Regression MSE:", mean_squared_error(y_test, y_pred_lr))
print("Linear Regression R2:", r2_score(y_test, y_pred_lr))

## Random Forest
from sklearn.ensemble import RandomForestRegressor

rf = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)

print("Random Forest MAE:", mean_absolute_error(y_test, y_pred_rf))
print("Random Forest R2:", r2_score(y_test, y_pred_rf))

test_with_preds = test.copy()
test_with_preds['Predicted'] = y_pred_rf
last_date = test_with_preds['DateTime'].max().normalize()
dublin_last_day = test_with_preds[
    (test_with_preds['City'] == df_grouped[df_grouped['City'] == df_grouped['City'].unique()[1]]['City'].iloc[1]) &
    (test_with_preds['DateTime'].dt.normalize() == last_date)
]

pollutants = dublin_last_day['Air Pollutant'].unique()

for pollutant in pollutants:
    pollutant_data = dublin_last_day[dublin_last_day['Air Pollutant'] == pollutant]
    pollutant_data = pollutant_data.sort_values('DateTime')

    plt.figure(figsize=(10, 5))
    plt.plot(pollutant_data['DateTime'], pollutant_data['Value'],
             label='Actual', color='blue', marker='o')
    plt.plot(pollutant_data['DateTime'], pollutant_data['Predicted'],
             label='Predicted', color='orange', linestyle='dashed', marker='x')

    plt.title(f"Dublin - {pollutant} ({last_date.date()})", fontsize=14, fontweight='bold')
    plt.xlabel("Hour")
    plt.ylabel("Pollutant Level")
    plt.xticks(rotation=45)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.show()
### LightBgm 
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, r2_score

# Initialize LightGBM Regressor
lgbm = lgb.LGBMRegressor(
    n_estimators=500,
    learning_rate=0.05,
    num_leaves=31,
    random_state=42,
    n_jobs=-1
)

# Train
lgbm.fit(X_train, y_train)

# Predict
y_pred_lgbm = lgbm.predict(X_test)

# Evaluate
print("LightGBM MAE:", mean_absolute_error(y_test, y_pred_lgbm))
print("LightGBM MSE:", mean_squared_error(y_test, y_pred_lgbm))
print("LightGBM R2:", r2_score(y_test, y_pred_lgbm))

import pandas as pd
import numpy as np

def forecast_future(model, last_known_data, forecast_hours=24):
    """
    model: trained LightGBM model
    last_known_data: dataframe with the last known data row(s)
    forecast_hours: how many hours ahead to forecast
    """
    preds = []
    current_data = last_known_data.copy()

    for i in range(forecast_hours):
        # Predict next hour
        pred = model.predict(current_data[features])[0]
        preds.append(pred)

        # Create new row for next step
        new_row = current_data.iloc[[-1]].copy()
        new_row['DateTime'] = new_row['DateTime'] + pd.Timedelta(hours=1)
        new_row['lag_1'] = pred  # predicted value becomes lag_1 for next step
        new_row['lag_24'] = current_data['lag_1'].iloc[-1]  # shift lag_1 into lag_24

        current_data = pd.concat([current_data, new_row]).iloc[1:]  # keep last rows only

    return preds

data = df_grouped.copy()
pollutant_mapping
city_mapping
city = 'Dublin'
pollutant = 'O3'

last_data = data[(data['City'] == city_mapping[city]) & (data['Air Pollutant'] == pollutant_mapping[pollutant])]
last_data = last_data.sort_values('DateTime').iloc[[-1]]

# Forecast next 24 hours
future_preds = forecast_future(lgbm, last_data, forecast_hours=24)

print(f"Next 24 hours forecast for {city} - {pollutant}:")
print(future_preds)

### Time series Modelling 
### SARIMAX
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
import matplotlib.pyplot as plt
#Filter data for 1 city & pollutant
city = "Dublin"
pollutant = "NO2"

subset = data[(data['City'] == city_mapping[city]) & (data['Air Pollutant'] == pollutant_mapping[pollutant])]

subset = subset.set_index('DateTime').asfreq('H')

# Exogenous features (weather)
exog_features = ['Temperature_C', 'Humidity_percent', 'WindSpeed_mps', 'WindDirection_deg']
exog = subset[exog_features]

# Train-test split (train till Nov 2023, test Dec 2023)
train = subset.loc[:'2023-11-30']
test = subset.loc['2023-12-01':]

train_exog = exog.loc[:'2023-11-30']
test_exog = exog.loc['2023-12-01':]
# Fit SARIMAX
model = SARIMAX(train['Value'],
                order=(1,1,1),
                seasonal_order=(1,1,1,24),
                exog=train_exog)
model_fit = model.fit(disp=False)

# Forecast
forecast = model_fit.predict(start=test.index[0], end=test.index[-1], exog=test_exog)
# Plot
plt.figure(figsize=(12,6))
plt.plot(train.index, train['Value'], label='Train')
plt.plot(test.index, test['Value'], label='Actual')
plt.plot(test.index, forecast, label='Forecast', color='orange')
plt.title(f"SARIMAX Forecast - {city} - {pollutant}")
plt.legend()
plt.show()
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Evaluate
mae = mean_absolute_error(test['Value'], forecast)
rmse = np.sqrt(mean_squared_error(test['Value'], forecast))
mape = np.mean(np.abs((test['Value'] - forecast) / test['Value'])) * 100
r2 = r2_score(test['Value'], forecast)

print(f"SARIMAX MAE: {mae:.3f}")
print(f"SARIMAX RMSE: {rmse:.3f}")
print(f"SARIMAX MAPE: {mape:.2f}%")
print(f"SARIMAX R²: {r2:.3f}")
