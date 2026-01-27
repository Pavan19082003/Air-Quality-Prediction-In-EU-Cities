import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import warnings
warnings.filterwarnings('ignore')

from statsmodels.tsa.seasonal import seasonal_decompose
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
# Plotting Time Series Decompositions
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
df_without_encodings = df_grouped.copy()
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

test_with_preds = test.copy()
test_with_preds['LR_Predicted'] = y_pred_lr
last_date = test_with_preds['DateTime'].max().normalize()
dublin_last_day = test_with_preds[
    (test_with_preds['City'] == df_grouped[df_grouped['City'] == df_grouped['City'].unique()[1]]['City'].iloc[1]) &
    (test_with_preds['DateTime'].dt.normalize() == last_date)
]

pollutants = dublin_last_day['Air Pollutant'].unique()

plt.figure(figsize=(12, 6))

for pollutant in pollutants:
    pollutant_data = dublin_last_day[dublin_last_day['Air Pollutant'] == pollutant].sort_values('DateTime')

    # Plot actual
    plt.plot(pollutant_data['DateTime'], pollutant_data['Value'],
             label=f'{pollutant} - Actual', marker='o')

    # Plot predicted
    plt.plot(pollutant_data['DateTime'], pollutant_data['LR_Predicted'],
             label=f'{pollutant} - Predicted', linestyle='dashed', marker='x')

plt.title(f"Linear Regression: Dublin(All Pollutants) ({last_date.date()})", fontsize=14, fontweight='bold')
plt.xlabel("Hour")
plt.ylabel("Pollutant Level")
plt.xticks(rotation=45)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()
# Random Forest
from sklearn.ensemble import RandomForestRegressor

rf = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)

print("Random Forest MAE:", mean_absolute_error(y_test, y_pred_rf))
print("Random Forest RMSE:", mean_squared_error(y_test, y_pred_rf)**0.5)
print("Random Forest R2:", r2_score(y_test, y_pred_rf))

test_with_preds = test.copy()
test_with_preds['RF_Predicted'] = y_pred_rf
last_date = test_with_preds['DateTime'].max().normalize()
dublin_last_day = test_with_preds[
    (test_with_preds['City'] == df_grouped[df_grouped['City'] == df_grouped['City'].unique()[1]]['City'].iloc[1]) &
    (test_with_preds['DateTime'].dt.normalize() == last_date)
]

pollutants = dublin_last_day['Air Pollutant'].unique()

plt.figure(figsize=(12, 6))

for pollutant in pollutants:
    pollutant_data = dublin_last_day[dublin_last_day['Air Pollutant'] == pollutant].sort_values('DateTime')

    # Plot actual
    plt.plot(pollutant_data['DateTime'], pollutant_data['Value'],
             label=f'{pollutant} - Actual', marker='o')

    # Plot predicted
    plt.plot(pollutant_data['DateTime'], pollutant_data['RF_Predicted'],
             label=f'{pollutant} - Predicted', linestyle='dashed', marker='x')

plt.title(f"Random Forest: Dublin(All Pollutants) ({last_date.date()})", fontsize=14, fontweight='bold')
plt.xlabel("Hour")
plt.ylabel("Pollutant Level")
plt.xticks(rotation=45)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# Lightbgm
import lightgbm as lgb

import warnings
warnings.filterwarnings('ignore')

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
print("LightGBM RMSE:", mean_squared_error(y_test, y_pred_lgbm)**0.5)
print("LightGBM R2:", r2_score(y_test, y_pred_lgbm))

test_with_preds['LGBM_Predicted'] = y_pred_lgbm

last_date = test_with_preds['DateTime'].max().normalize()
dublin_last_day = test_with_preds[
    (test_with_preds['City'] == df_grouped[df_grouped['City'] == df_grouped['City'].unique()[1]]['City'].iloc[1]) &
    (test_with_preds['DateTime'].dt.normalize() == last_date)
]

pollutants = dublin_last_day['Air Pollutant'].unique()

plt.figure(figsize=(12, 6))

for pollutant in pollutants:
    pollutant_data = dublin_last_day[dublin_last_day['Air Pollutant'] == pollutant].sort_values('DateTime')

    # Plot actual
    plt.plot(pollutant_data['DateTime'], pollutant_data['Value'],
             label=f'{pollutant} - Actual', marker='o')

    # Plot predicted
    plt.plot(pollutant_data['DateTime'], pollutant_data['LGBM_Predicted'],
             label=f'{pollutant} - Predicted', linestyle='dashed', marker='x')

plt.title(f"LightGBM: Dublin(All Pollutants) ({last_date.date()})", fontsize=14, fontweight='bold')
plt.xlabel("Hour")
plt.ylabel("Pollutant Level")
plt.xticks(rotation=45)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()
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

# Last actual point
last_row = (data[(data['City'] == city_mapping[city]) &
                 (data['Air Pollutant'] == pollutant_mapping[pollutant])]
            .sort_values('DateTime')
            .iloc[[-1]])

# Ensure correct dtypes
last_row['DateTime'] = pd.to_datetime(last_row['DateTime'])
last_row['Value'] = pd.to_numeric(last_row['Value'], errors='coerce')

# Forecast next 24 hours
yhat = forecast_future(lgbm, last_row, forecast_hours=24)   # array-like of length 24

# Build proper future time index (x-axis)
start = last_row['DateTime'].iloc[0] + pd.Timedelta(hours=1)
future_times = pd.date_range(start=start, periods=24, freq='H')

# Ensure y is numeric (y-axis)
future_vals = pd.to_numeric(pd.Series(yhat), errors='coerce')

# Plot
plt.figure(figsize=(12, 6))
plt.plot(last_row['DateTime'], last_row['Value'], marker='o', label='Last Actual')
plt.plot(future_times, future_vals, linestyle='dashed', marker='x', label='Forecast')

plt.title(f"Next 24h Forecast by LGBM for {city} - {pollutant}")
plt.xlabel("DateTime")
plt.ylabel("Pollutant Level")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
# Time series modelling
## SARIMAX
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

### Prophet
from prophet import Prophet
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')


# Define split date
split_date = '2023-01-01'  # Change this to your desired split date

# Get all unique combinations
cities = list(city_mapping.keys())
pollutants = list(pollutant_mapping.keys())

# Store results
results = []

print("=" * 80)
print("PROPHET MODEL PERFORMANCE EVALUATION")
print("=" * 80)
print(f"Split Date: {split_date}")
print(f"Test Period: {split_date} onwards")
print("=" * 80)

for city in cities:
    for pollutant in pollutants:
        try:
            # Prepare data
            subset = data[(data['City'] == city_mapping[city]) &
                         (data['Air Pollutant'] == pollutant_mapping[pollutant])].copy()

            if len(subset) == 0:
                continue

            # Ensure DateTime is datetime and sort
            subset['DateTime'] = pd.to_datetime(subset['DateTime'])
            subset = subset.sort_values('DateTime').reset_index(drop=True)

            df_prophet = subset.rename(columns={'DateTime': 'ds', 'Value': 'y'})

            # Train-test split
            train = df_prophet[df_prophet['ds'] < split_date]
            test = df_prophet[df_prophet['ds'] >= split_date]

            if len(train) == 0 or len(test) == 0:
                continue

            # Initialize Prophet
            model = Prophet(
                daily_seasonality=True,
                weekly_seasonality=True,
                yearly_seasonality=True,
                changepoint_prior_scale=0.01,
                seasonality_prior_scale=0.1,
                interval_width=0.8
            )

            # Add regressors
            regressors = ['Temperature_C', 'Humidity_percent', 'WindSpeed_mps', 'WindDirection_deg']
            for r in regressors:
                model.add_regressor(r, standardize=True)

            # Fit model
            model.fit(train)

            # Create future DataFrame
            future = model.make_future_dataframe(periods=len(test), freq='H')

            # Add regressor values
            all_data = pd.concat([train, test]).reset_index(drop=True)
            for r in regressors:
                future[r] = all_data[r].values[:len(future)]

            # Forecast
            forecast = model.predict(future)

            # Get test predictions
            test_forecast = forecast[forecast['ds'] >= split_date].copy()
            test_preds = test_forecast['yhat'].values[:len(test)]

            # Calculate metrics
            mae = mean_absolute_error(test['y'], test_preds)
            rmse = np.sqrt(mean_squared_error(test['y'], test_preds))
            r2 = r2_score(test['y'], test_preds)

            # Store results
            results.append({
                'City': city,
                'Pollutant': pollutant,
                'Train_Size': len(train),
                'Test_Size': len(test),
                'MAE': mae,
                'RMSE': rmse,
                'R2': r2
            })

            # Print results
            print(f"{city:>12} | {pollutant:>4} | Train: {len(train):>6} | Test: {len(test):>5} | "
                  f"MAE: {mae:>7.3f} | RMSE: {rmse:>7.3f} | R²: {r2:>7.3f}")

        except Exception as e:
            print(f"{city:>12} | {pollutant:>4} | ERROR: {str(e)[:50]}...")
            continue

print("=" * 80)

# Convert to DataFrame for summary
results_df = pd.DataFrame(results)

if len(results_df) > 0:
    print("\nSUMMARY STATISTICS:")
    print("=" * 40)
    print(f"Average MAE:  {results_df['MAE'].mean():.3f} ± {results_df['MAE'].std():.3f}")
    print(f"Average RMSE: {results_df['RMSE'].mean():.3f} ± {results_df['RMSE'].std():.3f}")
    print(f"Average R²:   {results_df['R2'].mean():.3f} ± {results_df['R2'].std():.3f}")
    print(f"\nBest R² Score: {results_df['R2'].max():.3f} ({results_df.loc[results_df['R2'].idxmax(), 'City']} - {results_df.loc[results_df['R2'].idxmax(), 'Pollutant']})")
    print(f"Worst R² Score: {results_df['R2'].min():.3f} ({results_df.loc[results_df['R2'].idxmin(), 'City']} - {results_df.loc[results_df['R2'].idxmin(), 'Pollutant']})")
    print(f"\nNegative R² Count: {(results_df['R2'] < 0).sum()} out of {len(results_df)} combinations")
else:
    print("No valid combinations found!")
### LSTM
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
df = df_grouped.sort_values('DateTime').reset_index(drop=True)
# Dublin and O2
data = df[(df['City'] == 1) & (df['Air Pollutant'] == 0)].copy()
data = data.sort_values('DateTime').reset_index(drop=True)
data.set_index('DateTime', inplace=True)
data.head()
features = ['Value', 'Temperature_C', 'Humidity_percent', 'WindSpeed_mps', 'Hour']
X = data[features].values
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)
def create_sequences(data, seq_length, forecast_steps):
    X, y = [], []
    for i in range(seq_length, len(data) - forecast_steps + 1):
        X.append(data[i-seq_length:i])
        y.append(data[i:i+forecast_steps, 0])  # Only predict 'Value' (first column)
    return np.array(X), np.array(y)
X_seq, y_seq = create_sequences(X_scaled, 24, 12)
print(f"Created {len(X_seq)} sequences")
print(f"Input shape: {X_seq.shape}")
print(f"Target shape: {y_seq.shape}")
split_index = int(0.8 * len(X_seq))
X_train, X_test = X_seq[:split_index], X_seq[split_index:]
y_train, y_test = y_seq[:split_index], y_seq[split_index:]
model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(24, len(features))),
    BatchNormalization(),
    Dropout(0.2),
    LSTM(32, return_sequences=False),
    BatchNormalization(),
    Dropout(0.2),
    Dense(64,  activation='relu'),
    BatchNormalization(),
    Dense(12)
])
model.compile(optimizer='adam', loss='mse', metrics=['mae'])
print(model.summary())
from tensorflow.keras.callbacks import EarlyStopping
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)
history = model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=128,
    validation_data=(X_test, y_test),
    callbacks=[early_stop],
    verbose=1
)
train_predictions = model.predict(X_train)
test_predictions = model.predict(X_test)
def inverse_transform_predictions(predictions, scaler):
    # Create dummy array with same shape as original features
    dummy = np.zeros((predictions.shape[0] * predictions.shape[1], len(features)))
    dummy[:, 0] = predictions.flatten()

    # Inverse transform and extract only the first column (Value)
    inv_transformed = scaler.inverse_transform(dummy)
    return inv_transformed[:, 0].reshape(predictions.shape)
train_pred_original = inverse_transform_predictions(train_predictions, scaler)
test_pred_original = inverse_transform_predictions(test_predictions, scaler)

# Inverse transform actual values
y_train_original = inverse_transform_predictions(y_train, scaler)
y_test_original = inverse_transform_predictions(y_test, scaler)
train_mae = mean_absolute_error(y_train_original.flatten(), train_pred_original.flatten())
test_mae = mean_absolute_error(y_test_original.flatten(), test_pred_original.flatten())
train_rmse = np.sqrt(mean_squared_error(y_train_original.flatten(), train_pred_original.flatten()))
test_rmse = np.sqrt(mean_squared_error(y_test_original.flatten(), test_pred_original.flatten()))

print(f"\nModel Performance for Dublin - NO2:")
print(f"Training MAE: {train_mae:.2f}")
print(f"Testing MAE: {test_mae:.2f}")
print(f"Training RMSE: {train_rmse:.2f}")
print(f"Testing RMSE: {test_rmse:.2f}")
# Training History plot
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['mae'], label='Training MAE')
plt.plot(history.history['val_mae'], label='Validation MAE')
plt.title('Model MAE')
plt.xlabel('Epoch')
plt.ylabel('MAE')
plt.legend()

plt.tight_layout()
plt.show()

# Plot sample predictions
plt.figure(figsize=(15, 10))

for i in range(4):  # Show 4 sample predictions
    plt.subplot(2, 2, i+1)

    if i < len(test_pred_original):
        time_steps = range(12)
        plt.plot(time_steps, y_test_original[i], 'b-', label='Actual', linewidth=2)
        plt.plot(time_steps, test_pred_original[i], 'r--', label='Predicted', linewidth=2)
        plt.title(f'Sample Prediction {i+1}')
        plt.xlabel('Hours Ahead')
        plt.ylabel(f' Value')
        plt.legend()
        plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
def predict_future(model, last_sequence, scaler, steps=24):
    """Predict future values"""
    current_sequence = last_sequence.copy()
    predictions = []

    for _ in range(steps // 12):
        pred = model.predict(current_sequence.reshape(1, 24, -1), verbose=0)
        predictions.extend(pred[0])

        # Update sequence with prediction (simplified approach)
        # In practice, you'd need to update weather features too
        new_row = current_sequence[-1].copy()
        new_row[0] = pred[0][0]  # Update value with first prediction
        current_sequence = np.roll(current_sequence, -1, axis=0)
        current_sequence[-1] = new_row

    # Inverse transform
    dummy = np.zeros((len(predictions), len(features)))
    dummy[:, 0] = predictions
    inv_pred = scaler.inverse_transform(dummy)
    return inv_pred[:, 0]
if len(X_test) > 0:
    future_pred = predict_future(model, X_test[-1], scaler, steps=24)

    plt.figure(figsize=(12, 6))
    plt.plot(range(len(future_pred)), future_pred, 'g-', linewidth=2, label='Future Predictions')
    plt.title(f'Future 24-hour Forecast for Dublin - NO2')
    plt.xlabel('Hours Ahead')
    plt.ylabel(f'NO2 Value')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

    print(f"\nNext 24-hour predictions for Dublin - NO2:")
    for i, val in enumerate(future_pred):
        print(f"Hour {i+1}: {val:.2f}")
# LSTM for all the combinations
import os
from sklearn.preprocessing import MinMaxScaler
# Parameters
SEQUENCE_LENGTH = 24
FORECAST_STEPS = 12
MIN_SAMPLES = 100

# Create directory for saving models
os.makedirs('models', exist_ok=True)

# Features to use
features = ['Value', 'Temperature_C', 'Humidity_percent', 'WindSpeed_mps', 'Hour']

df = df_without_encodings.sort_values('DateTime').reset_index(drop=True)

# Function to create sequences for LSTM

def create_sequences(data, seq_length, forecast_steps):
    X, y = [], []
    for i in range(seq_length, len(data) - forecast_steps + 1):
        X.append(data[i-seq_length:i])
        y.append(data[i:i+forecast_steps, 0])
    return np.array(X), np.array(y)

# Function to inverse transform predictions
def inverse_transform_predictions(predictions, scaler):
    # Create dummy array with same shape as original features
    dummy = np.zeros((predictions.shape[0] * predictions.shape[1], len(features)))
    dummy[:, 0] = predictions.flatten()

    # Inverse transform and extract only the first column (Value)
    inv_transformed = scaler.inverse_transform(dummy)
    return inv_transformed[:, 0].reshape(predictions.shape)

# Function to create LSTM model
def create_lstm_model(sequence_length, n_features, forecast_steps):
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(sequence_length, len(features))),
        BatchNormalization(),
        Dropout(0.2),
        LSTM(32, return_sequences=False),
        BatchNormalization(),
        Dropout(0.2),
        Dense(64,  activation='relu'),
        BatchNormalization(),
        Dense(forecast_steps)
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model

# Dictionary to store results
results = {}
model_count = 0
successful_models = 0

print("Starting multi-city multi-pollutant LSTM training...")
print("=" * 60)

# Loop through each city and pollutant combination
for city in range(len(cities)):
    for pollutant in range(len(pollutants)):
        print(f"\nProcessing: {cities[city]} - {pollutants[pollutant]}")
        print("-" * 40)

        # Filter data for specific city and pollutant
        data = df_without_encodings[(df_without_encodings['City'] == cities[city]) &
         (df_without_encodings['Air Pollutant'] == pollutants[pollutant])].copy()

        if len(data) == 0:
            print(f"No data available for {cities[city]} - {pollutants[pollutant]}")
            results[f"{cities[city]}_{pollutants[pollutant]}"] = {'status': 'no_data'}
            continue

        data = data.sort_values('DateTime').reset_index(drop=True)
        print(f"Available records: {len(data)}")

        # Check if we have enough data
        if len(data) < MIN_SAMPLES:
            results[f"{cities[city]}_{pollutants[pollutant]}"] = {'status': 'insufficient_data', 'samples': len(data)}
            continue

        try:
            # Prepare features
            X = data[features].values

            # Scale the data
            scaler = MinMaxScaler()
            X_scaled = scaler.fit_transform(X)

            # Create sequences for LSTM
            X_seq, y_seq = create_sequences(X_scaled, SEQUENCE_LENGTH, FORECAST_STEPS)

            # Split data (80% train, 20% test)
            split_index = int(0.8 * len(X_seq))

            X_train, X_test = X_seq[:split_index], X_seq[split_index:]
            y_train, y_test = y_seq[:split_index], y_seq[split_index:]

            # Build LSTM model
            model = create_lstm_model(SEQUENCE_LENGTH, len(features), FORECAST_STEPS)

            # Train the model
            print(f"Training model for {cities[city]} - {pollutants[pollutant]}...")
            history = model.fit(
                X_train, y_train,
                epochs=20,
                batch_size=128,
                validation_data=(X_test, y_test),
                verbose=0
            )

            # Make predictions
            train_predictions = model.predict(X_train, verbose=0)
            test_predictions = model.predict(X_test, verbose=0)

            # Inverse transform predictions to original scale
            train_pred_original = inverse_transform_predictions(train_predictions, scaler)
            test_pred_original = inverse_transform_predictions(test_predictions, scaler)

            # Inverse transform actual values
            y_train_original = inverse_transform_predictions(y_train, scaler)
            y_test_original = inverse_transform_predictions(y_test, scaler)

            # Calculate metrics
            train_mae = mean_absolute_error(y_train_original.flatten(), train_pred_original.flatten())
            test_mae = mean_absolute_error(y_test_original.flatten(), test_pred_original.flatten())
            train_rmse = np.sqrt(mean_squared_error(y_train_original.flatten(), train_pred_original.flatten()))
            test_rmse = np.sqrt(mean_squared_error(y_test_original.flatten(), test_pred_original.flatten()))

            # Print metrics
            print(f"Model Performance for {cities[city]} - {pollutants[pollutant]}:")
            print(f"Training MAE: {train_mae:.2f}")
            print(f"Testing MAE: {test_mae:.2f}")
            print(f"Training RMSE: {train_rmse:.2f}")
            print(f"Testing RMSE: {test_rmse:.2f}")

            # Save the model
            model_filename = f"models/lstm_{cities[city]}_{pollutants[pollutant]}.h5"
            model.save(model_filename)
            print(f"Model saved as: {model_filename}")

            # Save scaler
            import joblib
            scaler_filename = f"models/scaler_{cities[city]}_{pollutants[pollutant]}.pkl"
            joblib.dump(scaler, scaler_filename)
            print(f"Scaler saved as: {scaler_filename}")

            # Store results
            results[f"{cities[city]}_{pollutants[pollutant]}"] = {
                'status': 'success',
                'train_mae': train_mae,
                'test_mae': test_mae,
                'train_rmse': train_rmse,
                'test_rmse': test_rmse,
                'train_samples': len(X_train),
                'test_samples': len(X_test),
                'total_sequences': len(X_seq),
                'model_file': model_filename,
                'scaler_file': scaler_filename
            }

            successful_models += 1

        except Exception as e:
            print(f"Error training model for {cities[city]} - {pollutants[pollutant]}: {str(e)}")
            results[f"{cities[city]}_{pollutants[pollutant]}"] = {'status': 'error', 'error': str(e)}

        model_count += 1

print("\n" + "=" * 60)
print("TRAINING SUMMARY")
print("=" * 60)

print(f"Total combinations processed: {model_count}")
print(f"Successful models: {successful_models}")
print(f"Failed models: {model_count - successful_models}")

# Print detailed summary
print("\nDETAILED RESULTS:")
print("-" * 60)
successful_results = []
for key, result in results.items():
    city, pollutant = key.split('_')
    if result['status'] == 'success':
        print(f"{city:8} | {pollutant:5} | Train MAE: {result['train_mae']:6.2f} | Test MAE: {result['test_mae']:6.2f} | Test RMSE: {result['test_rmse']:6.2f}")
        successful_results.append(result)
    elif result['status'] == 'no_data':
        print(f"{city:8} | {pollutant:5} | No data available")
    elif result['status'] == 'insufficient_data':
        print(f"{city:8} | {pollutant:5} | Insufficient data ({result.get('samples', 0)} samples)")
    elif result['status'] == 'error':
        print(f"{city:8} | {pollutant:5} | Error: {result['error'][:30]}...")
    else:
        print(f"{city:8} | {pollutant:5} | Status: {result['status']}")

# Calculate overall statistics
if successful_results:
    avg_test_mae = np.mean([r['test_mae'] for r in successful_results])
    avg_test_rmse = np.mean([r['test_rmse'] for r in successful_results])

    print(f"\nOVERALL PERFORMANCE:")
    print(f"Average Test MAE: {avg_test_mae:.2f}")
    print(f"Average Test RMSE: {avg_test_rmse:.2f}")
