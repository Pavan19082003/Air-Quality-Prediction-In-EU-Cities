# Real-Time Air Quality Prediction in European Cities

This repository contains my MSc thesis project focused on predicting **PM2.5,NO₂ and O₃ levels**
across major Five European cities using historical air quality and meteorological data.

## Project Overview
- Built a data forecasting pipeline for short-term air quality prediction
- Integrated real-time weather data using the Meteostat API
- Trained machine learning models to predict pollutant concentrations
- Visualized and served predictions using a Flask-based web application

## Data Sources
- Historical air quality data
- Meteorological data via Meteostat API
- Cities: Dublin, London, Paris, Berlin, Madrid
## Models
- Linear Regression (baseline)
- LightGBM (short-term forecasting)
- LSTM (sequence modeling)

## Results
- LightGBM performed best for 1–6 hour forecasts
- Captured diurnal pollution patterns
- Stable predictions across multiple EU cities

## Visual Outputs
See `/figures` for forecast plots and comparisons.

## Tech Stack
Python, Pandas, Scikit-learn, LightGBM, SQL, Flask, Meteostat API

## Project Structure
- `/notebooks` – exploration and experiments
- `/src` – data pipeline and modeling code

## Author
Pavan Janigala | MSc Data Science

