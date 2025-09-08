# Stock Price Prediction - Minor Project

## Files in this folder
1. stock_price_prediction.py
2. your_stock_data.csv

## How to run
Open terminal, navigate to this folder:
cd ~/Documents/Corizo/"Minor Project"

Run the script with:
python3 stock_price_prediction.py --csv your_stock_data.csv --future 5

Optional arguments:
--horizon : Number of days ahead to predict (default=1)
--train_size : Train fraction (default=0.8)
--future : Number of days to forecast recursively (default=5)

Outputs generated:
1. test_pred_vs_actual.png  -> Plot of actual vs predicted
2. future_forecast.csv      -> CSV with recursive future predictions
3. Printed metrics in terminal