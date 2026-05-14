# Import Library Module
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import QuantileRegressor




# Datasets Loading


weather = pd.read_csv('C:/Users/user/Downloads/archive (4)/Plant_1_Weather_Sensor_Data.csv')
generation = pd.read_csv('C:/Users/user/Downloads/archive (4)/Plant_1_Generation_Data.csv')

weather['DATE_TIME'] = pd.to_datetime(weather['DATE_TIME'])
generation['DATE_TIME'] = pd.to_datetime(generation['DATE_TIME'], dayfirst=True)

gen_agg = generation.groupby('DATE_TIME')['AC_POWER'].sum().reset_index()
gen_agg.columns = ['DATE_TIME', 'total_ac_power']


df = pd.merge(weather, gen_agg, on='DATE_TIME', how='inner')
df = df.sort_values('DATE_TIME').reset_index(drop=True)

df['hour'] = df['DATE_TIME'].dt.hour + df['DATE_TIME'].dt.minute / 60
df['pv_output'] = df['total_ac_power'] / df['total_ac_power'].max()





# Feature Preparation

X = df[['hour', 'IRRADIATION', 'AMBIENT_TEMPERATURE']].values
y = df['pv_output'].values



# Train-test split based on time order

split_index = int(len(df) * 0.8)

X_train = X[:split_index]
X_test = X[split_index:]

y_train = y[:split_index]
y_test = y[split_index:]

print("Training samples:", len(X_train))
print("Test samples:", len(X_test))

X_train_final = X_train
X_test_final = X_test




# Error Calculation
def pinball_loss(y_true, y_pred, quantile):
    errors = y_true - y_pred
    loss = np.where(errors >= 0, quantile * errors, (quantile - 1) * errors)
    return np.mean(loss)




#Fitting Model
quantiles = [0.1, 0.5,0.9]
models = {}

for q in quantiles:
    model = QuantileRegressor(quantile=q, alpha=0, solver='highs')
    model.fit(X_train_final, y_train)
    models[q] = model
    print(f"Trained model for quantile {q}")


predictions = {}

for q in quantiles:
    predictions[q] = models[q].predict(X_test_final)

print("Predictions for q=0.5 (median):")
print(predictions[0.5].round(3))


# plot

test_df = df.iloc[split_index:].copy()

one_day = test_df[test_df['DATE_TIME'].dt.date == test_df['DATE_TIME'].dt.date.unique()[0]]
X_one = one_day[['hour', 'IRRADIATION', 'AMBIENT_TEMPERATURE']].values
y_one = one_day['pv_output'].values

pred_low_one = models[0.1].predict(X_one)
pred_mid_one = models[0.5].predict(X_one)
pred_high_one = models[0.9].predict(X_one)

hours_one = one_day['hour'].values

plt.figure(figsize=(12, 5))
plt.fill_between(hours_one, pred_low_one, pred_high_one, alpha=0.3, color='orange', label='80% prediction interval')
plt.plot(hours_one, pred_mid_one, color='blue', linewidth=2, label='Median forecast (q0.5)')
plt.scatter(hours_one, y_one, color='black', s=20, label='Actual PV output')
plt.xlabel('Hour of Day')
plt.ylabel('PV Output (normalized)')
plt.title('Probabilistic PV Forecasting')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# Evaluation
for q in quantiles:
    score = pinball_loss(y_test, predictions[q], q)
    print(f"Pinball loss for q={q}: {score:.4f}")

inside = np.sum((y_test >= predictions[0.1]) & (y_test <= predictions[0.9]))
coverage = inside / len(y_test) * 100
print(f"Coverage: {coverage:.1f}%")


