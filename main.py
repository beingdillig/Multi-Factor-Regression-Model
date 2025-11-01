import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

np.random.seed(42)
dates = pd.date_range('2023-01-01', '2024-12-31', freq='M')
n = len(dates)
data = pd.DataFrame({
    'Date': dates,
    'Index_Return': np.random.normal(0.0005, 0.001, n),
    'CPI': np.random.normal(0.0002, 0.0004, n),
    'Interest_Rate': np.random.normal(0.0001, 0.0003, n),
    'Oil_Price': np.random.normal(80, 4, n),
    'FX_USD_INR': np.random.normal(82, 0.6, n),
    'VIX': np.random.normal(15, 2, n)
})

data.to_csv("input.csv", index=False)

data = data.set_index('Date').dropna()
factors = ['CPI', 'Interest_Rate', 'Oil_Price', 'FX_USD_INR', 'VIX']

scaler = StandardScaler()
Xs = scaler.fit_transform(data[factors])
y = data['Index_Return']

model = Ridge(alpha=0.5)
model.fit(Xs, y)
coefs = model.coef_
intercept = float(model.intercept_)

avg_contrib = {}
for num in range(len(factors)):
    factor = factors[num]
    coef = coefs[num]
    mean_value = np.mean(data[factor])
    avg_contrib[factor] = coef * mean_value

total_return = float(np.mean(y))
explained = sum(avg_contrib.values())
residual = total_return - explained

factor_contributions_rounded = {}
for key, value in avg_contrib.items():
    factor_contributions_rounded[key] = value

output = {
    "total_index_return": total_return,
    "factor_contributions_avg": factor_contributions_rounded,
    "residual_avg_method": residual
}

with open("factor_attribution_summary.json", "w") as f:
    json.dump(output, f, indent=2)

print("📊 Factor Attribution Summary (avg method):")
print(f"Average Return (mean): {total_return}")
for factor, val in avg_contrib.items():
    print(f"  {factor} : {val}")
print(f"Residual (avg method) : {residual}")

contrib_df = pd.DataFrame(Xs, index=data.index, columns=factors)

for i, factor in enumerate(factors):
    contrib_df[factor] = contrib_df[factor] * coefs[i]

contrib_df['Intercept'] = intercept
contrib_df['Predicted_Return'] = contrib_df[factors].sum(axis=1) + contrib_df['Intercept']
contrib_df['Actual_Return'] = y
contrib_df['Residual'] = contrib_df['Actual_Return'] - contrib_df['Predicted_Return']

plt.figure(figsize=(14, 6))

contrib_df[factors].plot.area(ax=plt.gca(), stacked=False)

plt.plot(contrib_df.index, contrib_df['Predicted_Return'], color='red', label='Predicted Return')
plt.plot(contrib_df.index, contrib_df['Actual_Return'], color='black', label='Actual Return')

plt.title('Factor Contributions to Index Return Over Time')
plt.ylabel('Return (units)')
plt.xlabel('Date')
plt.legend()
plt.show()

test_data = pd.DataFrame([{
    'date': '2024-01-01',
    'Index_Return': 0.0005,
    'CPI': 0.0004,
    'Interest_Rate': 0.0003,
    'Oil_Price': 80,
    'FX_USD_INR': 82.5,
    'VIX': 12
}])

test_data = test_data.set_index('date').dropna()
test_factors = ['CPI', 'Interest_Rate', 'Oil_Price', 'FX_USD_INR', 'VIX']
scaled_test_data = scaler.transform(test_data[test_factors])  # ✅ not fit_transform
predictions = model.predict(scaled_test_data)
print("\n\n\n")
print("Predicted Value for the data on 2024-01-01 is : ", predictions)

