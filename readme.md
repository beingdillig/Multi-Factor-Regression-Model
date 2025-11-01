# 📈 Factor Attribution using Ridge Regression

This project demonstrates how to explain **stock market index growth** using multiple **economic factors**.  
We use **Ridge Regression** (a machine learning model) to find how much each factor contributes to the overall index return.

---

## 🚀 What This Project Does

1. **Generates sample data** for:

   - Index Return
   - CPI (Inflation)
   - Interest Rate
   - Oil Price
   - USD-INR Exchange Rate
   - VIX (Volatility Index)

2. **Trains a Ridge Regression model** to estimate how each factor affects the index return.

3. **Calculates average contributions** of each factor.

4. **Saves results** into:

   - `input.csv` → Generated dataset
   - `factor_attribution_summary.json` → Model results

5. **Visualizes** factor contributions over time using `matplotlib`.

6. **Makes a test prediction** for a sample data point (e.g., 2024-01-01).

---

## 🛠️ Requirements

Install dependencies before running:

````bash
pip install pandas numpy scikit-learn matplotlib


## Working Video of the project
``` https://www.loom.com/share/222c844bf96f4e9cb945c87a9934a2c1
````
