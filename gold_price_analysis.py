"""
Gold Price Time Series Analysis
Following the Model Deployment Steps:
1. Data Collection
2. Exploratory Data Analysis
3. Dealing with Missing Values
4. Check Stationarity (ADF test)
5. Transformations if needed
6. Check Seasonality
7. ACF, PACF plots
8. Identify AR, MA, ARMA, ARIMA, SARIMA model
9. Identify Lags
10. AIC and BIC Criteria
11. Deploy the Model
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Statistical tests
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose

# Models
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox

# Metrics
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*80)
print(" GOLD PRICE TIME SERIES ANALYSIS ".center(80, "="))
print("="*80)

# ============================================================================
# STEP 1: DATA COLLECTION
# ============================================================================
print("\n" + "="*80)
print(" STEP 1: DATA COLLECTION ".center(80))
print("="*80)

df = pd.read_csv('Gold Price.csv')
print(f"\nData loaded successfully!")
print(f"Dataset shape: {df.shape}")
print(f"\nFirst few rows:")
print(df.head())
print(f"\nColumn names: {df.columns.tolist()}")
print(f"\nData types:\n{df.dtypes}")

# Convert Date column to datetime
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date')
df.set_index('Date', inplace=True)

print(f"\nDate range: {df.index.min()} to {df.index.max()}")
print(f"Total observations: {len(df)}")

# ============================================================================
# STEP 2: EXPLORATORY DATA ANALYSIS
# ============================================================================
print("\n" + "="*80)
print(" STEP 2: EXPLORATORY DATA ANALYSIS ".center(80))
print("="*80)

# Descriptive Statistics
print("\nDescriptive Statistics:")
print(df.describe())

print("\nDetailed Statistics for Price:")
print(f"Mean: {df['Price'].mean():.2f}")
print(f"Median: {df['Price'].median():.2f}")
print(f"Standard Deviation: {df['Price'].std():.2f}")
print(f"Variance: {df['Price'].var():.2f}")
print(f"Skewness: {df['Price'].skew():.4f}")
print(f"Kurtosis: {df['Price'].kurtosis():.4f}")

# Create visualizations
fig = plt.figure(figsize=(16, 12))

# 1. Line Graph (Time Series Plot)
ax1 = plt.subplot(3, 3, 1)
df['Price'].plot(ax=ax1, linewidth=1.5, color='darkblue')
ax1.set_title('Gold Price Over Time', fontsize=12, fontweight='bold')
ax1.set_xlabel('Date')
ax1.set_ylabel('Price')
ax1.grid(True, alpha=0.3)

# 2. Scatter Plot
ax2 = plt.subplot(3, 3, 2)
ax2.scatter(range(len(df)), df['Price'], alpha=0.5, s=10, color='darkgreen')
ax2.set_title('Scatter Plot of Gold Price', fontsize=12, fontweight='bold')
ax2.set_xlabel('Index')
ax2.set_ylabel('Price')
ax2.grid(True, alpha=0.3)

# 3. Histogram
ax3 = plt.subplot(3, 3, 3)
ax3.hist(df['Price'], bins=50, edgecolor='black', alpha=0.7, color='orange')
ax3.set_title('Distribution of Gold Price', fontsize=12, fontweight='bold')
ax3.set_xlabel('Price')
ax3.set_ylabel('Frequency')
ax3.grid(True, alpha=0.3)

# 4. QQ Plot
ax4 = plt.subplot(3, 3, 4)
stats.probplot(df['Price'], dist="norm", plot=ax4)
ax4.set_title('Q-Q Plot', fontsize=12, fontweight='bold')
ax4.grid(True, alpha=0.3)

# 5. Box Plot
ax5 = plt.subplot(3, 3, 5)
ax5.boxplot(df['Price'], vert=True)
ax5.set_title('Box Plot of Gold Price', fontsize=12, fontweight='bold')
ax5.set_ylabel('Price')
ax5.grid(True, alpha=0.3)

# 6. Moving Averages
ax6 = plt.subplot(3, 3, 6)
df['Price'].plot(ax=ax6, label='Original', linewidth=1, alpha=0.7)
df['Price'].rolling(window=7).mean().plot(ax=ax6, label='7-day MA', linewidth=1.5)
df['Price'].rolling(window=30).mean().plot(ax=ax6, label='30-day MA', linewidth=1.5)
ax6.set_title('Price with Moving Averages', fontsize=12, fontweight='bold')
ax6.set_xlabel('Date')
ax6.set_ylabel('Price')
ax6.legend()
ax6.grid(True, alpha=0.3)

# 7. Correlation Heatmap
ax7 = plt.subplot(3, 3, 7)
corr_matrix = df[['Price', 'Open', 'High', 'Low', 'Volume']].corr()
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', ax=ax7, 
            cbar_kws={'shrink': 0.8})
ax7.set_title('Correlation Heatmap', fontsize=12, fontweight='bold')

# 8. Volume over Time
ax8 = plt.subplot(3, 3, 8)
df['Volume'].plot(ax=ax8, linewidth=1, color='purple', alpha=0.7)
ax8.set_title('Trading Volume Over Time', fontsize=12, fontweight='bold')
ax8.set_xlabel('Date')
ax8.set_ylabel('Volume')
ax8.grid(True, alpha=0.3)

# 9. Price Change %
ax9 = plt.subplot(3, 3, 9)
df['Chg%'].plot(ax=ax9, linewidth=0.8, color='red', alpha=0.7)
ax9.axhline(y=0, color='black', linestyle='--', linewidth=1)
ax9.set_title('Daily Price Change %', fontsize=12, fontweight='bold')
ax9.set_xlabel('Date')
ax9.set_ylabel('Change %')
ax9.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('01_exploratory_data_analysis.png', dpi=300, bbox_inches='tight')
print("\n✓ Exploratory Data Analysis plots saved as '01_exploratory_data_analysis.png'")

# ============================================================================
# STEP 3: DEALING WITH MISSING VALUES
# ============================================================================
print("\n" + "="*80)
print(" STEP 3: DEALING WITH MISSING VALUES ".center(80))
print("="*80)

print("\nMissing Values Count:")
missing_values = df.isnull().sum()
print(missing_values)

total_missing = missing_values.sum()
if total_missing > 0:
    print(f"\n⚠ Total missing values: {total_missing}")
    print("\nHandling missing values...")
    # Forward fill then backward fill
    df = df.fillna(method='ffill').fillna(method='bfill')
    print("✓ Missing values handled using forward and backward fill")
else:
    print("\n✓ No missing values found!")

# ============================================================================
# STEP 4: CHECK STATIONARITY - ADF TEST
# ============================================================================
print("\n" + "="*80)
print(" STEP 4: STATIONARITY TEST (ADF Test) ".center(80))
print("="*80)

def adf_test(series, name=''):
    """Perform Augmented Dickey-Fuller test"""
    result = adfuller(series.dropna(), autolag='AIC')
    print(f'\nADF Test Results for {name}:')
    print(f'ADF Statistic: {result[0]:.6f}')
    print(f'p-value: {result[1]:.6f}')
    print(f'Critical Values:')
    for key, value in result[4].items():
        print(f'\t{key}: {value:.3f}')
    
    if result[1] <= 0.05:
        print(f"✓ Series is STATIONARY (p-value = {result[1]:.6f} <= 0.05)")
        return True
    else:
        print(f"✗ Series is NON-STATIONARY (p-value = {result[1]:.6f} > 0.05)")
        return False

is_stationary = adf_test(df['Price'], 'Original Price')

# ============================================================================
# STEP 5: TRANSFORMATIONS IF NEEDED
# ============================================================================
print("\n" + "="*80)
print(" STEP 5: TRANSFORMATIONS ".center(80))
print("="*80)

# Calculate returns and differences
df['Returns'] = df['Price'].pct_change()
df['Diff_1'] = df['Price'].diff()
df['Diff_2'] = df['Price'].diff().diff()
df['Log_Price'] = np.log(df['Price'])
df['Log_Returns'] = np.log(df['Price']).diff()

# Test different transformations
fig, axes = plt.subplots(3, 2, figsize=(14, 10))

transformations = [
    ('Original Price', df['Price']),
    ('First Difference', df['Diff_1']),
    ('Second Difference', df['Diff_2']),
    ('Returns', df['Returns']),
    ('Log Price', df['Log_Price']),
    ('Log Returns', df['Log_Returns'])
]

for idx, (name, series) in enumerate(transformations):
    ax = axes[idx // 2, idx % 2]
    series.plot(ax=ax, linewidth=1)
    ax.set_title(name, fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.set_xlabel('Date')
    ax.set_ylabel('Value')

plt.tight_layout()
plt.savefig('02_transformations.png', dpi=300, bbox_inches='tight')
print("\n✓ Transformation plots saved as '02_transformations.png'")

# Test stationarity of transformations
print("\nTesting Stationarity of Transformations:")
print("-" * 80)
adf_test(df['Diff_1'].dropna(), 'First Difference')
print("-" * 80)
adf_test(df['Log_Returns'].dropna(), 'Log Returns')
print("-" * 80)

# Choose the best transformation for modeling
if is_stationary:
    working_series = df['Price']
    d_value = 0
    print("\n✓ Using original series (already stationary)")
else:
    working_series = df['Price']  # ARIMA will handle differencing
    d_value = 1
    print("\n✓ Will use differencing parameter d=1 in ARIMA")

# ============================================================================
# STEP 6: SEASONALITY CHECK AND DECOMPOSITION
# ============================================================================
print("\n" + "="*80)
print(" STEP 6: SEASONALITY CHECK AND DECOMPOSITION ".center(80))
print("="*80)

# Seasonal Decomposition
print("\nPerforming Seasonal Decomposition (additive)...")
decomposition = seasonal_decompose(df['Price'], model='additive', period=30)

fig, axes = plt.subplots(4, 1, figsize=(14, 10))

df['Price'].plot(ax=axes[0], linewidth=1)
axes[0].set_title('Original Time Series', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Price')
axes[0].grid(True, alpha=0.3)

decomposition.trend.plot(ax=axes[1], linewidth=1, color='orange')
axes[1].set_title('Trend Component', fontsize=12, fontweight='bold')
axes[1].set_ylabel('Trend')
axes[1].grid(True, alpha=0.3)

decomposition.seasonal.plot(ax=axes[2], linewidth=1, color='green')
axes[2].set_title('Seasonal Component', fontsize=12, fontweight='bold')
axes[2].set_ylabel('Seasonal')
axes[2].grid(True, alpha=0.3)

decomposition.resid.plot(ax=axes[3], linewidth=1, color='red')
axes[3].set_title('Residual Component', fontsize=12, fontweight='bold')
axes[3].set_ylabel('Residual')
axes[3].set_xlabel('Date')
axes[3].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('03_seasonal_decomposition.png', dpi=300, bbox_inches='tight')
print("✓ Seasonal decomposition plot saved as '03_seasonal_decomposition.png'")

# Check for seasonality
seasonal_strength = decomposition.seasonal.std() / df['Price'].std()
print(f"\nSeasonal Strength: {seasonal_strength:.4f}")
if seasonal_strength > 0.1:
    print("✓ Significant seasonality detected - consider SARIMA model")
    use_seasonal = True
else:
    print("✓ No significant seasonality - ARIMA model is sufficient")
    use_seasonal = False

# ============================================================================
# STEP 7: ACF AND PACF PLOTS
# ============================================================================
print("\n" + "="*80)
print(" STEP 7: ACF AND PACF PLOTS ".center(80))
print("="*80)

# Use differenced series for ACF/PACF
diff_series = df['Price'].diff().dropna()

fig, axes = plt.subplots(2, 2, figsize=(14, 8))

# ACF and PACF of original price
plot_acf(df['Price'].dropna(), lags=40, ax=axes[0, 0])
axes[0, 0].set_title('ACF - Original Price', fontsize=12, fontweight='bold')
axes[0, 0].grid(True, alpha=0.3)

plot_pacf(df['Price'].dropna(), lags=40, ax=axes[0, 1])
axes[0, 1].set_title('PACF - Original Price', fontsize=12, fontweight='bold')
axes[0, 1].grid(True, alpha=0.3)

# ACF and PACF of differenced series
plot_acf(diff_series, lags=40, ax=axes[1, 0])
axes[1, 0].set_title('ACF - First Difference', fontsize=12, fontweight='bold')
axes[1, 0].grid(True, alpha=0.3)

plot_pacf(diff_series, lags=40, ax=axes[1, 1])
axes[1, 1].set_title('PACF - First Difference', fontsize=12, fontweight='bold')
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('04_acf_pacf_plots.png', dpi=300, bbox_inches='tight')
print("✓ ACF and PACF plots saved as '04_acf_pacf_plots.png'")

# ============================================================================
# STEP 8 & 9: IDENTIFY MODEL TYPE AND LAGS
# ============================================================================
print("\n" + "="*80)
print(" STEP 8 & 9: MODEL IDENTIFICATION AND LAG SELECTION ".center(80))
print("="*80)

print("\nAnalyzing ACF and PACF patterns...")
print("\nGuidelines:")
print("- AR model: PACF cuts off, ACF decays")
print("- MA model: ACF cuts off, PACF decays")
print("- ARMA model: Both ACF and PACF decay")
print("- ARIMA: ARMA on differenced data")

# Calculate ACF and PACF values
acf_values = acf(diff_series, nlags=40)
pacf_values = pacf(diff_series, nlags=40)

# Count significant lags (beyond 95% confidence)
conf_interval = 1.96 / np.sqrt(len(diff_series))
significant_acf = np.sum(np.abs(acf_values[1:]) > conf_interval)
significant_pacf = np.sum(np.abs(pacf_values[1:]) > conf_interval)

print(f"\nSignificant ACF lags: {significant_acf}")
print(f"Significant PACF lags: {significant_pacf}")

# ============================================================================
# STEP 10: MODEL SELECTION USING AIC AND BIC
# ============================================================================
print("\n" + "="*80)
print(" STEP 10: MODEL SELECTION (AIC & BIC Criteria) ".center(80))
print("="*80)

# Split data into train and test
train_size = int(len(df) * 0.8)
train = df['Price'][:train_size]
test = df['Price'][train_size:]

print(f"\nTrain set size: {len(train)}")
print(f"Test set size: {len(test)}")

# Grid search for best ARIMA parameters
print("\nSearching for optimal ARIMA parameters...")
print("Testing combinations of p, d, q in range (0-5, 0-2, 0-5)...")

best_aic = np.inf
best_bic = np.inf
best_order = None
best_model = None

results_list = []

# Test different combinations
p_range = range(0, 6)
d_range = range(0, 3)
q_range = range(0, 6)

for p in p_range:
    for d in d_range:
        for q in q_range:
            try:
                model = ARIMA(train, order=(p, d, q))
                fitted_model = model.fit()
                
                results_list.append({
                    'p': p, 'd': d, 'q': q,
                    'AIC': fitted_model.aic,
                    'BIC': fitted_model.bic
                })
                
                if fitted_model.aic < best_aic:
                    best_aic = fitted_model.aic
                    best_bic = fitted_model.bic
                    best_order = (p, d, q)
                    best_model = fitted_model
                    
            except:
                continue

# Display top 10 models
results_df = pd.DataFrame(results_list).sort_values('AIC').head(10)
print("\nTop 10 Models by AIC:")
print(results_df.to_string(index=False))

print(f"\n{'='*80}")
print(f"BEST MODEL: ARIMA{best_order}")
print(f"AIC: {best_aic:.2f}")
print(f"BIC: {best_bic:.2f}")
print(f"{'='*80}")

# If seasonality was detected, try SARIMA
if use_seasonal:
    print("\nTrying SARIMA models with seasonal component (m=30)...")
    best_sarima_aic = np.inf
    best_sarima_order = None
    best_sarima_seasonal = None
    best_sarima_model = None
    
    for p in range(0, 3):
        for d in range(0, 2):
            for q in range(0, 3):
                for P in range(0, 2):
                    for D in range(0, 2):
                        for Q in range(0, 2):
                            try:
                                model = SARIMAX(train, 
                                              order=(p, d, q),
                                              seasonal_order=(P, D, Q, 30))
                                fitted = model.fit(disp=False)
                                
                                if fitted.aic < best_sarima_aic:
                                    best_sarima_aic = fitted.aic
                                    best_sarima_order = (p, d, q)
                                    best_sarima_seasonal = (P, D, Q, 30)
                                    best_sarima_model = fitted
                            except:
                                continue
    
    if best_sarima_model is not None:
        print(f"\nBEST SARIMA MODEL: SARIMA{best_sarima_order}x{best_sarima_seasonal}")
        print(f"AIC: {best_sarima_aic:.2f}")
        
        # Compare ARIMA vs SARIMA
        if best_sarima_aic < best_aic:
            print("\n✓ SARIMA model is better - using SARIMA for deployment")
            best_model = best_sarima_model
            best_order = f"SARIMA{best_sarima_order}x{best_sarima_seasonal}"
        else:
            print("\n✓ ARIMA model is better - using ARIMA for deployment")
            best_order = f"ARIMA{best_order}"
    else:
        best_order = f"ARIMA{best_order}"
else:
    best_order = f"ARIMA{best_order}"

# ============================================================================
# STEP 11: DEPLOY THE MODEL
# ============================================================================
print("\n" + "="*80)
print(" STEP 11: MODEL DEPLOYMENT ".center(80))
print("="*80)

print(f"\nDeploying {best_order} model...")
print("\nModel Summary:")
print(best_model.summary())

# Make predictions
predictions = best_model.forecast(steps=len(test))
train_predictions = best_model.fittedvalues

# Calculate metrics
mse = mean_squared_error(test, predictions)
rmse = np.sqrt(mse)
mae = mean_absolute_error(test, predictions)
mape = mean_absolute_percentage_error(test, predictions) * 100

print("\n" + "="*80)
print(" MODEL PERFORMANCE METRICS ".center(80))
print("="*80)
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Mean Absolute Percentage Error (MAPE): {mape:.2f}%")

# Residual Analysis
residuals = best_model.resid

print("\n" + "="*80)
print(" RESIDUAL DIAGNOSTICS ".center(80))
print("="*80)
print(f"Mean of Residuals: {residuals.mean():.6f}")
print(f"Std of Residuals: {residuals.std():.6f}")

# Ljung-Box test for residuals
lb_test = acorr_ljungbox(residuals, lags=[10, 20, 30], return_df=True)
print("\nLjung-Box Test Results:")
print(lb_test)

# Plotting results
fig = plt.figure(figsize=(16, 12))

# 1. Actual vs Predicted (Train)
ax1 = plt.subplot(3, 2, 1)
train.plot(ax=ax1, label='Actual', linewidth=1.5)
train_predictions.plot(ax=ax1, label='Predicted', linewidth=1.5, alpha=0.7)
ax1.set_title('Training Set: Actual vs Predicted', fontsize=12, fontweight='bold')
ax1.set_xlabel('Date')
ax1.set_ylabel('Price')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 2. Actual vs Predicted (Test)
ax2 = plt.subplot(3, 2, 2)
test.plot(ax=ax2, label='Actual', linewidth=1.5)
pd.Series(predictions, index=test.index).plot(ax=ax2, label='Predicted', 
                                               linewidth=1.5, alpha=0.7)
ax2.set_title('Test Set: Actual vs Predicted', fontsize=12, fontweight='bold')
ax2.set_xlabel('Date')
ax2.set_ylabel('Price')
ax2.legend()
ax2.grid(True, alpha=0.3)

# 3. Full Series with Forecast
ax3 = plt.subplot(3, 2, 3)
df['Price'].plot(ax=ax3, label='Actual', linewidth=1.5)
pd.Series(predictions, index=test.index).plot(ax=ax3, label='Forecast', 
                                               linewidth=1.5, color='red')
ax3.set_title('Complete Series with Forecast', fontsize=12, fontweight='bold')
ax3.set_xlabel('Date')
ax3.set_ylabel('Price')
ax3.legend()
ax3.grid(True, alpha=0.3)

# 4. Residuals
ax4 = plt.subplot(3, 2, 4)
residuals.plot(ax=ax4, linewidth=1, color='red', alpha=0.7)
ax4.axhline(y=0, color='black', linestyle='--', linewidth=1)
ax4.set_title('Residuals', fontsize=12, fontweight='bold')
ax4.set_xlabel('Date')
ax4.set_ylabel('Residual')
ax4.grid(True, alpha=0.3)

# 5. Residuals Distribution
ax5 = plt.subplot(3, 2, 5)
ax5.hist(residuals, bins=50, edgecolor='black', alpha=0.7, color='skyblue')
ax5.set_title('Residuals Distribution', fontsize=12, fontweight='bold')
ax5.set_xlabel('Residual')
ax5.set_ylabel('Frequency')
ax5.grid(True, alpha=0.3)

# 6. QQ Plot of Residuals
ax6 = plt.subplot(3, 2, 6)
stats.probplot(residuals, dist="norm", plot=ax6)
ax6.set_title('Q-Q Plot of Residuals', fontsize=12, fontweight='bold')
ax6.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('05_model_deployment_results.png', dpi=300, bbox_inches='tight')
print("\n✓ Model deployment results saved as '05_model_deployment_results.png'")

# Future Forecast
print("\n" + "="*80)
print(" FUTURE FORECAST ".center(80))
print("="*80)

# Retrain on full data
final_model = ARIMA(df['Price'], order=best_order if isinstance(best_order, tuple) else (1,1,1))
final_fitted = final_model.fit()

# Forecast next 30 days
future_steps = 30
future_forecast = final_fitted.forecast(steps=future_steps)
future_dates = pd.date_range(start=df.index[-1], periods=future_steps+1, freq='D')[1:]

# Plot future forecast
plt.figure(figsize=(14, 6))
df['Price'].tail(180).plot(label='Historical', linewidth=1.5)
pd.Series(future_forecast, index=future_dates).plot(label='30-Day Forecast', 
                                                     linewidth=2, color='red')
plt.title(f'{best_order} - 30 Day Gold Price Forecast', fontsize=14, fontweight='bold')
plt.xlabel('Date')
plt.ylabel('Price')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('06_future_forecast.png', dpi=300, bbox_inches='tight')
print("✓ Future forecast plot saved as '06_future_forecast.png'")

print("\nForecast for next 30 days:")
forecast_df = pd.DataFrame({
    'Date': future_dates,
    'Forecasted Price': future_forecast
})
print(forecast_df.to_string(index=False))

# Save forecast to CSV
forecast_df.to_csv('gold_price_forecast.csv', index=False)
print("\n✓ Forecast saved to 'gold_price_forecast.csv'")

# Save model summary to file
with open('model_summary.txt', 'w') as f:
    f.write("="*80 + "\n")
    f.write(" GOLD PRICE TIME SERIES ANALYSIS - MODEL SUMMARY ".center(80) + "\n")
    f.write("="*80 + "\n\n")
    f.write(f"Best Model: {best_order}\n")
    f.write(f"AIC: {best_aic:.2f}\n")
    f.write(f"BIC: {best_bic:.2f}\n\n")
    f.write("Performance Metrics:\n")
    f.write(f"  RMSE: {rmse:.2f}\n")
    f.write(f"  MAE: {mae:.2f}\n")
    f.write(f"  MAPE: {mape:.2f}%\n\n")
    f.write(str(best_model.summary()))

print("\n✓ Model summary saved to 'model_summary.txt'")

print("\n" + "="*80)
print(" ANALYSIS COMPLETE! ".center(80, "="))
print("="*80)
print("\nGenerated Files:")
print("  1. 01_exploratory_data_analysis.png")
print("  2. 02_transformations.png")
print("  3. 03_seasonal_decomposition.png")
print("  4. 04_acf_pacf_plots.png")
print("  5. 05_model_deployment_results.png")
print("  6. 06_future_forecast.png")
print("  7. gold_price_forecast.csv")
print("  8. model_summary.txt")
print("="*80)
