# Predicting NYC Yellow Taxi Trip Duration

**Course:** CS281 Artificial Intelligence Lab, Open Ended Lab II

## 1. Problem and data

The goal is to predict how many minutes a taxi trip will take, using only information known at pickup. This is a regression problem.

We used all 2024 Yellow Taxi records from the NYC Taxi and Limousine Commission: 41,169,720 rows in 12 monthly files.

| Part | Months | Trips after cleaning |
|---|---|---|
| Train | January to October | 33,029,848 |
| Validation | November | 3,551,401 |
| Test | December | 3,562,038 |

We split by time, because a real system predicts future trips from past trips.

## 2. Exploratory data analysis

- The median training trip is 13.0 minutes and the mean is 16.7. Durations have a long right tail (skewness 2.21). After a log transform, skewness falls to 0.11.
- Demand is highest at 18:00. Median duration is longest in the early afternoon, mainly from Tuesday to Thursday.
- Median duration rose from 11.8 minutes in January to 14.0 in October.
- JFK Airport and Midtown Center are the busiest pickup zones.

![Trip duration](outputs/full/plots/02_duration_distribution.png)
![Weekday and hour](outputs/full/plots/04_weekday_hour_heatmap.png)

## 3. Preprocessing

**Cleaning.** We removed 2.5% of rows: trips under 1 minute (501,566), repeated records (482,622, mostly refunds), trips over 120 minutes (41,825) and wrong dates (420).

**Missing values.** `passenger_count` is missing in 9.94% of rows. We filled it with the training median (1) and added a column that marks the filled rows.

**Features.** There are 19: time of day, weekday, holiday, passenger count, vendor, airport and same-zone flags, zone IDs, and historical average durations for zone pairs.

**Scaling.** `StandardScaler` was fitted on training data only.

**Avoiding leakage.** We did not use fares, tips, totals, trip distance, payment type or rate code. Historical averages use training months only. For each training trip, its own month was left out of its average, so no trip helps to predict itself.

## 4. Models

All trained models predict log duration. Predictions are converted back to minutes before scoring.

1. **Median baseline:** always predicts 13.0 minutes
2. **Zone-pair history:** predicts the past average for the zone pair
3. **Linear Regression:** trained on a random 10 million rows to save memory
4. **XGBoost:** depth 10, learning rate 0.1, early stopping on November (best round 169)
5. **Neural network (PyTorch):** 32-number embeddings for pickup and dropoff zones, three hidden layers, mixed precision, best epoch chosen on November

## 5. Results

| Model | Val MAE | Test MAE | Test RMSE | Test R² | Training time (s) |
|---|---|---|---|---|---|
| Median baseline | 9.11 | 9.98 | 15.67 | -0.122 | 0.2 |
| Zone-pair history | 5.01 | 5.81 | 9.39 | 0.597 | not measured |
| Linear Regression | 4.24 | 5.01 | 8.10 | 0.700 | 1.6 (10M rows) |
| XGBoost | 4.04 | 4.87 | 7.81 | 0.722 | 8.5 |
| **Neural network** | **3.97** | **4.80** | **7.67** | **0.731** | 13.9 |

MAE and RMSE are in minutes. XGBoost and the neural network were trained on a GPU.

![Model comparison](outputs/full/plots/10_model_comparison.png)

## 6. Discussion

- **The neural network was best**, but its MAE is only about 4% lower than Linear Regression's. Good historical features did much of the work.
- **All models were worse in December than in November.** December trips were longer (18.2 minutes on average, against 16.7 in training).
- **The best model predicts 2.7 minutes too low on average in December.** Longer December trips and training on log duration are the likely causes.
- **Long trips are hardest.** MAE is 20.8 minutes for trips of 60 to 120 minutes, and 1.9 minutes for trips of 5 to 10 minutes.
- **Hour matters.** MAE is 6.2 minutes at 16:00 and 2.4 minutes at 02:00. Among large zones, the JFK (8.7) and LaGuardia (8.6) errors are high.
- **More rows helped only a little.** XGBoost's validation MAE was 4.063 with 1 million rows and 4.036 with 33 million. The historical averages used all training months in both cases.
- **GPU speed.** XGBoost on 5 million rows took 1.1 s on the GPU and 13.1 s on the CPU, about 12 times faster (one run each).

![Error analysis](outputs/full/plots/12_error_analysis.png)
![Feature importance](outputs/full/plots/13_shap_importance.png)

## 7. Limitations and future work

We have no weather, traffic or event data, and we assume that the destination is known at pickup. We tested on one month only, and it is a holiday month. The models were not heavily tuned. Next steps could be adding weather data, updating the historical averages every month, and testing on several months.

## 8. Conclusion

Using only pickup-time information, the neural network predicted December trip durations with an average error of 4.80 minutes. This is 52% lower than the median baseline. Historical zone-pair averages were the most useful information, and long trips remain the main weakness.
