# Store Item Demand Forecasting

**Business Problem:** How do we forecast daily product demand across stores so managers don't run out of stock during peak days or waste perishable inventory when demand drops?

![Store Item Demand Forecasting](forecast_dashboard.png)

---

## 30-Second Project Summary
- **Data:** 5 years of daily sales (`2013-01-01` to `2017-12-31`, **913,000 rows**) across **10 stores** and **50 items** from the Kaggle *Store Item Demand Forecasting Challenge* (`0` missing values, `0` duplicates).
- **Approach:** Held out the final 3 months (**Oct–Dec 2017**, 46,000 rows) as a time-based validation set, built a simple **"Last Week's Sales" baseline** (`lag_7`), and compared it against a **Gradient Boosting (`HistGradientBoostingRegressor`)** model using calendar and recent lag/rolling features (`>= 7` days prior, zero data leakage).
- **Impact:** Reduced daily forecast error (**MAE**) from **9.08** units to **5.97** units—a **34.2% improvement** over the baseline.

---

## Results Comparison (Oct – Dec 2017)

| Model | MAE (Units Off / Day) | RMSE | Overall Error (WAPE) |
| :--- | :---: | :---: | :---: |
| **Baseline** (`Last Week's Sales`) | 9.08 | 12.05 | 16.60% |
| **Gradient Boosting ML** | **5.97** | **7.74** | **10.92%** |

### Monthly Breakdown (ML Model)
| Month | Avg Actual Sales | Avg Predicted Sales | Avg Error (MAE) |
| :--- | :---: | :---: | :---: |
| 2017-10 | 57.49 | 57.18 | 6.10 |
| 2017-11 | 61.92 | 61.68 | 6.33 |
| 2017-12 | 44.85 | 44.42 | 5.50 |

---

## Key Takeaways & Where the Model Struggles
1. **Why ML beats "Last Week's Sales" on inventory waste:** When overall demand drops sharply entering **December** (`61.92` avg units in Nov → `44.85` in Dec), the naive baseline keeps repeating late-November volumes for a full week—causing overstocking and waste—while the ML model uses calendar seasonality to adjust immediately.
2. **Where the model still struggles (Judgment):** The largest single-day misses occur during sudden spikes around holidays and unmodeled events (for example, `2017-12-22` actual `116` vs. predicted `78.27`, and `2017-12-30` actual `108` vs. predicted `70.12`). Because this dataset has **no holiday flags, promotional calendars, weather, or stockout logs**, the model cannot anticipate one-off promo or holiday surges.
3. **Next step for production:** Enrich the model with local holiday flags, planned promotional discounts, and safety-stock buffers around major holiday weeks.

---

## Project Structure & How to Run
- `01_baseline.py` — Evaluates the "Last Week's Sales" baseline on Oct–Dec 2017.
- `02_train_and_compare.py` — Builds calendar + lag features, trains `HistGradientBoostingRegressor`, and prints error comparisons.
- `03_visualize.py` — Generates `forecast_dashboard.png`.

```bash
pip install pandas numpy scikit-learn matplotlib
python 01_baseline.py
python 02_train_and_compare.py
python 03_visualize.py
```
