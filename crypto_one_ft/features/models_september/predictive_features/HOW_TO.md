# Feature Engineering Blueprint: Intraday Map Integration

**Objective:** Extend the input tensor from `[Batch, 60, 56]` to `[Batch, 60, 64]`.
**Crucial Constraint:** "Point-in-Time" generation. For every historical candle `t` in the context window, use ONLY the forecast data that was available at time `t`.

## 1. The Logic Loop (Conceptual)

For every `candle` in your dataset:
    1. Retrieve the `current_timestamp` of the candle.
    2. Query the `Statistical_Model` using ONLY data up to `current_timestamp`.
    3. Generate the `Forecast_Object` (Low Time, Peak Time, Bands, Confidence).
    4. Calculate the 8 new features below.
    5. Append to the existing 56 features.

---

## 2. The 8 New Features (Features 57-64)

### A. Global Regime (Context)
*Gives the Transformer permission to chase trends or fade ranges.*

**Feature 57: `Regime_Bias_Score`**
*   **Input:** `Forecast_Object.day_type` (String)
*   **Logic:**
    *   If "trend_up"   -> Return  1.0
    *   If "trend_down" -> Return -1.0
    *   If "range"      -> Return  0.0
    *   (Handle sub-types like "range_high" by adding small increments, e.g., 0.2, if desired)

**Feature 58: `Volatility_Context`**
*   **Input:** `Forecast_Object.vol_percentile` (Float)
*   **Logic:**
    *   Return Raw Value (0.0 to 1.0)
    *   *Note:* If value > 1.0 (outlier), clip to 1.0 or 1.1.

### B. Temporal Attention (The "Alarm Clock")
*Forces the model to pay attention as the critical time approaches.*

**Feature 59: `Inverse_Time_To_Low`**
*   **Input:** `Forecast_Object.low_time_center`, `current_timestamp`
*   **Logic:**
    *   `hours_diff` = Abs( `low_time_center` - `current_timestamp` ) in hours
    *   `value` = 1.0 / (1.0 + `hours_diff`)
*   **Result:**
    *   2 hours away -> ~0.33
    *   0 hours away -> 1.00 (Max Signal)

**Feature 60: `Inverse_Time_To_Peak`**
*   **Input:** `Forecast_Object.peak_time_center`, `current_timestamp`
*   **Logic:**
    *   `hours_diff` = Abs( `peak_time_center` - `current_timestamp` ) in hours
    *   `value` = 1.0 / (1.0 + `hours_diff`)

### C. Spatial Positioning (The "Valuation")
*Tells the model if the price is "cheap" relative to the daily structure, ignoring RSI/Bollingers.*

**Feature 61: `Low_Band_Z_Score`**
*   **Input:** `current_price`, `Forecast_Object.low_band_min`, `Forecast_Object.low_band_max`
*   **Logic:**
    *   `band_center` = (min + max) / 2
    *   `band_radius` = (max - min) / 2
    *   `value` = (`current_price` - `band_center`) / `band_radius`
*   **Result:**
    *   0.0  = Dead center of buy zone
    *   1.0  = Top edge of buy zone
    *   -1.0 = Bottom edge of buy zone
    *   > 2.0 = Far away from buy zone

**Feature 62: `Peak_Band_Z_Score`**
*   **Input:** `current_price`, `Forecast_Object.peak_band_min`, `Forecast_Object.peak_band_max`
*   **Logic:**
    *   Same math as above.
*   **Result:**
    *   Values near 0.0 imply we are at the Target Sell Zone.

### D. Reliability Gating (The "Switch")
*Tells the model when to trust Features 57-62 and when to ignore them.*

**Feature 63: `Forecast_Confidence`**
*   **Input:** `Forecast_Object.p_hit` (Probability of hit)
*   **Logic:**
    *   Return Raw Float (0.0 to 1.0)
    *   *Crucial:* The Transformer will learn to multiply other features by this weight implicitly.

**Feature 64: `Forecast_Stability_Delta`**
*   **Input:** `Forecast_Object(t).low_price`, `Forecast_Object(t - 4hours).low_price`
*   **Logic:**
    *   `delta` = Abs( `current_forecast_price` - `old_forecast_price` )
    *   `pct_change` = `delta` / `current_price`
    *   `value` = Clamp( `pct_change` * 100, 0.0, 5.0 )
*   **Result:**
    *   0.0 = Forecast has not changed (Very Reliable).
    *   High Value = Forecast is jumping around (Unreliable).

---

## 3. Implementation Notes

1.  **Concatenation:**
    *   Ensure these 8 values are calculated for **every single timestep** in the 60-candle sequence.
    *   Do not just calculate it for the last candle and broadcast it. The history matters.

2.  **Handling Missing Forecasts:**
    *   If the Intraday Map returns "No Forecast" (e.g., data error or too early in day):
        *   Set `Confidence` (Feat 63) to 0.0.
        *   Set `Z-Scores` (Feat 61, 62) to 0.0 (Neutral).
        *   Set `Regime` (Feat 57) to 0.0 (Range).

3.  **Training Dropout:**
    *   Inside your model training loop, apply `Dropout(p=0.2)` specifically to this slice of the input tensor `x[:, :, 56:]`.
    *   This prevents the model from breaking if the forecast server goes down.