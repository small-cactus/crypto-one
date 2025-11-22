# Old Data Cleanup Summary

## What Was Cleaned Up

### 1. Old token_metrics Table
- **Status**: Renamed to `token_metrics_old_backup` (not deleted)
- **Reason**: Contains 44,772 rows of contaminated data where DexScreener metrics included future price movements
- **Data Range**: 2025-05-26 05:31:02 to 2025-05-26 18:20:34

### 2. Why The Old Data Cannot Be Used
The old `token_metrics` table contained:
- **RSI, MACD, trends** calculated by DexScreener at request time (includes future data)
- **Volume metrics** that incorporated trades after the buy time
- **Price changes** that leaked future information into training

### 3. New Clean Tables
- `token_metrics_fast`: Price-driven metrics computed from swap stream (no future data)
- `token_metrics_slow`: Fundamental metrics from DexScreener (liquidity, holders, etc.)

### 4. Actions Taken
1. ✅ Renamed old table to preserve data (in case needed for analysis)
2. ✅ Updated feature builder to use new tables
3. ✅ Verified no saved models exist that were trained on contaminated data
4. ⚠️ Monitor scripts still need updating (monitor_activity.py, test_system_health.py)

### 5. Recommendation
Once confident the new system is working correctly:
```sql
-- Drop the backup table after verification (maybe in a week)
DROP TABLE token_metrics_old_backup;
```

### 6. Data Loss Impact
- All historical token metrics need to be rebuilt from scratch
- The new system started collecting clean data as of 2025-05-26 18:22:00
- Feature coverage will be low initially but will improve over time 