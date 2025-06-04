# FOREVER Price Worker (Standalone Infinite Labeling)

## Overview

This mode runs the price worker in a **standalone, infinite loop** (no coordinator), labeling swaps as fast as possible, forever. It is designed for maximum throughput and reliability, with robust logging and auto-restart on errors.

---

## How to Run

Activate your virtual environment and ensure all environment variables are set (see below):

```bash
source venv/bin/activate
export $(grep -v '^#' .env | xargs)
export PYTHONPATH=$(pwd)
python3 -u crypto_pipeline/collector/price_worker.py --forever | tee forever_worker.log
```

- All output will be logged to `forever_worker.log`.
- The worker will **never stop** unless killed (Ctrl+C or `pkill -f price_worker.py`).
- If an error occurs, it will log the error, wait 5 seconds, and restart automatically.

---

## What It Does

- Continuously runs `price_worker_on_chain_analysis()` in an infinite loop.
- Processes and labels swaps as fast as possible, using all available API and DB throughput.
- Logs every action, error, and status update to both the console and the log file.
- No coordinator logic, no distributed assignment—just pure, non-stop labeling.

---

## Logging & Monitoring

- **All logs** (info, warnings, errors) are printed to the console and written to `forever_worker.log`.
- You can monitor progress in real time:
  ```bash
  tail -f forever_worker.log
  ```
- Look for lines like:
  - `[FOREVER MODE] Running price_worker_on_chain_analysis()`
  - `✅ Success! Transaction retrieved`
  - `❌ 401 ERROR - This is why price workers are failing!`
  - `[FOREVER MODE] Exception: ...`

---

## Troubleshooting

- **401/429 Errors:**
  - If you see repeated 401 or 429 errors, you are hitting API rate limits or have an invalid API key.
  - Lower the rate limiter in the code if needed, or check your API key status.
- **DB Connection Issues:**
  - Ensure your `DB_URL` is correct and the database is running.
- **Environment Variables:**
  - Make sure `.env` contains `DB_URL`, `HELIUS_API_KEY`, and `HELIUS_RPC_URL`.
- **Auto-Restart:**
  - The script will auto-restart after any error, with a 5-second delay.

---

## Usage Tips

- For **maximum speed**, run on a machine with a fast network and SSD.
- To **scale up**, run multiple instances (each in its own shell, with its own log file).
- To **stop**, use `Ctrl+C` or `pkill -f price_worker.py`.

---

## Example Command

```bash
python3 -u crypto_pipeline/collector/price_worker.py --forever | tee forever_worker.log
```

---

## Comments & Logging

- The code is heavily commented and logs every step.
- If you need even more logging, increase the logging level in the script.
- All exceptions are logged with stack traces for easy debugging.

---

## Questions?

- Check the logs first!
- If you need to debug further, add more print/logging statements in `main_forever()` or `price_worker_on_chain_analysis()`.

---

## Combined Forever Mode (Recommended)

**New!** You can now run a single process that does BOTH annotation (phase 1) and labeling (phase 2) forever, at a safe rate limit.

### How to Run

```bash
source venv/bin/activate
export $(grep -v '^#' .env | xargs)
export PYTHONPATH=$(pwd)
python3 -u crypto_pipeline/collector/price_worker.py --combined-forever | tee combined_forever_worker.log
```

- This mode will:
  - Annotate up to **10 swaps per second** (using the Helius API, respecting rate limits)
  - Immediately pair and label all wallet/token pairs with new data
  - Log all actions to `combined_forever_worker.log`
  - Run forever, auto-restarting on errors

### Why Use This Mode?
- **End-to-end labeling:** No need to run two separate scripts.
- **Safe:** Never exceeds 10 Helius API calls per second.
- **Efficient:** Uses a single DB pool and HTTP session for both phases.
- **Robust:** Logs everything, auto-restarts on error.

### Monitoring & Troubleshooting
- Monitor logs: `tail -f combined_forever_worker.log`
- Look for lines like:
  - `✅ Annotated swap id=...`
  - `✅ Stored paired trade: ...`
  - `⏩ Skipping invalid pair: ...`
- If you see repeated failures, check your DB and API credentials.
- If you see 0s for ROI, check that `price_in_sol` is being filled with real values.

### Comments
- **Rate limiting:** The script uses an `AsyncLimiter` to ensure no more than 10 swaps are annotated per second, matching the safe Helius API rate.
- **Labeling:** After each annotation batch, all wallet/token pairs with new data are immediately paired and labeled.
- **Auto-restart:** If the process crashes, it will auto-restart after a short delay. 