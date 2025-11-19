#!/usr/bin/env python3
"""
inspect_pipeline_full.py

– Loads crypto_pipeline/config.yaml
– Reports ROI distribution before & after a 300% cap
– Reports matched_trades class counts & percentages
– Searches train.py for checkpoint paths and infer_service.py for load paths
– Lists feature builder scripts
"""
import os, re, yaml, asyncio, asyncpg, importlib.util
from pathlib import Path
# =====================
# Load environment variables from .env using dotenv
# =====================
try:
    from dotenv import load_dotenv
    load_dotenv()
    print("[LOG] Loaded environment variables from .env using dotenv.")
except ImportError:
    print("[WARN] python-dotenv not installed. .env file will not be loaded.")

PROJECT = Path(__file__).parent.resolve()
CONFIG = PROJECT / "crypto_pipeline" / "config.yaml"
TRAIN = PROJECT / "crypto_pipeline" / "model" / "train.py"
INFER = PROJECT / "crypto_pipeline" / "model" / "infer_service.py"
FEATURES = list(PROJECT.rglob("crypto_pipeline/features/build_features.py"))
DB_URL = os.getenv("DB_URL")

def print_sec(title):
    print(f"\n===== {title} =====")

def inspect_config():
    print_sec("CONFIG.yaml")
    if CONFIG.exists():
        cfg = yaml.safe_load(CONFIG.read_text())
        for k,v in cfg.items():
            print(f"{k:20s}: {v}")
    else:
        print("✖ config.yaml not found.")

async def inspect_db():
    if not DB_URL:
        print("\n✖ DB_URL not set.")
        return
    conn = await asyncpg.connect(DB_URL)
    # ROI before cap
    print_sec("ROI DISTRIBUTION (matched_trades)")
    stats = await conn.fetchrow("""
      SELECT 
        min(roi_pct) AS min, 
        max(roi_pct) AS max, 
        count(*) FILTER (WHERE roi_pct > 3.0) AS over_cap,
        count(*) AS total
      FROM data_collection.matched_trades;
    """)
    print(f"Min ROI       : {stats['min']:.4f}")
    print(f"Max ROI       : {stats['max']:.4f}")
    print(f">300% ROI     : {stats['over_cap']} / {stats['total']}")
    # ROI after cap (simulate)
    print("\n— Simulating cap at 3.0:")
    cap_stats = await conn.fetchrow("""
      SELECT 
        min(GREATEST(LEAST(roi_pct,3.0), -1.0)) AS min,
        max(LEAST(roi_pct,3.0)) AS max
      FROM data_collection.matched_trades;
    """)
    print(f"Min(→clamped): {cap_stats['min']:.4f}")
    print(f"Max(→clamped): {cap_stats['max']:.4f}")

    # Class counts (original)
    print_sec("CLASS BALANCE (matched_trades)")
    rows = await conn.fetch("""
      SELECT label_3cls AS cls, count(*) AS cnt
        FROM data_collection.matched_trades
       GROUP BY cls
       ORDER BY cls;
    """)
    total = sum(r['cnt'] for r in rows)
    for r in rows:
        pct = r['cnt'] / total * 100
        print(f"Class {r['cls']:2d}: {r['cnt']:5d} ({pct:5.2f}%)")
    print(f"Total: {total}")

    # --- AUGMENTED CLASS BALANCE ---
    print_sec("CLASS BALANCE (matched_trades + AUGMENTED PAIRS)")
    # Dynamically import fetch_augmented_analytics from progress_monitor.py
    try:
        spec = importlib.util.spec_from_file_location("progress_monitor", str(PROJECT / "crypto_pipeline" / "collector" / "progress_monitor.py"))
        pm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pm)
        fetch_augmented_analytics = pm.fetch_augmented_analytics
        print("[LOG] Loaded fetch_augmented_analytics from progress_monitor.py")
        aug_stats = await fetch_augmented_analytics()
        # Count classes from simulated pairs
        win = aug_stats.get('simulated_wins', 0)
        loss = aug_stats.get('simulated_losses', 0)
        neutral = aug_stats.get('simulated_neutral', 0)
        total_aug = win + loss + neutral
        for cls, cnt in zip([1, 0, -1], [win, neutral, loss]):
            pct = (cnt / total_aug * 100) if total_aug else 0
            print(f"Class {cls:2d}: {cnt:5d} ({pct:5.2f}%)")
        print(f"Total (augmented): {total_aug}")
    except Exception as e:
        print(f"[ERROR] Could not load or run fetch_augmented_analytics: {e}")

    await conn.close()

def inspect_code_paths():
    print_sec("CHECKPOINT & LOAD PATHS")
    # train.py checkpoint save
    if TRAIN.exists():
        text = TRAIN.read_text()
        caps = re.findall(r"(save_dir|output_dir|checkpoint_dir)\s*=\s*['\"]([^'\"]+)['\"]", text)
        print("train.py checkpoint settings:")
        for var, path in caps:
            print(f"  {var:<12s}= {path}")
    else:
        print("✖ train.py not found.")

    # infer_service model load
    if INFER.exists():
        text = INFER.read_text()
        loads = re.findall(r"(load_from_checkpoint|torch\.load|from_pretrained)\(([^)]+)\)", text)
        print("\ninfer_service model load calls:")
        for call, args in loads:
            print(f"  {call}( {args} )")
    else:
        print("✖ infer_service.py not found.")

def inspect_features():
    print_sec("FEATURE BUILDER")
    if FEATURES:
        for f in FEATURES:
            print(f"  • {f.relative_to(PROJECT)}")
    else:
        print("✖ No build_features.py found.")

def main():
    inspect_config()
    asyncio.run(inspect_db())
    inspect_code_paths()
    inspect_features()

if __name__ == "__main__":
    main()