#!/usr/bin/env python3
"""Run the built-in CRYPTO-ONE architecture demos from the repository root."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent

CHECKS = [
    (
        "Configuration presets",
        [sys.executable, "crypto_one_ft/features/models_september/quick_config_test.py"],
    ),
    (
        "BUY transformer sanity test",
        [sys.executable, "crypto_one_ft/features/models_september/transformer_model.py"],
    ),
    (
        "SELL transformer sanity test",
        [sys.executable, "crypto_one_ft/features/models_september/transformer_sell.py"],
    ),
]


def main() -> int:
    print("CRYPTO-ONE quick start", flush=True)
    print("=" * 72, flush=True)
    print("Running the repository's built-in architecture and configuration demos.\n", flush=True)

    for index, (label, command) in enumerate(CHECKS, start=1):
        print(f"[{index}/{len(CHECKS)}] {label}", flush=True)
        result = subprocess.run(command, cwd=ROOT)
        if result.returncode != 0:
            print(f"\n{label} failed with exit code {result.returncode}.", flush=True)
            return result.returncode
        print(flush=True)

    print("All quick-start checks completed successfully.", flush=True)
    print("Next paths:", flush=True)
    print("  - Feature builders: crypto_one_ft/features/models_september/feature_builder_15m_buy.py", flush=True)
    print("  - Training:         crypto_one_ft/features/models_september/train_model.py", flush=True)
    print("  - Live scoring:     crypto_one_ft/features/models_september/trading.py", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
