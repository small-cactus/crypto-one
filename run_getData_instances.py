#!/usr/bin/env python3
"""
Script to launch 10 parallel instances of getData.py as separate processes.
- Uses subprocess to spawn each instance.
- Logs all actions, process starts, stops, and errors.
- Handles cleanup of all child processes on exit (SIGINT/SIGTERM).
- All stdout/stderr from children is streamed to the parent process output.
"""
import subprocess
import signal
import sys
import time
import logging
import os

# --- LOGGING SETUP ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger("run_getData_instances")
logger.info('Logger initialized for run_getData_instances.py. All actions will be logged in detail.')

# Number of instances to launch
NUM_INSTANCES = 10

# Store process handles
processes = []

# Path to getData.py (relative to this script)
GETDATA_PATH = os.path.join(os.path.dirname(__file__), 'crypto_pipeline', 'collector', 'getData.py')

if not os.path.isfile(GETDATA_PATH):
    logger.critical(f'getData.py not found at {GETDATA_PATH}! Exiting.')
    sys.exit(1)

logger.info(f'Will launch {NUM_INSTANCES} instances of {GETDATA_PATH}')

# --- CLEANUP HANDLER ---
def cleanup_and_exit(signum, frame):
    logger.info(f'Received signal {signum}. Terminating all child processes...')
    for i, proc in enumerate(processes):
        if proc.poll() is None:
            logger.info(f'Terminating process #{i} (pid={proc.pid})...')
            proc.terminate()
    # Give them a moment to exit
    time.sleep(2)
    for i, proc in enumerate(processes):
        if proc.poll() is None:
            logger.info(f'Killing process #{i} (pid={proc.pid})...')
            proc.kill()
    logger.info('All child processes terminated. Exiting.')
    sys.exit(0)

# Register cleanup handler for SIGINT and SIGTERM
signal.signal(signal.SIGINT, cleanup_and_exit)
signal.signal(signal.SIGTERM, cleanup_and_exit)

# --- LAUNCH INSTANCES ---
for i in range(NUM_INSTANCES):
    logger.info(f'Starting getData.py instance #{i+1}...')
    # Each process gets its own stdout/stderr, streamed to parent
    proc = subprocess.Popen(
        [sys.executable, GETDATA_PATH],
        stdout=sys.stdout,
        stderr=sys.stderr,
        env=os.environ.copy()
    )
    logger.info(f'Launched getData.py instance #{i+1} with PID {proc.pid}')
    processes.append(proc)

logger.info(f'All {NUM_INSTANCES} getData.py instances launched. Monitoring processes...')

# --- MONITOR LOOP ---
try:
    while True:
        # Check if any process has exited
        for i, proc in enumerate(processes):
            ret = proc.poll()
            if ret is not None:
                logger.error(f'getData.py instance #{i+1} (PID {proc.pid}) exited with code {ret}!')
                # Optionally, restart the process here if desired
        time.sleep(5)
except Exception as e:
    logger.critical(f'Exception in monitor loop: {e}')
    cleanup_and_exit(None, None) 