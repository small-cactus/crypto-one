#!/usr/bin/env python3
"""Simple stress test for the inference API.

This script automatically starts the inference server, then repeatedly sends 
sample requests to test performance under load until an error occurs.
Enhanced with detailed logging for debugging.
"""
import requests
import time
import random
import subprocess
import sys
import os
import signal
import atexit
import logging
import json
from datetime import datetime
from typing import Optional, Dict, Any
import psutil
import threading

API_URL = "http://localhost:8000/predict"
HEALTH_URL = "http://localhost:8000/health"

SAMPLE_REQUEST = {
    "token_mint": "TEST_TOKEN",
    "price": 0.001,
    "volume_m5": 1000.0,
    "trend5m": 0.0,
    "trend15m": 0.0,
    "rsi14": 50.0,
    "macd_fast": 0.0,
    "macd_slow": 0.0,
    "macd_hist": 0.0,
    "buys_per_min": 1.0,
    "buyer_sell_gap": 0.0,
    "liquidity": 10000.0,
    "buyers_total": 10.0,
    "sellers_total": 5.0,
    "age_min": 60.0,
    "buyers_total_log": 2.3,
    "pair_age_log": 4.1,
    "sellers_total_log": 1.6,
}

# Global variable to track server process
server_process: Optional[subprocess.Popen] = None

# Setup detailed logging
def setup_logging():
    """Setup comprehensive logging for debugging"""
    log_filename = f"stress_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s.%(msecs)03d | %(levelname)8s | %(message)s',
        datefmt='%H:%M:%S'
    )
    
    # File handler
    file_handler = logging.FileHandler(log_filename)
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    
    # Setup logger
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    print(f"📝 Detailed logging enabled: {log_filename}")
    return logger

logger = setup_logging()

def get_system_stats() -> Dict[str, Any]:
    """Get current system resource usage"""
    try:
        cpu_percent = psutil.cpu_percent(interval=0.1)
        memory = psutil.virtual_memory()
        
        # Try to get server process stats if available
        server_stats = {}
        if server_process:
            try:
                proc = psutil.Process(server_process.pid)
                server_stats = {
                    'cpu_percent': proc.cpu_percent(),
                    'memory_mb': proc.memory_info().rss / 1024 / 1024,
                    'threads': proc.num_threads(),
                    'status': proc.status()
                }
            except:
                server_stats = {'error': 'Cannot access server process'}
        
        return {
            'system_cpu': cpu_percent,
            'system_memory_percent': memory.percent,
            'system_memory_available_gb': memory.available / 1024 / 1024 / 1024,
            'server_process': server_stats
        }
    except Exception as e:
        return {'error': str(e)}

def cleanup_server():
    """Clean up the server process on exit"""
    global server_process
    if server_process:
        logger.info("🛑 Shutting down inference server...")
        server_process.terminate()
        try:
            server_process.wait(timeout=5)
            logger.info("✅ Server terminated gracefully")
        except subprocess.TimeoutExpired:
            logger.warning("⚠️ Server didn't terminate gracefully, killing...")
            server_process.kill()
            logger.info("💀 Server killed forcefully")
        server_process = None


def start_inference_server() -> bool:
    """Start the inference server and wait for it to be ready"""
    global server_process
    
    logger.info("🚀 Starting inference server...")
    
    # Kill any existing server process on port 8000
    try:
        result = subprocess.run(["pkill", "-f", "run_inference_server"], 
                              capture_output=True, text=True)
        if result.returncode == 0:
            logger.info("🔪 Killed existing server processes")
        time.sleep(2)
    except Exception as e:
        logger.warning(f"Failed to kill existing processes: {e}")
    
    # Start the server
    try:
        logger.info("📂 Starting server process...")
        server_process = subprocess.Popen(
            [sys.executable, "scripts/run_inference_server.py"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,  # Combine stderr with stdout
            text=True,
            bufsize=1,  # Line buffered
            universal_newlines=True
        )
        
        logger.info(f"🆔 Server PID: {server_process.pid}")
        
        # Start a thread to log server output in real-time
        def log_server_output():
            for line in iter(server_process.stdout.readline, ''):
                if line.strip():
                    logger.info(f"[SERVER] {line.strip()}")
        
        import threading
        output_thread = threading.Thread(target=log_server_output, daemon=True)
        output_thread.start()
        
        # Register cleanup function
        atexit.register(cleanup_server)
        
        # Wait for server to be ready (up to 60 seconds)
        logger.info("⏳ Waiting for server to start...")
        for i in range(60):
            try:
                response = requests.get(HEALTH_URL, timeout=2)
                if response.status_code == 200:
                    logger.info(f"✅ Server ready after {i+1} seconds!")
                    
                    # Log initial system stats
                    stats = get_system_stats()
                    logger.info(f"📊 Initial system stats: {json.dumps(stats, indent=2)}")
                    
                    return True
            except Exception as e:
                logger.debug(f"Health check attempt {i+1} failed: {e}")
            time.sleep(1)
            if i % 10 == 9:
                logger.info(f"   Still waiting... ({i+1}s)")
        
        logger.error("❌ Server failed to start within 60 seconds")
        cleanup_server()
        return False
        
    except Exception as e:
        logger.error(f"❌ Failed to start server: {e}")
        return False


def randomize_request(data: dict) -> dict:
    """Return a copy of *data* with small random noise."""
    req = data.copy()
    req["token_mint"] = f"TEST_TOKEN_{random.randint(1000, 9999)}"  # Vary token mint
    req["price"] *= 1 + random.uniform(-0.01, 0.01)
    req["volume_m5"] *= 1 + random.uniform(-0.1, 0.1)
    req["trend5m"] = random.uniform(-0.05, 0.05)
    req["trend15m"] = random.uniform(-0.05, 0.05)
    req["rsi14"] = random.uniform(30, 70)
    req["buys_per_min"] = random.uniform(0.5, 2)
    return req


def log_request_details(request_num: int, payload: dict, response_time: float, 
                       status_code: int, response_text: str = ""):
    """Log detailed request information"""
    logger.debug(f"REQ#{request_num:04d} | "
                f"Token: {payload.get('token_mint', 'N/A')[:12]}... | "
                f"Price: {payload.get('price', 0):.6f} | "
                f"Time: {response_time:.3f}s | "
                f"Status: {status_code}")
    
    if status_code != 200:
        logger.error(f"REQ#{request_num:04d} | ERROR RESPONSE: {response_text}")


def run_continuous_stress_test(delay: float = 0.01):  # Much faster default
    """Run the stress test continuously until an error occurs"""
    logger.info(f"🧪 Starting continuous stress test with {delay}s delay")
    logger.info("Running until error occurs... Press Ctrl+C to stop manually")
    print("Progress: ", end="", flush=True)
    
    success_count = 0
    error_count = 0
    start_time = time.time()
    request_count = 0
    last_stats_time = start_time
    
    # Track response times for analysis
    response_times = []
    
    try:
        while True:
            request_count += 1
            request_start = time.time()
            
            try:
                payload = randomize_request(SAMPLE_REQUEST)
                
                logger.debug(f"REQ#{request_count:04d} | Sending request...")
                
                resp = requests.post(API_URL, json=payload, timeout=5)  # Reduced timeout for faster detection
                response_time = time.time() - request_start
                response_times.append(response_time)
                
                # Log request details
                log_request_details(request_count, payload, response_time, 
                                  resp.status_code, resp.text if resp.status_code != 200 else "")
                
                if resp.status_code != 200:
                    logger.error(f"❌ ERROR: HTTP {resp.status_code}: {resp.text}")
                    logger.error(f"❌ Failed request payload: {json.dumps(payload, indent=2)}")
                    
                    # Log system stats at time of error
                    error_stats = get_system_stats()
                    logger.error(f"💻 System stats at error: {json.dumps(error_stats, indent=2)}")
                    
                    error_count += 1
                    break  # Exit on first error
                else:
                    print(".", end="", flush=True)
                    success_count += 1
                
                # Log system stats every 50 requests (faster pace)
                if request_count % 50 == 0:
                    elapsed = time.time() - start_time
                    rate = request_count / elapsed
                    avg_response_time = sum(response_times[-50:]) / min(50, len(response_times))
                    
                    stats = get_system_stats()
                    
                    logger.info(f"\n📊 CHECKPOINT #{request_count}")
                    logger.info(f"   Rate: {rate:.2f} req/s | Avg response: {avg_response_time:.3f}s")
                    logger.info(f"   System: CPU {stats.get('system_cpu', 0):.1f}% | "
                              f"RAM {stats.get('system_memory_percent', 0):.1f}%")
                    
                    if 'server_process' in stats and 'cpu_percent' in stats['server_process']:
                        server_stats = stats['server_process']
                        logger.info(f"   Server: CPU {server_stats.get('cpu_percent', 0):.1f}% | "
                                  f"RAM {server_stats.get('memory_mb', 0):.1f}MB | "
                                  f"Threads {server_stats.get('threads', 0)}")
                    
                    print("Progress: ", end="", flush=True)
                    
                # Check for performance degradation
                if len(response_times) >= 10:
                    recent_avg = sum(response_times[-10:]) / 10
                    if recent_avg > 1.0:  # If average response time > 1 second
                        logger.warning(f"⚠️ Performance degradation detected! "
                                     f"Recent avg response time: {recent_avg:.3f}s")
                    
            except Exception as e:
                response_time = time.time() - request_start
                logger.error(f"❌ ERROR: Request #{request_count} failed after {response_time:.3f}s: {e}")
                logger.error(f"❌ Failed request payload: {json.dumps(payload, indent=2)}")
                
                # Log system stats at time of error
                error_stats = get_system_stats()
                logger.error(f"💻 System stats at error: {json.dumps(error_stats, indent=2)}")
                
                error_count += 1
                break  # Exit on first error
                
            time.sleep(delay)
            
    except KeyboardInterrupt:
        logger.info(f"\n⚠️ Test interrupted by user after {request_count} requests")
    
    # Final stats
    total_time = time.time() - start_time
    overall_rate = request_count / total_time if total_time > 0 else 0
    
    logger.info(f"\n📊 Continuous Stress Test Results:")
    logger.info(f"   Total requests: {request_count}")
    logger.info(f"   Successful: {success_count} ({success_count/request_count*100:.1f}%)")
    logger.info(f"   Errors: {error_count} ({error_count/request_count*100:.1f}%)")
    logger.info(f"   Total time: {total_time:.1f}s")
    logger.info(f"   Average rate: {overall_rate:.2f} req/s")
    
    if response_times:
        avg_response = sum(response_times) / len(response_times)
        max_response = max(response_times)
        min_response = min(response_times)
        logger.info(f"   Response times: avg {avg_response:.3f}s, "
                   f"min {min_response:.3f}s, max {max_response:.3f}s")
    
    if error_count > 0:
        logger.warning(f"   ⚠️ Test stopped due to error after {request_count} requests")
    else:
        logger.info(f"   ✅ Test completed successfully (interrupted by user)")


def main(delay: float = 0.01):  # Much faster default for rapid debugging
    """Main function that starts server and runs continuous stress test"""
    print("🎯 Inference Server Continuous Stress Test - ENHANCED DEBUG MODE")
    print("=" * 70)
    
    # Check if we're in the right directory
    if not os.path.exists("scripts/run_inference_server.py"):
        logger.error("❌ Error: Must run from inference_deployment directory")
        logger.error("   Usage: cd crypto_one_ft/inference_deployment && python scripts/stress_test_inference.py")
        sys.exit(1)
    
    logger.info(f"🏁 Starting stress test with {delay}s delay between requests")
    
    try:
        # Start the server
        if not start_inference_server():
            logger.error("❌ Failed to start inference server. Exiting.")
            sys.exit(1)
        
        # Run the continuous stress test
        run_continuous_stress_test(delay)
        
    except KeyboardInterrupt:
        logger.info("\n⚠️  Stress test interrupted by user")
    except Exception as e:
        logger.error(f"\n❌ Unexpected error: {e}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")
    finally:
        cleanup_server()
        logger.info("\n✅ Cleanup complete")


if __name__ == "__main__":
    # Parse command line arguments
    import argparse
    parser = argparse.ArgumentParser(description="Enhanced continuous stress test for the inference API")
    parser.add_argument("--delay", "-d", type=float, default=0.01, 
                       help="Delay between requests in seconds (default: 0.01 for fast debugging)")
    
    args = parser.parse_args()
    main(args.delay)
