# Crypto-One Crawler Optimization Guide

This document details the performance optimizations and improvements made to the Crypto-One crawler system for Solana blockchain data.

## Table of Contents

1. [Performance Bottlenecks](#performance-bottlenecks)
2. [Optimization Strategies](#optimization-strategies)
3. [Benchmark Results](#benchmark-results)
4. [Distributed Architecture](#distributed-architecture)
5. [Operation Guide](#operation-guide)
6. [Monitoring](#monitoring)
7. [Troubleshooting](#troubleshooting)

## Performance Bottlenecks

Through detailed analysis, we identified the following performance bottlenecks:

1. **API Response Time**: The primary bottleneck is Helius API response time (~1.3s per call), not rate limiting
2. **Inefficient Concurrency**: Previous approach didn't optimize for the actual bottleneck
3. **Database Connection Management**: Suboptimal connection pooling limited throughput
4. **Resource Contention**: Multiple instances competing for the same resources

## Optimization Strategies

### 1. Chunked Processing

The most significant optimization was implementing chunk-based wallet processing:

```python
# Set to True to enable chunk-based processing (recommended)
USE_CHUNKED_PROCESSING = True
CHUNK_SIZE = 15  # Optimal chunk size from benchmarking
```

Benefits:
- Processes multiple wallets in coordinated batches
- Optimizes for API response time bottleneck
- Reduces overhead from task switching
- Achieves 6.89 wallets/second throughput (optimal at chunk size 15)

### 2. Wallet-Only Mode

Added a focused processing mode that prioritizes wallet processing:

```python
# Set to True to focus on wallets only
WALLET_ONLY_MODE = True
```

Benefits:
- Eliminates token discovery overhead when wallet processing is the priority
- Increases overall throughput for wallet crawling
- Simplifies resource allocation

### 3. Database Connection Pool Optimization

Tuned database connection pool settings based on instance count:

```python
# Adaptive connection pool sizing
min_pool_size = max(5, 20 // max(1, INSTANCE_ID))
max_pool_size = max(20, 100 // max(1, INSTANCE_ID))
```

Benefits:
- Prevents connection exhaustion when running multiple instances
- Ensures sufficient connections for peak performance
- Adapts to different deployment scenarios

### 4. Helius API Interaction Improvements

Enhanced API calls with better error handling and response processing:

```python
# Retry mechanism with exponential backoff
for attempt in range(retries):
    # Throttling via tx_limiter
    async with tx_limiter:
        async with session.get(url, timeout=20) as response:
            # Improved response handling
```

Benefits:
- More resilient to transient API errors
- Handles rate limiting intelligently
- Better error reporting for troubleshooting

### 5. Distributed Coordinator Architecture

Implemented a coordinator-based distributed architecture:

```python
# Set to true to use coordinator mode
USE_COORDINATOR = True
```

Benefits:
- Centralized work distribution
- Eliminates duplicate work across instances
- Improved load balancing
- Better visibility into system activity

## Benchmark Results

Benchmarking with various chunk sizes revealed the following performance characteristics:

| Chunk Size | Wallets/sec | API Avg Time (s) | Peak Rate |
|------------|-------------|------------------|-----------|
| 15         | 6.89        | 1.26             | 15/s      |
| 12         | 5.21        | 1.26             | 12/s      |
| 10         | 4.69        | 1.28             | 10/s      |
| 8          | 3.58        | 1.39             | 8/s       |
| 20         | 1.39        | 2.51             | 20/s      |
| 30         | 1.38        | 5.65             | 30/s      |
| 25         | 1.38        | 2.07             | 25/s      |
| 5          | 1.16        | 3.38             | 5/s       |

Key findings:
- Optimal chunk size is 15 wallets per batch
- API response time increases significantly with larger batches
- Database operations are fast (microseconds) and not a bottleneck
- A modest connection pool (20-100 connections) is sufficient

## Distributed Architecture

We implemented a distributed architecture with the following components:

### Coordinator

The `crawl_coordinator.py` script manages work distribution across multiple crawler instances:

- Maintains registry of active crawler instances
- Assigns wallets and tokens to instances based on capacity
- Tracks progress and completion of work
- Handles instance failures and work reassignment
- Provides centralized monitoring of system status

### Crawler Instances

Each `crawl_worker.py` instance operates in one of two modes:

1. **Standalone Mode**: Direct queue access
   - Manages its own work queue
   - Potential for duplicate work
   - Simpler deployment

2. **Coordinator Mode**: Managed by coordinator
   - Receives work assignments from coordinator
   - Reports progress and completion
   - More efficient resource utilization
   - Eliminates duplicate work

## Operation Guide

### Starting the System

Use the provided scripts to start the system:

1. **Standalone Crawler**:
   ```bash
   ./run_crawlers.sh
   ```
   This starts 10 crawler instances in standalone mode.

2. **Distributed System**:
   ```bash
   ./run_distributed_crawlers.sh
   ```
   This starts the coordinator and 5 crawler instances in coordinator mode.

### Configuration Options

Key environment variables:

- `DB_URL`: Database connection string
- `HELIUS_API_KEY`: Helius API key
- `HELIUS_RPC_URL`: Helius RPC endpoint
- `HELIUS_REST_URL`: Helius REST API endpoint
- `USE_COORDINATOR`: Enable coordinator mode (true/false)

Script configuration (in scripts):

- `NUM_INSTANCES`: Number of crawler instances to launch
- `WALLET_ONLY_MODE`: Focus on wallet processing only
- `CHUNK_SIZE`: Number of wallets to process in each batch

### Scaling Guidelines

For optimal throughput:

1. Start with 5-10 instances
2. Use chunk size 15 for best performance
3. Scale up based on monitoring results
4. Consider multiple servers for very large deployments

## Monitoring

### Real-time Dashboard

Use the monitoring script for real-time performance insights:

```bash
./monitor_crawlers.py
```

The dashboard provides:
- Queue sizes and assignments
- Active instances and their status
- Processing rates (wallets/hour, swaps/hour)
- System-wide statistics

### Log Files

Logs are stored in:

- `logs/crawlers/`: Standalone mode logs
- `logs/distributed/`: Distributed mode logs

Each instance has its own log file with timestamp for identification.

## Troubleshooting

### Common Issues

1. **Database Connection Errors**
   - Check DB_URL environment variable
   - Ensure PostgreSQL is running
   - Verify connection pool settings

2. **API Rate Limiting**
   - Reduce number of instances
   - Check Helius account status
   - Verify API keys

3. **Low Throughput**
   - Verify chunk size setting (should be 15)
   - Check API response times in logs
   - Ensure sufficient database connections

4. **Instance Failures**
   - Check individual instance logs
   - Verify enough system resources
   - Ensure database can handle connection count

### Restarting Components

Use the provided scripts:

- `./stop_distributed.sh`: Stop all components
- `./check_distributed.sh`: Check running components

## Conclusion

The optimized Crypto-One crawler system achieves significantly improved throughput by addressing the API response time bottleneck with chunk-based processing and distributed architecture. The system can be further scaled by adding more instances and possibly distributing across multiple servers.

For additional assistance, please file an issue or contact the development team. 