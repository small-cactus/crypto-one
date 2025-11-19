#!/usr/bin/env python3
"""
Comprehensive System Health Check
Verifies all components are working correctly before autonomous operation
"""

import asyncio
import asyncpg
import httpx
from datetime import datetime, timedelta
import subprocess
import sys

async def check_system_health():
    """Comprehensive health check of the entire ML pipeline"""
    
    print("=" * 80)
    print("CRYPTO ML PIPELINE SYSTEM HEALTH CHECK")
    print(f"Timestamp: {datetime.now()}")
    print("=" * 80)
    
    all_healthy = True
    
    # 1. Check Docker containers
    print("\n1. DOCKER CONTAINER STATUS")
    print("-" * 40)
    
    try:
        result = subprocess.run(
            ["docker", "ps", "--format", "table {{.Names}}\t{{.Status}}\t{{.State}}"],
            capture_output=True, text=True
        )
        
        required_containers = [
            "docker-db-1",
            "docker-collector-1", 
            "docker-enricher-1",
            "docker-fast-enricher-1",
            "docker-matcher-1",
            "docker-api-1"
        ]
        
        container_output = result.stdout
        print(container_output)
        
        for container in required_containers:
            if container in container_output and "running" in container_output:
                print(f"✅ {container}: Running")
            else:
                print(f"❌ {container}: NOT RUNNING")
                all_healthy = False
                
    except Exception as e:
        print(f"❌ Docker check failed: {e}")
        all_healthy = False
    
    # 2. Database connectivity
    print("\n2. DATABASE CONNECTIVITY")
    print("-" * 40)
    
    try:
        conn = await asyncpg.connect(
            host='localhost', port=5433, user='crypto', password='crypto', database='crypto_one'
        )
        print("✅ Database connection successful")
        
        # Check table existence
        tables = await conn.fetch("""
            SELECT tablename FROM pg_tables 
            WHERE schemaname = 'public' 
            AND tablename IN ('raw_swaps', 'matched_trades', 'token_metrics_fast', 'token_metrics_slow')
        """)
        
        for table in ['raw_swaps', 'matched_trades', 'token_metrics_fast', 'token_metrics_slow']:
            if any(t['tablename'] == table for t in tables):
                print(f"✅ Table {table} exists")
            else:
                print(f"❌ Table {table} missing")
                all_healthy = False
        
        await conn.close()
        
    except Exception as e:
        print(f"❌ Database check failed: {e}")
        all_healthy = False
    
    # 3. Data collection rates
    print("\n3. DATA COLLECTION RATES")
    print("-" * 40)
    
    try:
        conn = await asyncpg.connect(
            host='localhost', port=5433, user='crypto', password='crypto', database='crypto_one'
        )
        
        # Swaps in last 5 minutes
        recent_swaps = await conn.fetchval("""
            SELECT COUNT(*) FROM raw_swaps 
            WHERE block_time > NOW() - INTERVAL '5 minutes'
        """)
        print(f"Swaps (last 5 min): {recent_swaps} ({recent_swaps/5:.1f} per minute)")
        
        if recent_swaps == 0:
            print("❌ No recent swaps - collector may be down")
            all_healthy = False
        
        # Matched trades in last hour
        recent_matches = await conn.fetchval("""
            SELECT COUNT(*) FROM matched_trades 
            WHERE buy_time > NOW() - INTERVAL '1 hour'
        """)
        print(f"Matched trades (last hour): {recent_matches}")
        
        # Fast metrics in last 10 minutes
        recent_fast = await conn.fetchval("""
            SELECT COUNT(*) FROM token_metrics_fast 
            WHERE ts > NOW() - INTERVAL '10 minutes'
        """)
        print(f"Fast metrics (last 10 min): {recent_fast} ({recent_fast/10:.1f} per minute)")
        
        if recent_fast == 0:
            print("❌ No recent fast metrics - fast enricher may be down")
            all_healthy = False
        
        # Slow metrics in last hour
        recent_slow = await conn.fetchval("""
            SELECT COUNT(*) FROM token_metrics_slow 
            WHERE ts > NOW() - INTERVAL '1 hour'
        """)
        print(f"Slow metrics (last hour): {recent_slow} ({recent_slow/60:.1f} per minute)")
        
        await conn.close()
        
    except Exception as e:
        print(f"❌ Data rate check failed: {e}")
        all_healthy = False
    
    # 4. ML-ready trade generation
    print("\n4. ML-READY TRADE GENERATION")
    print("-" * 40)
    
    try:
        conn = await asyncpg.connect(
            host='localhost', port=5433, user='crypto', password='crypto', database='crypto_one'
        )
        
        # Current ML-ready count
        ml_ready = await conn.fetchval("""
            SELECT COUNT(DISTINCT mt.id) 
            FROM matched_trades mt
            WHERE EXISTS (
                SELECT 1 FROM token_metrics_fast f 
                WHERE f.token_mint = mt.token_mint AND f.ts <= mt.buy_time
            ) AND EXISTS (
                SELECT 1 FROM token_metrics_slow s
                WHERE s.token_mint = mt.token_mint AND s.ts <= mt.buy_time
            )
        """)
        
        total_matched = await conn.fetchval("SELECT COUNT(*) FROM matched_trades")
        
        print(f"ML-ready trades: {ml_ready:,} / {total_matched:,} ({ml_ready/total_matched*100:.1f}%)")
        
        # Growth rate
        ml_ready_1h = await conn.fetchval("""
            SELECT COUNT(DISTINCT mt.id) 
            FROM matched_trades mt
            WHERE mt.buy_time > NOW() - INTERVAL '1 hour'
            AND EXISTS (
                SELECT 1 FROM token_metrics_fast f 
                WHERE f.token_mint = mt.token_mint AND f.ts <= mt.buy_time
            ) AND EXISTS (
                SELECT 1 FROM token_metrics_slow s
                WHERE s.token_mint = mt.token_mint AND s.ts <= mt.buy_time
            )
        """)
        
        print(f"ML-ready growth rate: {ml_ready_1h} per hour")
        
        await conn.close()
        
    except Exception as e:
        print(f"❌ ML-ready check failed: {e}")
        all_healthy = False
    
    # 5. API health
    print("\n5. API HEALTH CHECK")
    print("-" * 40)
    
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get("http://localhost:8000/health", timeout=5)
            if response.status_code == 200:
                data = response.json()
                print(f"✅ API responding: {data}")
            else:
                print(f"❌ API returned status {response.status_code}")
                all_healthy = False
    except Exception as e:
        print(f"❌ API check failed: {e}")
        all_healthy = False
    
    # 6. Rate limit compliance
    print("\n6. RATE LIMIT COMPLIANCE")
    print("-" * 40)
    
    try:
        conn = await asyncpg.connect(
            host='localhost', port=5433, user='crypto', password='crypto', database='crypto_one'
        )
        
        # Check slow enricher rate (should be ~60/hour)
        slow_rate = await conn.fetchval("""
            SELECT COUNT(*) FROM token_metrics_slow 
            WHERE ts > NOW() - INTERVAL '1 hour'
        """)
        
        print(f"Slow enricher rate: {slow_rate}/hour (target: ≤60)")
        
        if slow_rate > 65:  # Allow small buffer
            print("⚠️  Warning: Slow enricher may be exceeding rate limit")
        
        await conn.close()
        
    except Exception as e:
        print(f"❌ Rate limit check failed: {e}")
    
    # Final verdict
    print("\n" + "=" * 80)
    if all_healthy:
        print("✅ SYSTEM HEALTH: ALL COMPONENTS OPERATIONAL")
        print("The system is ready for autonomous operation.")
    else:
        print("❌ SYSTEM HEALTH: ISSUES DETECTED")
        print("Please resolve the issues above before running autonomously.")
    print("=" * 80)
    
    return all_healthy

if __name__ == "__main__":
    healthy = asyncio.run(check_system_health())
    sys.exit(0 if healthy else 1) 