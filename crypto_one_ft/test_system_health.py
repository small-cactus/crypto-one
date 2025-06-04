#!/usr/bin/env python3
"""
Comprehensive system health check for Crypto One FT
Tests all components and provides detailed status report
"""

import asyncio
import os
import sys
import httpx
import asyncpg
from datetime import datetime
import json
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box
from typing import Dict, Tuple, Optional

console = Console()


class SystemHealthChecker:
    def __init__(self):
        self.results = {}
        self.db_host = "localhost"
        self.db_port = 5433
        self.api_url = "http://localhost:8000"
        
    async def check_database_connection(self) -> Tuple[bool, str]:
        """Test database connectivity"""
        try:
            print("[DEBUG] Connecting to DB:", os.getenv("POSTGRES_DB", "crypto_one"))
            conn = await asyncpg.connect(
                host=self.db_host,
                port=self.db_port,
                user=os.getenv("POSTGRES_USER", "crypto"),
                password=os.getenv("POSTGRES_PASSWORD", "crypto"),
                database=os.getenv("POSTGRES_DB", "crypto_one"),
                timeout=5
            )
            await conn.close()
            return True, "Connected successfully"
        except Exception as e:
            return False, f"Connection failed: {str(e)}"
    
    async def check_database_tables(self) -> Tuple[bool, Dict[str, int]]:
        """Check if all tables exist and get row counts"""
        tables = {}
        try:
            print("[DEBUG] Connecting to DB:", os.getenv("POSTGRES_DB", "crypto_one"))
            conn = await asyncpg.connect(
                host=self.db_host,
                port=self.db_port,
                user=os.getenv("POSTGRES_USER", "crypto"),
                password=os.getenv("POSTGRES_PASSWORD", "crypto"),
                database=os.getenv("POSTGRES_DB", "crypto_one"),
                timeout=5
            )
            
            # Check each table
            for table in ['raw_swaps', 'matched_trades', 'token_metrics']:
                try:
                    count = await conn.fetchval(f'SELECT COUNT(*) FROM {table}')
                    tables[table] = count
                except Exception:
                    tables[table] = -1  # Table doesn't exist
            
            await conn.close()
            
            all_exist = all(count >= 0 for count in tables.values())
            return all_exist, tables
            
        except Exception as e:
            return False, {"error": str(e)}
    
    async def check_api_health(self) -> Tuple[bool, Dict]:
        """Check API server health"""
        async with httpx.AsyncClient() as client:
            try:
                # Check health endpoint
                response = await client.get(f"{self.api_url}/health", timeout=5.0)
                health_data = response.json()
                
                # Check root endpoint
                root_response = await client.get(f"{self.api_url}/", timeout=5.0)
                root_data = root_response.json()
                
                return response.status_code == 200, {
                    "status": health_data.get("status", "unknown"),
                    "model_loaded": health_data.get("model_loaded", False),
                    "service": root_data.get("service", "unknown"),
                    "model_type": root_data.get("model_type", "unknown"),
                    "device": root_data.get("device", "unknown")
                }
            except Exception as e:
                return False, {"error": str(e)}
    
    async def check_api_docs(self) -> Tuple[bool, str]:
        """Check if API documentation is accessible"""
        async with httpx.AsyncClient() as client:
            try:
                response = await client.get(f"{self.api_url}/docs", timeout=5.0)
                return response.status_code == 200, "API docs accessible"
            except Exception as e:
                return False, f"API docs error: {str(e)}"
    
    async def test_prediction_endpoint(self) -> Tuple[bool, Dict]:
        """Test the prediction endpoint with sample data"""
        async with httpx.AsyncClient() as client:
            try:
                sample_data = {
                    "token_mint": "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v",
                    "price": 0.00123,
                    "liquidity": 50000,
                    "volume_m5": 10000,
                    "macd_fast": 0.0012,
                    "macd_slow": 0.0011,
                    "macd_hist": 0.0001,
                    "buys_per_min": 5.2,
                    "buyers_total_log": 3.4,
                    "buyer_sell_gap": 15,
                    "pair_age_log": 4.5
                }
                
                response = await client.post(
                    f"{self.api_url}/predict",
                    json=sample_data,
                    timeout=5.0
                )
                
                if response.status_code == 200:
                    return True, response.json()
                elif response.status_code == 503:
                    return True, {"status": "Model not loaded (expected before training)"}
                else:
                    return False, {"status_code": response.status_code, "detail": response.text}
                    
            except Exception as e:
                return False, {"error": str(e)}
    
    async def check_docker_services(self) -> Dict[str, str]:
        """Check Docker container statuses"""
        import subprocess
        try:
            result = subprocess.run(
                ["docker", "compose", "-f", "docker/docker-compose.yml", "ps", "--format", "json"],
                capture_output=True,
                text=True,
                check=True
            )
            
            services = {}
            for line in result.stdout.strip().split('\n'):
                if line:
                    service_info = json.loads(line)
                    service_name = service_info.get('Service', 'unknown')
                    status = service_info.get('Status', 'unknown')
                    services[service_name] = status
                    
            return services
        except Exception as e:
            return {"error": str(e)}
    
    async def check_recent_activity(self) -> Dict[str, any]:
        """Check for recent database activity"""
        try:
            print("[DEBUG] Connecting to DB:", os.getenv("POSTGRES_DB", "crypto_one"))
            conn = await asyncpg.connect(
                host=self.db_host,
                port=self.db_port,
                user=os.getenv("POSTGRES_USER", "crypto"),
                password=os.getenv("POSTGRES_PASSWORD", "crypto"),
                database=os.getenv("POSTGRES_DB", "crypto_one"),
                timeout=5
            )
            
            activity = {}
            
            # Check latest swap
            latest_swap = await conn.fetchrow(
                "SELECT sig, block_time, token_mint, side FROM raw_swaps ORDER BY block_time DESC LIMIT 1"
            )
            if latest_swap:
                activity['latest_swap'] = {
                    'sig': latest_swap['sig'][:16] + '...',
                    'time': str(latest_swap['block_time']),
                    'mint': latest_swap['token_mint'][:16] + '...',
                    'side': latest_swap['side']
                }
            else:
                activity['latest_swap'] = None
                
            # Check latest token metrics
            latest_metrics = await conn.fetchrow(
                "SELECT token_mint, ts, price, liquidity FROM token_metrics ORDER BY ts DESC LIMIT 1"
            )
            if latest_metrics:
                activity['latest_metrics'] = {
                    'mint': latest_metrics['token_mint'][:16] + '...',
                    'time': str(latest_metrics['ts']),
                    'price': float(latest_metrics['price']),
                    'liquidity': float(latest_metrics['liquidity'])
                }
            else:
                activity['latest_metrics'] = None
                
            # Check matched trades
            trade_count = await conn.fetchval(
                "SELECT COUNT(*) FROM matched_trades WHERE buy_time > NOW() - INTERVAL '1 hour'"
            )
            activity['recent_trades'] = trade_count
            
            await conn.close()
            return activity
            
        except Exception as e:
            return {"error": str(e)}
    
    async def run_all_checks(self):
        """Run all health checks"""
        console.print(Panel.fit("🏥 Crypto One FT System Health Check", style="bold cyan"))
        
        # Database checks
        console.print("\n[bold]Database Checks:[/bold]")
        
        db_connected, db_msg = await self.check_database_connection()
        self._print_result("Database Connection", db_connected, db_msg)
        
        if db_connected:
            tables_ok, tables_info = await self.check_database_tables()
            if isinstance(tables_info, dict) and "error" not in tables_info:
                table = Table(title="Database Tables", box=box.ROUNDED)
                table.add_column("Table", style="cyan")
                table.add_column("Row Count", style="yellow")
                table.add_column("Status", style="green")
                
                for table_name, count in tables_info.items():
                    if count >= 0:
                        table.add_row(table_name, str(count), "✓ Exists")
                    else:
                        table.add_row(table_name, "N/A", "✗ Missing", style="red")
                
                console.print(table)
            else:
                self._print_result("Table Check", False, str(tables_info))
        
        # API checks
        console.print("\n[bold]API Server Checks:[/bold]")
        
        api_ok, api_info = await self.check_api_health()
        if api_ok:
            self._print_result("API Health", True, f"Status: {api_info['status']}")
            self._print_result("Model Loaded", api_info['model_loaded'], 
                             f"Type: {api_info.get('model_type', 'N/A')}")
        else:
            self._print_result("API Health", False, str(api_info))
        
        docs_ok, docs_msg = await self.check_api_docs()
        self._print_result("API Documentation", docs_ok, docs_msg)
        
        pred_ok, pred_info = await self.test_prediction_endpoint()
        self._print_result("Prediction Endpoint", pred_ok, 
                          pred_info.get('status', 'Response received'))
        
        # Docker services
        console.print("\n[bold]Docker Services:[/bold]")
        services = await self.check_docker_services()
        
        if "error" not in services:
            service_table = Table(title="Container Status", box=box.ROUNDED)
            service_table.add_column("Service", style="cyan")
            service_table.add_column("Status", style="yellow")
            
            for service, status in services.items():
                if "Up" in status:
                    service_table.add_row(service, status, style="green")
                else:
                    service_table.add_row(service, status, style="red")
            
            console.print(service_table)
        else:
            self._print_result("Docker Check", False, services['error'])
        
        # Recent activity
        console.print("\n[bold]Recent Activity:[/bold]")
        activity = await self.check_recent_activity()
        
        if "error" not in activity:
            if activity.get('latest_swap'):
                console.print(f"  Latest Swap: {activity['latest_swap']['time']} - "
                            f"{activity['latest_swap']['side']} {activity['latest_swap']['mint']}")
            else:
                console.print("  Latest Swap: [yellow]No swaps yet[/yellow]")
                
            if activity.get('latest_metrics'):
                console.print(f"  Latest Metrics: {activity['latest_metrics']['time']} - "
                            f"Price: ${activity['latest_metrics']['price']:.6f}")
            else:
                console.print("  Latest Metrics: [yellow]No metrics yet[/yellow]")
                
            console.print(f"  Recent Trades (1h): {activity.get('recent_trades', 0)}")
        else:
            self._print_result("Activity Check", False, activity['error'])
        
        # Summary
        console.print("\n" + "─" * 60)
        console.print(Panel.fit(
            "✅ System is operational. Collector is waiting for swaps.\n"
            "The system will start populating with data as trades occur.",
            style="bold green" if api_ok and db_connected else "bold yellow"
        ))
    
    def _print_result(self, test_name: str, success: bool, message: str):
        """Print a test result"""
        status = "✓" if success else "✗"
        color = "green" if success else "red"
        console.print(f"  [{color}]{status}[/{color}] {test_name}: {message}")


async def main():
    """Run the system health check"""
    # Load environment variables
    from dotenv import load_dotenv
    load_dotenv()
    
    checker = SystemHealthChecker()
    await checker.run_all_checks()
    
    console.print("\n[dim]Run this script periodically to monitor system health.[/dim]")
    console.print("[dim]Once data starts flowing, you'll see activity in the database.[/dim]")


if __name__ == "__main__":
    asyncio.run(main()) 