import os
import time
import logging
import datetime
from typing import Dict, List, Any, Optional, Union, Set
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.progress import Progress, TextColumn, BarColumn, TimeElapsedColumn, SpinnerColumn
from rich.text import Text
from rich.style import Style
from rich.tree import Tree
from rich.box import ROUNDED
from rich.layout import Layout
from rich.live import Live
from rich.progress_bar import ProgressBar
import threading

# Configure file-based logging for all the standard logs
log_dir = os.path.join(os.getcwd(), "logs")
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, f"pipeline_debug_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

# Configure basic logging to file
file_handler = logging.FileHandler(log_file)
file_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))

# Get the root logger and add our file handler
root_logger = logging.getLogger()
root_logger.addHandler(file_handler)
root_logger.setLevel(logging.DEBUG)  # Capture everything in the file

# Console for rich output
console = Console()

# Thread-local storage to track Live displays
_thread_local = threading.local()

class Timer:
    """Simple timer class for performance tracking"""
    def __init__(self, name: str):
        self.name = name
        self.start_time = time.perf_counter()
        self.end_time = None
        self.elapsed = None
    
    def stop(self):
        """Stop the timer and calculate elapsed time"""
        self.end_time = time.perf_counter()
        self.elapsed = self.end_time - self.start_time
        return self.elapsed
    
    def __str__(self):
        if self.elapsed is None:
            return f"Timer '{self.name}' (running)"
        return f"Timer '{self.name}': {self.elapsed:.3f}s"


class RichLogger:
    """Enhanced logging with rich visualizations for Crypto Pipeline"""
    
    def __init__(self, module_name: str):
        """Initialize the rich logger for a specific module
        
        Args:
            module_name: Name of the module using this logger
        """
        self.module_name = module_name
        self.console = console
        # Get a standard logger that will write to the file
        self.file_logger = logging.getLogger(module_name)
        # Current active timers
        self.timers: Dict[str, Timer] = {}
        # Token metadata cache (mint -> name)
        self.token_names: Dict[str, str] = {
            'EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v': 'USDC',
            'So11111111111111111111111111111111111111112': 'SOL (Wrapped)',
            'mSoLzYCxHdYgdzU16g5QSh3i5K3z3KZK7ytfqcJm7So': 'mSOL',
            'Es9vMFrzaCERmJfrF4H2FYD4KCoNkY11McCe8BenwNYB': 'USDT'
        }
        # Lock for thread safety
        self.lock = threading.Lock()
    
    def start_timer(self, name: str) -> Timer:
        """Start a new timer with the given name
        
        Args:
            name: Name of the timer
            
        Returns:
            The timer object
        """
        with self.lock:
            timer = Timer(name)
            self.timers[name] = timer
            self.file_logger.debug(f"Started timer: {name}")
            return timer
    
    def stop_timer(self, name: str) -> Optional[float]:
        """Stop a timer and return elapsed time
        
        Args:
            name: Name of the timer to stop
            
        Returns:
            Elapsed time in seconds or None if timer not found
        """
        with self.lock:
            if name in self.timers:
                elapsed = self.timers[name].stop()
                self.file_logger.debug(f"Stopped timer: {name}, elapsed: {elapsed:.3f}s")
                return elapsed
            return None
    
    def debug(self, message: str, *args, **kwargs):
        """Log a debug message (file only)"""
        self.file_logger.debug(message, *args, **kwargs)
    
    def info(self, message: str, *args, **kwargs):
        """Log an info message (file only)"""
        self.file_logger.info(message, *args, **kwargs)
    
    def warning(self, message: str, *args, **kwargs):
        """Log a warning message (file only)"""
        self.file_logger.warning(message, *args, **kwargs)
    
    def error(self, message: str, *args, **kwargs):
        """Log an error message (file only)"""
        self.file_logger.error(message, *args, **kwargs)
    
    def critical(self, message: str, *args, **kwargs):
        """Log a critical message (file only + simple console notification)"""
        self.file_logger.critical(message, *args, **kwargs)
        self.console.print(f"[bold red]{message}[/bold red]")
    
    def log_response_data(self, response_type: str, data: Any, raw_response: Optional[str] = None):
        """Log detailed API response data to the file
        
        Args:
            response_type: Type of response (e.g., "Helius getTokenLargestAccounts")
            data: Parsed response data
            raw_response: Optional raw response text
        """
        self.file_logger.debug(f"=== {response_type} Response Data ===")
        self.file_logger.debug(f"Parsed data: {data}")
        if raw_response:
            # Limit raw response logging to avoid huge log files
            if len(raw_response) > 5000:
                self.file_logger.debug(f"Raw response (truncated): {raw_response[:5000]}...")
            else:
                self.file_logger.debug(f"Raw response: {raw_response}")
    
    def token_name(self, mint: str) -> str:
        """Get token name from cache or return abbreviated mint
        
        Args:
            mint: Token mint address
            
        Returns:
            Token name if known, otherwise abbreviated mint (first 5...last 5 chars)
        """
        with self.lock:
            if mint in self.token_names:
                return self.token_names[mint]
            if not mint:
                return "UNKNOWN"
            return f"{mint[:5]}...{mint[-5:]}"
    
    def wallet_display(self, wallet: str) -> str:
        """Format wallet address for display
        
        Args:
            wallet: Wallet public key
            
        Returns:
            Formatted wallet address (first 5...last 5 chars)
        """
        if not wallet:
            return "UNKNOWN"
        return f"{wallet[:5]}...{wallet[-5:]}"
    
    def print_wallet_header(self, wallet: str):
        """Print a beautiful header for wallet operations
        
        Args:
            wallet: Wallet public key
        """
        self.console.print()
        self.console.print(Panel(
            f"[bold cyan]Wallet:[/bold cyan] [yellow]{wallet}[/yellow]",
            title="[bold blue]Crawling Wallet[/bold blue]",
            border_style="blue",
            expand=False
        ))
    
    def print_token_header(self, mint: str):
        """Print a beautiful header for token operations
        
        Args:
            mint: Token mint address
        """
        token_name = self.token_name(mint)
        self.console.print()
        self.console.print(Panel(
            f"[bold cyan]Token:[/bold cyan] [yellow]{token_name}[/yellow] [dim cyan]({mint})[/dim cyan]",
            title="[bold magenta]Processing Token[/bold magenta]",
            border_style="magenta",
            expand=False
        ))
    
    def print_holder_stats(self, 
                         mint: str, 
                         elapsed_time: float,
                         total_accounts: int,
                         holder_count: int,
                         skipped: Dict[str, int], 
                         added_to_queue: int):
        """Print beautiful stats for token holder processing
        
        Args:
            mint: Token mint address
            elapsed_time: Total processing time in seconds
            total_accounts: Total token accounts processed
            holder_count: Number of holder wallets found 
            skipped: Dict of skip reasons to counts
            added_to_queue: Number of wallets added to the queue
        """
        token_name = self.token_name(mint)
        
        # Create main table 
        table = Table(title=f"Token Holder Stats: {token_name}", box=ROUNDED, border_style="cyan")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="yellow")
        
        table.add_row("Token", f"{token_name} ({mint})")
        table.add_row("Total Time", f"{elapsed_time:.2f}s")
        table.add_row("Token Accounts", str(total_accounts))
        table.add_row("Holder Wallets", str(holder_count))
        table.add_row("Added to Queue", f"{added_to_queue} wallets")
        
        # Add skipped stats if any
        if skipped:
            skip_table = Table(box=None, show_header=False, padding=(0,2,0,0))
            skip_table.add_column(style="blue")
            skip_table.add_column(style="red")
            
            for reason, count in skipped.items():
                skip_table.add_row(reason, str(count))
            
            table.add_row("Skipped", "")
            table.add_row("", skip_table)
        
        self.console.print(table)
    
    def print_tx_stats(self,
                     wallet: str,
                     elapsed_time: float,
                     tx_count: int,
                     swap_count: int,
                     tokens: Set[str],
                     new_tokens: int):
        """Print beautiful stats for wallet transaction processing
        
        Args:
            wallet: Wallet public key
            elapsed_time: Total processing time in seconds
            tx_count: Total transactions processed
            swap_count: Number of swaps found
            tokens: Set of token mints found in swaps
            new_tokens: Number of new tokens added to the queue
        """
        # Create main table
        table = Table(title=f"Wallet Transaction Stats: {wallet[:8]}...", box=ROUNDED, border_style="blue")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="yellow")
        
        table.add_row("Wallet", wallet)
        table.add_row("Total Time", f"{elapsed_time:.2f}s")
        table.add_row("Transactions", str(tx_count))
        table.add_row("Swaps Found", str(swap_count))
        table.add_row("New Tokens", str(new_tokens))
        
        # Add token table if any found
        if tokens:
            token_table = Table(box=None, show_header=True, padding=(0,2,0,0))
            token_table.add_column("Token", style="green")
            token_table.add_column("Mint", style="blue")
            
            for mint in tokens:
                token_table.add_row(self.token_name(mint), mint)
            
            if len(tokens) > 5:
                # Just show first 5 if there are many
                for i, mint in enumerate(list(tokens)[:5]):
                    token_table.add_row(self.token_name(mint), mint)
                token_table.add_row("...", f"({len(tokens) - 5} more)")
            else:
                for mint in tokens:
                    token_table.add_row(self.token_name(mint), mint)
            
            table.add_row("Tokens", "")
            table.add_row("", token_table)
        
        self.console.print(table)
    
    def print_api_call_start(self, endpoint: str, params: Dict[str, Any]):
        """Print info about API call being made
        
        Args:
            endpoint: API endpoint
            params: Call parameters
        """
        self.console.print(
            Panel(
                f"[bold cyan]Endpoint:[/bold cyan] [yellow]{endpoint}[/yellow]\n"
                f"[bold cyan]Params:[/bold cyan] {params}",
                title="[bold green]API Call Started[/bold green]",
                border_style="green",
                expand=False
            )
        )
    
    def print_api_call_result(self, 
                            endpoint: str, 
                            elapsed: float, 
                            success: bool,
                            result: Optional[Dict[str, Any]] = None,
                            error: Optional[str] = None):
        """Print result of API call
        
        Args:
            endpoint: API endpoint
            elapsed: Time taken for the call
            success: Whether the call was successful
            result: Optional summary of the successful result
            error: Optional error message
        """
        content = [f"[bold cyan]Endpoint:[/bold cyan] [yellow]{endpoint}[/yellow]",
                  f"[bold cyan]Time:[/bold cyan] [yellow]{elapsed:.2f}s[/yellow]"]
        
        if success and result:
            for key, value in result.items():
                if isinstance(value, (list, dict)) and len(str(value)) > 100:
                    # Truncate long values
                    content.append(f"[bold cyan]{key}:[/bold cyan] {type(value).__name__}[dim] (too large to display)[/dim]")
                else:
                    content.append(f"[bold cyan]{key}:[/bold cyan] {value}")
        elif error:
            content.append(f"[bold red]Error:[/bold red] {error}")
            
        self.console.print(
            Panel(
                "\n".join(content),
                title=f"[bold {'green' if success else 'red'}]API Call {'Completed' if success else 'Failed'}[/bold {'green' if success else 'red'}]",
                border_style="green" if success else "red",
                expand=False
            )
        )
    
    def create_progress(self, description: str, total: Optional[int] = None) -> Progress:
        """Create a rich progress bar
        
        Args:
            description: Description of the task
            total: Optional total steps (can be None for indeterminate)
            
        Returns:
            A rich Progress object
        """
        # Check if we're inside a Live context
        if hasattr(_thread_local, 'in_live_context') and _thread_local.in_live_context:
            # Create a simpler progress bar without spinners if inside a Live context
            return Progress(
                TextColumn("[bold blue]{task.description}"),
                BarColumn(),
                TextColumn("[bold cyan]{task.completed}/{task.total}"),
                console=self.console,
                expand=True
            )
        else:
            # Create a full-featured progress bar if not in a Live context
            return Progress(
                SpinnerColumn(),
                TextColumn("[bold blue]{task.description}"),
                BarColumn(bar_width=40),
                TextColumn("[bold cyan]{task.completed}/{task.total}"),
                TimeElapsedColumn(),
                console=self.console,
                transient=True
            )
    
    def print_swap_details(self, swap):
        """Print rich details about a swap
        
        Args:
            swap: Swap data
        """
        # Example formats - adjust based on your actual swap data structure
        timestamp = swap.get("block_time", "Unknown")
        in_token = self.token_name(swap.get("mint_in", ""))
        out_token = self.token_name(swap.get("mint_out", ""))
        qty_in = swap.get("qty_in", 0)
        qty_out = swap.get("qty_out", 0)
        sig = swap.get("tx_sig", "Unknown")
        
        self.console.print(
            Panel(
                f"[bold cyan]Time:[/bold cyan] [yellow]{timestamp}[/yellow]\n"
                f"[bold cyan]Swap:[/bold cyan] [green]{qty_in} {in_token}[/green] → [green]{qty_out} {out_token}[/green]\n"
                f"[bold cyan]Transaction:[/bold cyan] [dim]{sig}[/dim]",
                title="[bold green]Swap Detected[/bold green]",
                border_style="green",
                expand=False
            )
        )
    
    def print_error(self, context: str, error_message: str, details: Optional[str] = None):
        """Print a rich error message
        
        Args:
            context: Where the error occurred
            error_message: Main error message
            details: Optional additional details
        """
        content = [f"[bold red]Error:[/bold red] {error_message}"]
        if details:
            content.append(f"[bold cyan]Details:[/bold cyan] {details}")
            
        self.console.print(
            Panel(
                "\n".join(content),
                title=f"[bold red]Error in {context}[/bold red]",
                border_style="red",
                expand=False
            )
        )
        
    def print_rate_limit(self, endpoint: str, cooldown: float, attempt: int, max_attempts: int):
        """Print information about a rate limit hit
        
        Args:
            endpoint: API endpoint that was rate limited
            cooldown: Cooldown time in seconds
            attempt: Current attempt number
            max_attempts: Maximum attempts allowed
        """
        self.console.print(
            Panel(
                f"[bold yellow]Endpoint:[/bold yellow] {endpoint}\n"
                f"[bold yellow]Cooling down for:[/bold yellow] {cooldown:.1f}s\n"
                f"[bold yellow]Attempt:[/bold yellow] {attempt}/{max_attempts}",
                title="[bold red]Rate Limited (429)[/bold red]",
                border_style="red",
                expand=False
            )
        )
    
    async def fetch_token_names(self, conn, mints: List[str]):
        """Fetch token names from the database and update the token_names dictionary
        
        Args:
            conn: Database connection (DuckDB or asyncpg connection)
            mints: List of token mint addresses to fetch names for
        """
        self.debug(f"Fetching token names for {len(mints)} mints")
        
        # Filter out mints we already have
        mints_to_fetch = [mint for mint in mints if mint not in self.token_names]
        
        if not mints_to_fetch:
            self.debug("All token names already cached")
            return
            
        try:
            # Try to query the database for token names
            # This query will need to be adjusted based on your schema
            query = """
            SELECT mint, symbol, name 
            FROM token_metadata 
            WHERE mint IN (SELECT UNNEST($1::TEXT[]))
            """
            
            # Execute the query - need to handle both DuckDB and asyncpg connections
            # For asyncpg:
            try:
                token_data = await conn.fetch(query, mints_to_fetch)
                for row in token_data:
                    mint = row['mint']
                    symbol = row['symbol']
                    name = row['name']
                    
                    # Prefer symbol, fall back to name
                    token_name = symbol if symbol else name
                    if token_name:
                        self.token_names[mint] = token_name
                        self.debug(f"Added token name for {mint}: {token_name}")
            except (AttributeError, TypeError):
                # Might be DuckDB instead of asyncpg
                # This will need to be implemented based on your DuckDB interface
                pass
                
        except Exception as e:
            self.error(f"Error fetching token names: {e}")
            
        self.debug(f"Updated token names cache, now contains {len(self.token_names)} tokens")
        
    def update_token_name(self, mint: str, name: str):
        """Manually update a token name
        
        Args:
            mint: Token mint address
            name: Token name/symbol to use
        """
        if mint and name:
            self.token_names[mint] = name
            self.debug(f"Manually updated token name: {mint} -> {name}")

class Dashboard:
    """
    Unified dashboard for terminal UI/UX using rich Layout and Live.
    Shows stats, status, errors, and recent actions in a single, beautiful view.
    """
    def __init__(self, stats_obj=None):
        self.stats = stats_obj  # Should be a Stats instance or similar
        self.status_message = "[yellow]Starting...[/yellow]"
        self.status_color = "yellow"
        self.errors = []
        self.recent_actions = []  # List of (timestamp, message, style)
        self.max_actions = 8
        self.lock = threading.Lock()

    def set_status(self, message, color="yellow"):
        with self.lock:
            self.status_message = message
            self.status_color = color

    def add_error(self, message):
        with self.lock:
            self.errors.append(message)
            if len(self.errors) > 3:
                self.errors = self.errors[-3:]

    def add_action(self, message, style="white"):
        with self.lock:
            ts = datetime.datetime.now().strftime("%H:%M:%S")
            self.recent_actions.append((ts, message, style))
            if len(self.recent_actions) > self.max_actions:
                self.recent_actions = self.recent_actions[-self.max_actions:]

    def render(self):
        """
        Returns a rich Layout object representing the current dashboard state.
        """
        layout = Layout()
        layout.split_column(
            Layout(name="header", size=3),
            Layout(name="main", ratio=2),
            Layout(name="footer", size=10)
        )
        # Header: Title and status
        layout["header"].split_row(
            Layout(self._render_title(), name="title"),
            Layout(self._render_status(), name="status", size=40)
        )
        # Main: Stats and errors
        layout["main"].split_row(
            Layout(self._render_stats(), name="stats", size=40),
            Layout(self._render_errors(), name="errors", size=60),
            Layout(self._render_actions(), name="actions")
        )
        # Footer: Recent actions
        layout["footer"].update(self._render_actions(full=True))
        return layout

    def _render_title(self):
        return Panel(
            Text("Solana Token-Centric Crawler Dashboard", style="bold magenta"),
            style="bold magenta",
            border_style="magenta",
            padding=(0,2),
            expand=True
        )

    def _render_status(self):
        return Panel(
            Text.from_markup(self.status_message),
            title="Status",
            style=f"bold {self.status_color}",
            border_style=self.status_color,
            expand=True
        )

    def _render_stats(self):
        if self.stats:
            table = self.stats.summary_table()
        else:
            table = Table(title="Crawler Stats", box=ROUNDED, style="bold cyan")
            table.add_column("Metric", style="bold yellow")
            table.add_column("Count", style="bold white")
            table.add_row("-", "-")
        return Panel(table, title="Stats", border_style="cyan", expand=True)

    def _render_errors(self):
        if not self.errors:
            return Panel("[green]No recent errors[/green]", title="Errors", style="bold green", border_style="green", expand=True)
        error_text = "\n".join(f"[red]{e}[/red]" for e in self.errors)
        return Panel(Text.from_markup(error_text), title="Errors", style="bold red", border_style="red", expand=True)

    def _render_actions(self, full=False):
        actions = self.recent_actions if full else self.recent_actions[-3:]
        table = Table(title="Recent Actions" if full else "Last Actions", box=ROUNDED, show_header=False)
        table.add_column("Time", style="dim")
        table.add_column("Action", style="white")
        for ts, msg, style in actions:
            table.add_row(ts, f"[{style}]{msg}[/{style}]")
        return Panel(table, border_style="blue", expand=True) 