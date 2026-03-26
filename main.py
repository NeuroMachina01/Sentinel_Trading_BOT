"""
Main Trading Application

This is the entry point for a cryptocurrency trading bot that:
1. Connects to live market data via WebSocket
2. Monitors price updates in real-time
3. Executes trades at fixed intervals using a predictive model
4. Handles connection failures with automatic reconnection

The bot operates on a time-based schedule (e.g., every 1 hour) and uses
a linear regression model to predict future price movements and generate
trading signals.

Architecture:
- Async WebSocket connection for real-time price feeds
- Periodic trading execution (synchronized to interval boundaries)
- Historical data initialization for feature calculation
- Automatic reconnection with exponential backoff

Configuration:
- All parameters are defined in the 'params' dictionary
- Model weights and bias are loaded from params['model']
- Trading symbol and interval from params['sym'] and params['interval']

Required Environment Variables:
- HL_SECRET: API secret key for the exchange
- HL_WALLET: Wallet address for trading
"""

import asyncio
import os
import paper_hl as hl
import models
import strategy
import yfinance as yf

from typing import List, Tuple
from datetime import datetime, timezone
from stream import LogReturn

# Global variable to store the most recent price from WebSocket
# Used by the periodic trading task to access latest market data
last_price = None

# Configuration parameters for the trading strategy
# All strategy settings are centralized here for easy modification
params = {
    'sym': 'NVDA',      # Trading symbol
    'exchange': 'US',   # 'US' for US stocks, 'NSE' for Indian stocks, 'BSE' for BSE
    'interval': '1m',   # Trading frequency
    'model': {
        'weight': [0.13794529, -0.11936009, -0.07034568],  # Multi-feature coefficients
        'bias': 0.32434616  # Model intercept
    }
}


def interval_mins(interval: str) -> int:
    """
    Convert a time interval string to minutes.

    Supports standard trading intervals:
    - 'Xm' for minutes (e.g., '15m' = 15 minutes)
    - 'Xh' for hours (e.g., '1h' = 60 minutes)
    - 'Xd' for days (e.g., '1d' = 1440 minutes)

    Args:
        interval: Time interval string (e.g., '1h', '15m', '1d')

    Returns:
        Number of minutes in the interval

    Raises:
        ValueError: If interval format is invalid

    Example:
        >>> interval_mins('1h')
        60
        >>> interval_mins('15m')
        15
        >>> interval_mins('1d')
        1440
    """
    # Extract the time unit (last character)
    dur = interval[-1]

    if dur == "h":
        # Hours: extract number and convert to minutes
        no_hours = int(interval[:-1])
        return no_hours * 60
    elif dur == "m":
        # Minutes: extract number directly
        no_minutes = int(interval[:-1])
        return no_minutes
    elif dur == 'd':
        # Days: extract number and convert to minutes
        no_days = int(interval[:-1])
        return no_days * 60 * 24

    # Invalid format
    raise ValueError(f"Invalid interval: {interval}")


def resolve_sym(sym: str) -> str:
    """Append the correct Yahoo Finance suffix based on params['exchange']."""
    if sym.endswith('.NS') or sym.endswith('.BO') or '.' in sym:
        return sym  # Already resolved
    exchange = params.get('exchange', 'US').upper()
    if exchange == 'NSE':
        return f"{sym}.NS"
    elif exchange == 'BSE':
        return f"{sym}.BO"
    return sym  # US stocks need no suffix


def dl_prices_ts(coin: str, interval: str) -> List[Tuple[int, str]]:
    """
    Download historical price data for a trading pair.

    Fetches candlestick data from the exchange API and converts it to
    a simple list of (timestamp, price) tuples. This data is used to
    initialize the lag calculator with historical context before live trading.

    Args:
        coin: Cryptocurrency symbol (e.g., 'BTCUSD')
        interval: Time interval (e.g., '1h')

    Returns:
        List of (timestamp, price) tuples where:
        - timestamp: Unix timestamp as float (seconds since epoch)
        - price: Closing price as string

    Example:
        >>> prices = dl_prices_ts('BTC', '1h')
        >>> # Returns: [(1640000000.0, '50000.0'), ...]
        >>> for ts, price in prices[-5:]:
        ...     dt = datetime.fromtimestamp(ts)
        ...     print(f"{dt}: ${price}")
    """
    # Download candle data from the exchange API
    candles = hl.dl_last_candles(resolve_sym(coin), interval)

    # Convert the downloaded candle data to a list of tuples:
    #   - timestamp converted from milliseconds to seconds
    #   - closing price as a string
    prices = [(candle['t'], candle['c']) for candle in candles]

    # Return the list of price tuples
    return prices


async def trade_periodically(interval: str, strat) -> None:
    """
    Execute trades at fixed time intervals, synchronized to interval boundaries.

    This async task runs continuously and executes trades exactly at the start
    of each interval period (e.g., at :00 for 1h intervals, at :00, :15, :30, :45
    for 15m intervals). It uses the most recent price from the WebSocket feed.

    Timing example for '1h' interval:
    - Current time: 10:37:45
    - Next execution: 11:00:00
    - Wait time: 22 minutes, 15 seconds

    Args:
        interval: Trading interval string (e.g., '1h', '15m')
        strat: Strategy instance with on_tick() method

    Global variables used:
        last_price: Most recent price from WebSocket feed

    Example output:
        --- [Sync Every 1h] 11:00:00 | Price: 50123.45 | Lag: 0.0024 | Forecast: 0.0001 ---
    """
    global last_price

    # Convert interval to minutes for timing calculations
    no_mins = interval_mins(interval)
    period_mins = max(1, no_mins)  # Ensure at least 1 minute

    while True:
        now = datetime.now(timezone.utc)

        # Total minutes elapsed since midnight — works for any interval including 1d
        total_mins_today = now.hour * 60 + now.minute

        # How many minutes past the last interval boundary
        mins_past = total_mins_today % period_mins

        # Seconds until the next interval boundary
        seconds_until_next = (
                (period_mins - mins_past) * 60
                - now.second
                - (now.microsecond / 1_000_000.0)
        )

        print(f"[Scheduler] Next trade in {seconds_until_next/60:.1f} minutes")

        # Wait until the next interval (tiny buffer to ensure we cross)
        await asyncio.sleep(seconds_until_next + 0.001)

        # Step 4: Execute trade at the interval boundary
        execution_time = datetime.now(timezone.utc)

        if last_price:
            # Process the price tick through the strategy
            tick = strat.on_tick(last_price)
            if tick:
                print(
                    f"--- [Sync Every {interval}] {execution_time.strftime('%H:%M:%S')} | "
                    f"Price: {last_price} | Lag: {tick.lag} | Forecast: {tick.y_hat} ---"
                )
        else:
            # No price data available yet
            print(
                f"--- [Sync Every {interval}] {execution_time.strftime('%H:%M:%S')} | "
                f"Price: {last_price} ---"
            )


async def connect_and_listen(interval: str, strat) -> None:
    """
    Poll Yahoo Finance every 60 seconds for the latest price (paper trading).

    Replaces the WebSocket feed — paper_hl has no live WebSocket, so we
    fetch the current price via yfinance and update last_price on a loop.
    The periodic trading task runs in parallel and fires at interval boundaries.

    Args:
        interval: Trading interval for periodic execution
        strat: Strategy instance containing coin symbol and trading logic
    """
    global last_price

    # Resolve the correct Yahoo Finance ticker symbol based on exchange
    sym = strat.coin
    exchange = params.get('exchange', 'US').upper()
    if sym.endswith('.NS') or sym.endswith('.BO'):
        yf_sym = sym  # Already has suffix
    elif exchange == 'NSE':
        yf_sym = f"{sym}.NS"
    elif exchange == 'BSE':
        yf_sym = f"{sym}.BO"
    else:
        yf_sym = sym  # US stock — use as-is (e.g., NVDA, AAPL)

    ticker = yf.Ticker(yf_sym)
    print(f"📡 Connected to {yf_sym} price feed (polling Yahoo Finance every 60s)")

    # Start the background timer task for periodic trading
    timer_task = asyncio.create_task(trade_periodically(interval, strat))

    try:
        while True:
            try:
                # Fetch latest price from Yahoo Finance
                price = ticker.fast_info['last_price']
                if price:
                    last_price = float(price)
                    print(f"[Price Update] {sym}: ₹{last_price:.2f}")
            except Exception as e:
                print(f"[Price fetch error] {e}")

            # Poll every 60 seconds — Yahoo Finance rate-limits faster requests
            await asyncio.sleep(60)

    finally:
        timer_task.cancel()


def create_model() -> models.LinReg:
    """
    Create and initialize the prediction model from params configuration.

    Loads model parameters from the global params dictionary and constructs
    a linear regression model. The parameters should be pre-trained values
    obtained from backtesting or model training.

    Returns:
        Initialized LinReg model ready for prediction

    Configuration used:
        params['model']['weight']: Model coefficient
        params['model']['bias']: Model intercept

    Note:
        The negative weight in default params suggests a mean-reversion strategy
        (predicting prices will move opposite to recent returns).

    Example:
        >>> model = create_model()
        >>> prediction = model.predict(0.001)  # Predict with log return of 0.001
    """
    # Extract model parameters from global configuration
    model_params = params['model']
    weight = model_params['weight']
    bias = model_params['bias']

    return models.LinReg(weight, bias)


def create_strategy(exchange) -> strategy.BasicTakerStrat:
    """
    Create and initialize the trading strategy from params configuration.

    This function:
    1. Extracts configuration from global params dictionary
    2. Creates the prediction model
    3. Initializes the lag calculator (LogReturn)
    4. Downloads historical price data
    5. Warms up the lag calculator with historical prices
    6. Constructs the complete strategy instance

    Args:
        exchange: Exchange client for executing trades

    Returns:
        Fully initialized BasicTakerStrat ready for live trading

    Configuration used:
        params['sym']: Trading symbol (e.g., 'BTCUSD')
        params['interval']: Time interval for historical data

    Example:
        >>> exchange = hl.init(secret, wallet)[2]
        >>> strat = create_strategy(exchange)
        >>> # Strategy is now ready to process live ticks
    """
    # Extract configuration from params
    coin = params['sym']
    interval = params['interval']

    # Create the prediction model
    model = create_model()

    # Define position size per trade (0.0002 BTC)
    trade_sz = 0.0002

    # Create the lag/feature calculator
    lag = LogReturn()

    # Download historical prices to warm up the lag calculator
    # This ensures the first live trade has proper context
    prices = dl_prices_ts(coin, interval)
    for _, price in prices:
        lag.on_tick(float(price))

    # Construct the complete strategy with all components
    return strategy.BasicTakerStrat(exchange, coin, model, trade_sz, lag)


async def main() -> None:
    """
    Main application entry point.

    This function:
    1. Loads credentials from environment variables
    2. Initializes the exchange connection
    3. Creates the trading strategy (using params configuration)
    4. Runs the WebSocket listener with automatic reconnection
    5. Handles connection failures with exponential backoff

    The application runs indefinitely, reconnecting automatically if
    the WebSocket connection drops for any reason.

    Configuration:
        Uses params['interval'] for trading frequency and validation

    Environment variables required:
        HL_SECRET: Exchange API secret key
        HL_WALLET: Wallet address for trading

    Reconnection strategy:
        - Initial backoff: 1 second
        - Max backoff: 30 seconds
        - Doubles on each failure (exponential backoff)
        - Resets to 1 second on successful connection

    Example:
        $ export HL_SECRET="your_secret_key"
        $ export HL_WALLET="your_wallet_address"
        $ python main.py
    """
    backoff = 1  # Initial reconnection delay in seconds
    interval = params['interval']  # Get trading interval from params

    # Credentials not required for paper trading — paper_hl.init() ignores them
    secret_key = os.environ.get("HL_SECRET", "")
    wallet = os.environ.get("HL_WALLET", "")

    # Initialize exchange connection and get client
    address, info, exchange = hl.init(secret_key, wallet)

    # Create the trading strategy using params configuration
    strat = create_strategy(exchange)

    # Validate interval is supported by the exchange
    if interval not in hl.TIME_INTERVALS:
        raise Exception(f"Invalid time interval: {interval}")

    # Main connection loop with automatic reconnection
    while True:
        try:
            # Connect to WebSocket and start trading
            await connect_and_listen(interval, strat)
            backoff = 1  # Reset backoff on clean exit

        except OSError as e:
            # Connection/network error — wait before retrying
            print(f"Error: {e}. Retrying in {backoff}s...")
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 30)


# Application entry point
# Note: URL constant for WebSocket connection should be defined
# (missing from provided code - likely defined in hl module)
asyncio.run(main())