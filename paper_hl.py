# paper_hl.py - The Free Paper Trading Adapter
# Save this file as: paper_hl.py

from typing import Any, List, Dict
from datetime import datetime, timedelta
import pandas as pd
import yfinance as yf

# Standard intervals for Yahoo Finance
TIME_INTERVALS = ("1m", "5m", "15m", "30m", "60m", "1d")

_interval_map = {
    '1m': lambda: timedelta(minutes=1),
    '5m': lambda: timedelta(minutes=5),
    '15m': lambda: timedelta(minutes=15),
    '30m': lambda: timedelta(minutes=30),
    '60m': lambda: timedelta(hours=1),
    '1d': lambda: timedelta(days=1),
}

class MockExchange:
    """
    Simulates a broker exchange. Tracks fake money and positions.
    """
    def __init__(self):
        self.positions = {}  # Stores current holdings { 'INFY': 10 }
        self.balance = 100000.0  # Fake starting cash: ₹1 Lakh
        print(f"\n{'='*40}")
        print(f"💰 PAPER TRADING ACCOUNT STARTED")
        print(f"💰 Starting Balance: ₹{self.balance:,.2f}")
        print(f"{'='*40}\n")

    def market_open(self, sym: str, is_buy: bool, sz: int):
        """
        Simulate placing an order.
        """
        # Fetch real-time price from Yahoo Finance
        # Resolve Yahoo Finance symbol — only append .NS for Indian stocks
        if sym.endswith('.NS') or sym.endswith('.BO'):
            yf_ticker = sym
        else:
            # Try as-is first (works for US stocks like NVDA, AAPL)
            yf_ticker = sym
        ticker = yf.Ticker(yf_ticker)
        try:
            current_price = ticker.fast_info['last_price']
        except:
            # Fallback if fast_info fails
            data = ticker.history(period='1d')
            current_price = data['Close'].iloc[-1]
            
        cost = current_price * sz
        action = "BUY" if is_buy else "SELL"

        if is_buy:
            if self.balance < cost:
                print(f"❌ [REJECTED] Insufficient funds for {sz} qty. Cost: ₹{cost:.2f}")
                return {"status": "failed"}
            self.balance -= cost
            self.positions[sym] = self.positions.get(sym, 0) + sz
        else:
            # We assume short selling is allowed for simplicity
            self.balance += cost
            self.positions[sym] = self.positions.get(sym, 0) - sz

        print(f"✅ [ORDER EXECUTED] {action} {sz} {sym} @ ₹{current_price:.2f}")
        print(f"   🧾 Wallet: ₹{self.balance:,.2f} | 📦 Position: {self.positions.get(sym, 0)}")
        return {"status": "ok", "price": current_price}

    def market_close(self, sym: str):
        """
        Close any existing position for the symbol.
        """
        qty = self.positions.get(sym, 0)
        if qty == 0:
            return {"status": "no_position"}
        
        print(f"🔄 Closing existing position ({qty} shares)...")
        is_buy = qty < 0  # If we are short, we buy to close.
        return self.market_open(sym, is_buy, abs(qty))

def dl_ohlc(sym: str, interval: str, start: datetime, end: datetime) -> List[Dict[str, Any]]:
    # Only append exchange suffix if not already present
    if not sym.endswith(".NS") and not sym.endswith(".BO") and '.' not in sym:
        # Default to NSE for Indian stocks; US stocks passed as-is (no dot)
        # Caller should pass sym like 'INFY.NS' or 'NVDA' explicitly
        pass  # Use sym as-is — resolved by caller via params['exchange']

    # Download data
    df = yf.download(sym, start=start, end=end, interval=interval, progress=False)
    
    if df.empty:
        return []

    # Reset index to access Date/Time
    df = df.reset_index()
    
    mapped_records = []
    for _, row in df.iterrows():
        # Handle yfinance column naming (it varies by version)
        ts = row.iloc[0]  # First column is always Date/Datetime
        
        # Safely extract scalar values
        o = float(row['Open'].iloc[0]) if isinstance(row['Open'], pd.Series) else float(row['Open'])
        h = float(row['High'].iloc[0]) if isinstance(row['High'], pd.Series) else float(row['High'])
        l = float(row['Low'].iloc[0]) if isinstance(row['Low'], pd.Series) else float(row['Low'])
        c = float(row['Close'].iloc[0]) if isinstance(row['Close'], pd.Series) else float(row['Close'])
        v = float(row['Volume'].iloc[0]) if isinstance(row['Volume'], pd.Series) else float(row['Volume'])

        mapped_records.append({
            't': int(ts.timestamp() * 1000),
            'T': int(ts.timestamp() * 1000) + 60000,
            'o': o, 'h': h, 'l': l, 'c': c, 'v': v
        })
    return mapped_records

def dl_ohlc_df(sym, interval, start, end):
    data = dl_ohlc(sym, interval, start, end)
    df = pd.DataFrame(data)
    if not df.empty:
        df['t'] = pd.to_datetime(df['t'], unit='ms')
        df['T'] = pd.to_datetime(df['T'], unit='ms')
    return df

def dl_last_candles(sym, interval, no_lags=5):
    now = datetime.now()
    delta = _interval_map[interval]
    # Fetch ample history to ensure we get enough candles
    start = now - (delta() * (no_lags + 50)) 
    return dl_ohlc(sym, interval, start, now)

def init(secret_key=None, address=None):
    # No authentication needed for paper trading
    exchange_adapter = MockExchange()
    return "PAPER_USER", None, exchange_adapter