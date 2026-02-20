import argparse
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from hmmlearn import hmm
from sklearn.preprocessing import StandardScaler
import sys
import warnings
from datetime import datetime, timezone

# Suppress specific warnings for cleaner output
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

def get_args():
    parser = argparse.ArgumentParser(description="Market Regime Detection using Gaussian HMM")
    parser.add_argument("--ticker", type=str, default="^GSPC", help="Ticker symbol (default: ^GSPC)")
    parser.add_argument("--interval", type=str, default="1d", help="Data interval (default: 1d)")
    parser.add_argument("--days", type=int, default=730, help="Number of historical days (default: 730)")
    parser.add_argument("--end_date", type=str, default=None, help="End date (YYYY-MM-DD), defaults to current UTC date")
    return parser.parse_args()

def get_data(ticker="^GSPC", days=730, interval="1d", end_date=None):
    """
    Download historical data from yfinance.
    """
    if end_date is None:
        end_date = datetime.now(timezone.utc).strftime('%Y-%m-%d')
    
    # Calculate start date
    end_dt = pd.to_datetime(end_date).tz_localize(None)
    start_dt = end_dt - pd.Timedelta(days=days)
    start_date = start_dt.strftime('%Y-%m-%d')
    
    print(f"Downloading {ticker} data from {start_date} to {end_date} (Interval: {interval})...")
    
    try:
        data = yf.download(ticker, start=start_date, end=end_date, interval=interval, progress=False)
    except Exception as e:
        print(f"Error downloading data: {e}")
        sys.exit(1)

    if data.empty:
        print("No data downloaded. Please check your internet connection, ticker, or date range.")
        sys.exit(1)

    # Robust handling for MultiIndex columns
    if isinstance(data.columns, pd.MultiIndex):
        try:
            data.columns = data.columns.get_level_values(0)
        except IndexError:
            pass

    # Ensure columns are properly named (Title case)
    data.columns = [c.capitalize() for c in data.columns]

    required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
    
    missing_cols = [col for col in required_cols if col not in data.columns]
    if missing_cols:
        print(f"Error: Missing columns {missing_cols}. Available: {data.columns.tolist()}")
        sys.exit(1)

    return data[required_cols].copy()

def preprocess_features(data):
    """
    Feature engineering for HMM.
    """
    print("Preprocessing features...")
    df = data.copy()
    
    # 1. Log Returns
    df['Log_Returns'] = np.log(df['Close'] / df['Close'].shift(1))
    
    # 2. Range (High - Low) / Close
    df['Range'] = (df['High'] - df['Low']) / df['Close']
    
    # 3. Volume Change
    df['Volume'] = df['Volume'].replace(0, np.nan).ffill()
    df['Vol_Change'] = df['Volume'].pct_change()
    
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    
    return df

def train_hmm(df, n_components=7):
    """
    Train Gaussian HMM on features.
    """
    print(f"Training HMM with {n_components} components...")
    
    features = ['Log_Returns', 'Range', 'Vol_Change']
    X = df[features].values
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Train HMM
    model = hmm.GaussianHMM(n_components=n_components, 
                            covariance_type="full", 
                            n_iter=100, 
                            random_state=42,
                            verbose=False)
    # Give it more iterations for convergence
    model.n_iter = 200
    model.fit(X_scaled)
    
    # Predict regimes
    hidden_states = model.predict(X_scaled)
    df['Regime'] = hidden_states
    
    # Debug: Print the last 5 regimes and features to see what the model is "seeing"
    print("\nDEBUG: LAST 5 DATA POINTS (PRE-MAPPING)")
    print(df[['Close', 'Log_Returns', 'Regime']].tail())
    
    return model, df

def map_regimes(df):
    """
    Map regime numbers to descriptive names based on volatility and returns.
    """
    print("Mapping regimes to descriptive names...")
    
    # Calculate stats for each regime: volatility (std) and mean return
    stats = df.groupby('Regime')['Log_Returns'].agg(['std', 'mean'])
    
    # Fill NaN std with 0 (happens if a regime has only 1 data point)
    stats['std'] = stats['std'].fillna(0)

    # Rank by volatility (std): 0 = Lowest, 6 = Highest
    stats['vol_rank'] = stats['std'].rank(method='first').astype(int) - 1
    
    regime_map = {}
    
    for regime_id, row in stats.iterrows():
        rank = row['vol_rank']
        mean_ret = row['mean']
        is_pos = mean_ret > 0.0001 # Slightly more conservative than 0
        
        name = "Unknown"
        
        # New classification logic to fix misleading "Healthy Upward Trend"
        if rank == 6:
            name = "The Chaos Realm"
        elif rank == 0:
            name = "Steady Accumulation" if is_pos else "Quiet Pullback"
        elif rank <= 2:
            name = "Healthy Upward Trend" if is_pos else "Quiet Pullback"
        elif rank <= 5:
            name = "Volatile Breakout" if is_pos else "Bearish Capitulation"
        
        # Overwrite with Bullish Momentum if rank is mid-range and significantly positive
        if 2 <= rank <= 4 and mean_ret > 0.002:
            name = "Bullish Momentum"
            
        regime_map[regime_id] = name
        
    df['Regime_Name'] = df['Regime'].map(regime_map)
    df['Vol_Rank'] = df['Regime'].map(stats['vol_rank'])
    
    return df, regime_map

def plot_regimes(df, regime_map, ticker, filename_prefix="market_regimes"):
    """
    Plot Close price colored by identified regimes.
    """
    scatter_filename = f"{filename_prefix}_scatter.png"
    timeline_filename = f"{filename_prefix}.png" # Retaining old name convention for consistency if needed, or update
    
    print(f"Plotting regimes for {ticker}...")
    
    # Use tab10 colormap for distinct regimes
    cmap = plt.get_cmap('tab10', 10) 
    
    # Sort regimes by their Volatility Rank for consistent legend order
    regime_info = []
    for r_id in df['Regime'].unique():
        regime_info.append({
            'id': r_id,
            'name': regime_map[r_id],
            'rank': df[df['Regime'] == r_id]['Vol_Rank'].iloc[0]
        })
    
    regime_info.sort(key=lambda x: x['rank'])
    
    # --- Scatter Plot ---
    plt.figure(figsize=(15, 8))
    for info in regime_info:
        r_id = info['id']
        name = info['name']
        rank = info['rank']
        
        mask = df['Regime'] == r_id
        plt.scatter(df.index[mask], df['Close'][mask], 
                    s=10, label=f"R{rank}: {name}", 
                    color=cmap(r_id), alpha=0.7, edgecolors='none')
    
    plt.title(f'{ticker} Price Regimes (Gaussian HMM) - Scatter View')
    plt.xlabel('Date')
    plt.ylabel('Close Price')
    plt.legend(markerscale=2, title="Regime (Sorted by Volatility)", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(scatter_filename, dpi=300)
    plt.close()
    print(f"Saved {scatter_filename}")

    # --- Timeline Plot (Line with colored segments or just reuse scatter for simplicity) ---
    # For now, replicating the scatter as the "regimes.png" to match previous request structure
    # A true line plot with varying colors is harder in mpl without LineCollection. 
    # Sticking to scatter logic for the main plot as it's robust.
    
    plt.figure(figsize=(15, 8))
    for info in regime_info:
        r_id = info['id']
        name = info['name']
        rank = info['rank']
        
        mask = df['Regime'] == r_id
        plt.scatter(df.index[mask], df['Close'][mask], 
                    s=10, label=f"R{rank}: {name}", 
                    color=cmap(r_id), alpha=0.7, edgecolors='none')
    
    plt.title(f'{ticker} Price Regimes (Gaussian HMM)')
    plt.xlabel('Date')
    plt.ylabel('Close Price')
    plt.legend(markerscale=2, title="Regime (Sorted by Volatility)", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(timeline_filename, dpi=300)
    plt.close()
    print(f"Saved {timeline_filename}")


def print_summary(df, ticker):
    """
    Print summary statistics for each regime.
    """
    print("\n" + "="*80)
    print(f"              REGIME SUMMARY STATISTICS: {ticker}")
    print("="*80)
    
    grouped = df.groupby(['Regime', 'Regime_Name', 'Vol_Rank'])
    
    summary = pd.DataFrame()
    summary['Count'] = grouped['Log_Returns'].count()
    summary['Avg Return (%)'] = grouped['Log_Returns'].mean() * 100
    summary['Volatility (%)'] = grouped['Log_Returns'].std() * 100
    summary['Avg Range (%)'] = grouped['Range'].mean() * 100
    
    summary = summary.sort_index(level='Vol_Rank')
    summary = summary.reset_index()
    summary = summary[['Vol_Rank', 'Regime_Name', 'Count', 'Avg Return (%)', 'Volatility (%)', 'Avg Range (%)']]
    
    print(summary.to_string(index=False, float_format="%.4f"))
    print("-" * 80)
    print("Note: Sorted by Volatility Rank (0=Lowest, 6=Highest).")
    print("="*80 + "\n")

def main():
    args = get_args()
    
    # 1. Get Data
    data = get_data(ticker=args.ticker, days=args.days, interval=args.interval, end_date=args.end_date)
    
    # If the ticker is a crypto asset, we may want to adjust sensitivity
    is_crypto = "USD" in args.ticker
    
    # Preprocess
    df = preprocess_features(data)
    
    # Train Model
    # For crypto, maybe fewer components? Or just stick to 7.
    model, df_labeled = train_hmm(df)
    
    # 4. Map Regimes to Names
    df_labeled, regime_map = map_regimes(df_labeled)
    
    # 5. Summary
    print_summary(df_labeled, args.ticker)
    
    # 6. Current Status
    current_regime = df_labeled['Regime_Name'].iloc[-1]
    
    # Overwrite check for trend consistency
    lookback = 6 if args.interval == '1h' else 3
    if len(df_labeled) >= lookback:
        recent_mean = df_labeled['Log_Returns'].tail(lookback).mean()
        # Debug
        # print(f"DEBUG: recent_mean={recent_mean}")
        if recent_mean < -0.0005 and "Upward" in current_regime:
            current_regime = "Quiet Pullback"
        elif recent_mean < -0.003 and ("Upward" in current_regime or "Momentum" in current_regime):
            current_regime = "Bearish Capitulation"

    print(f"\nCURRENT MARKET REGIME: {current_regime}")
    
    # 7. Plot
    # Sanitize ticker for filename
    safe_ticker = args.ticker.replace('^', '').replace('=', '').replace('-', '_')
    plot_regimes(df_labeled, regime_map, args.ticker, filename_prefix=f"{safe_ticker}_regimes")
    
    print("Script completed successfully.")

if __name__ == "__main__":
    main()
