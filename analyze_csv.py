import pandas as pd
import os

csv_path = r'c:\ai-coin\ai\trading_data_for_ai.csv'
if not os.path.exists(csv_path):
    print("CSV file not found!")
else:
    df = pd.read_csv(csv_path)
    total_trades = len(df)
    winners = len(df[df['label'] == 1])
    losers = len(df[df['label'] == 0])
    win_rate = (winners / total_trades) * 100 if total_trades > 0 else 0
    
    print(f"Total Trades Collected: {total_trades}")
    print(f"Winners (label=1): {winners}")
    print(f"Losers (label=0): {losers}")
    print(f"Overall Win Rate: {win_rate:.2f}%")
