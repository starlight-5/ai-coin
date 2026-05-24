import sys
import subprocess
import os

print("Starting backtest automation...")
process = subprocess.Popen(
    [sys.executable, 'backtest_btc.py'],
    stdin=subprocess.PIPE,
    text=True
)

process.communicate("400\ny\n")
print("Backtest automation completed.")
