"""Run ONCE on your own computer (needs internet): python make_snapshot.py
Saves data/snapshot.csv. The app uses it as a fallback if Yahoo Finance or the
ECB API are unreachable (this happens now and then on Streamlit Cloud)."""
from core import download_live

df = download_live()
df.to_csv("data/snapshot.csv")
print(f"Saved data/snapshot.csv: {df.shape[0]} months, columns = {list(df.columns)}")
