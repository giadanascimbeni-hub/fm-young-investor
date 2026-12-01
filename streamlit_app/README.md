# Young Investor Portfolio — Streamlit app

Interactive backtest of the group's long-term portfolio (URTH 60 / EEM 15 / EUNH 15 / GLD 10, in EUR).
Same methodology as `2270_FM_Group_CI_Notebook.ipynb`.

## Files

| File | Role |
|---|---|
| `app.py` | the web page (sidebar controls, tabs, charts) |
| `core.py` | data download, backtest, performance measures (no Streamlit inside) |
| `requirements.txt` | libraries Streamlit Cloud installs |
| `.streamlit/config.toml` | colours and font |
| `make_snapshot.py` | saves `data/snapshot.csv`, a fallback if Yahoo/ECB are unreachable |

## Run it on your computer

```bash
pip install -r requirements.txt
python make_snapshot.py        # once, needs internet
streamlit run app.py
```

## Publish it (about 10 minutes)

1. Create a **public** GitHub repository and upload all files, including the `data/` folder with `snapshot.csv`.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app**, pick the repository, branch `main`, main file `app.py`, then **Deploy**.
4. Copy the app URL into the notebook header (`Streamlit app:`) and the repository URL next to it.

Notes: a free app goes to sleep after a few days without visitors (one click wakes it up). Open the link
yourselves before submitting, from a browser where you are not logged in.
