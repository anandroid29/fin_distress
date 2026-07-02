import yfinance as yf
import pandas as pd
import numpy as np

def first_available(df, candidates):
    """Return (value, label_used) for the first candidate label present in df.index.

    Banks/financials don't file a classified balance sheet or report EBIT, so
    the standard Altman labels are often missing entirely — candidates after
    the first are bank-appropriate proxies, not the textbook definition.
    """
    for label in candidates:
        if label in df.index:
            return df.loc[label].iloc[0], label
    raise KeyError(f"None of {candidates} found in index: {df.index.tolist()}")

def compute_z(total_assets, current_assets, current_liabilities, retained_earnings,
              total_liabilities, ebit, sales, market_cap):
    working_capital = current_assets - current_liabilities

    X1 = working_capital / total_assets
    X2 = retained_earnings / total_assets
    X3 = ebit / total_assets
    X4 = market_cap / total_liabilities
    X5 = sales / total_assets

    Z = 1.2*X1 + 1.4*X2 + 3.3*X3 + 0.6*X4 + 1.0*X5
    zone = 'Safe' if Z > 2.99 else ('Grey' if Z >= 1.81 else 'Distress')

    return {'X1': X1, 'X2': X2, 'X3': X3, 'X4': X4, 'X5': X5, 'Z_score': Z, 'zone': zone}

def get_altman_inputs(ticker):
    t = yf.Ticker(ticker)
    bs = t.balance_sheet      
    fin = t.financials        
    info = t.info

    total_assets = bs.loc['Total Assets'].iloc[0]
    current_assets, ca_label = first_available(
        bs, ['Current Assets', 'Cash Cash Equivalents And Federal Funds Sold', 'Cash And Cash Equivalents'])
    current_liabilities, cl_label = first_available(
        bs, ['Current Liabilities', 'Current Debt And Capital Lease Obligation', 'Current Debt'])
    retained_earnings = bs.loc['Retained Earnings'].iloc[0]
    total_liabilities = bs.loc['Total Liabilities Net Minority Interest'].iloc[0]
    ebit, ebit_label = first_available(fin, ['EBIT', 'Operating Income', 'Pretax Income'])
    sales = fin.loc['Total Revenue'].iloc[0]
    market_cap = info.get('marketCap', np.nan)

    is_proxy = {ca_label, cl_label, ebit_label} - {'Current Assets', 'Current Liabilities', 'EBIT'} != set()

    z = compute_z(total_assets, current_assets, current_liabilities, retained_earnings,
                  total_liabilities, ebit, sales, market_cap)

    return {'ticker': ticker, **z, 'is_proxy': is_proxy}

peer_group = ['JPM', 'BAC', 'C', 'WFC', 'GS', 'MS']

results = []
for ticker in peer_group:
    try:
        results.append(get_altman_inputs(ticker))
    except Exception as e:
        print(f"Skipped {ticker}: {e}")

if not results:
    raise SystemExit("No tickers produced a Z-score — see 'Skipped' messages above.")

df = pd.DataFrame(results).sort_values('Z_score', ascending=False)
print(df)
df.to_excel('z_score_screen.xlsx', index=False)

def altman_em_score(X1, X2, X3, X4):
    Z = 3.25 + 6.56*X1 + 3.26*X2 + 6.72*X3 + 1.05*X4
    zone = 'Safe' if Z > 2.6 else ('Grey' if Z >= 1.1 else 'Distress')
    return Z, zone

def historical_market_cap(t, date, shares_outstanding):
    if pd.isna(shares_outstanding):
        return np.nan
    window = t.history(start=date - pd.Timedelta(days=7), end=date + pd.Timedelta(days=1))
    if window.empty:
        return np.nan
    return window['Close'].iloc[-1] * shares_outstanding

def z_score_trend(ticker, quarters=8):
    t = yf.Ticker(ticker)
    bs_q = t.quarterly_balance_sheet
    fin_q = t.quarterly_financials
    dates = bs_q.columns[:quarters]
    records = []
    for date in dates:
        if date not in fin_q.columns:
            continue
        try:
            bs_col = bs_q[[date]]
            fin_col = fin_q[[date]]
            total_assets = bs_col.loc['Total Assets'].iloc[0]
            current_assets, _ = first_available(
                bs_col, ['Current Assets', 'Cash Cash Equivalents And Federal Funds Sold', 'Cash And Cash Equivalents'])
            current_liabilities, _ = first_available(
                bs_col, ['Current Liabilities', 'Current Debt And Capital Lease Obligation', 'Current Debt'])
            retained_earnings = bs_col.loc['Retained Earnings'].iloc[0]
            total_liabilities = bs_col.loc['Total Liabilities Net Minority Interest'].iloc[0]
            ebit, _ = first_available(fin_col, ['EBIT', 'Operating Income', 'Pretax Income'])
            sales = fin_col.loc['Total Revenue'].iloc[0]
            shares_outstanding, _ = first_available(bs_col, ['Ordinary Shares Number', 'Share Issued'])
            market_cap = historical_market_cap(t, date, shares_outstanding)

            z = compute_z(total_assets, current_assets, current_liabilities, retained_earnings,
                          total_liabilities, ebit, sales, market_cap)
            records.append({'date': date, **z})
        except KeyError as e:
            print(f"Skipped {ticker} {date.date()}: {e}")
    return pd.DataFrame(records).sort_values('date')

import matplotlib.pyplot as plt
for ticker in peer_group:
    trend = z_score_trend(ticker)
    if trend.empty:
        continue
    plt.plot(trend['date'], trend['Z_score'], marker='o', label=ticker)
plt.axhline(1.81, color='red', linestyle='--', label='Distress threshold')
plt.title('Z-Score Trend Over Time')
plt.legend()
plt.show()

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, classification_report

# Taiwan Economic Journal bankruptcy dataset (1999-2009): 6819 firm-years, 220 bankrupt (Flag=1).
# Chinese-only column names below have no English equivalent in this file.
bankruptcy_df = pd.read_csv('TEJ - Normalized_2013_0430_Taiwan_data.csv', encoding='big5')

altman_cols = {
    'X1': 'working capital to total assets',
    'X2': 'Retained Earnings/Total assets',
    'X3': 'ROA(A)稅後息前%',
    'X4': 'equity to liability',
    'X5': '總資產週轉次數',
}

y = bankruptcy_df['Flag']
X_full = bankruptcy_df.drop(columns=['Flag'])

X_train_full, X_test_full, y_train, y_test = train_test_split(
    X_full, y, test_size=0.2, stratify=y, random_state=42)
X_train_altman = X_train_full[altman_cols.values()]
X_test_altman = X_test_full[altman_cols.values()]

logit = LogisticRegression(max_iter=1000, class_weight='balanced').fit(X_train_altman, y_train)
rf = RandomForestClassifier(n_estimators=300, class_weight='balanced', random_state=42).fit(X_train_full, y_train)

print("Logistic (Altman-style, 5 ratios):", roc_auc_score(y_test, logit.predict_proba(X_test_altman)[:, 1]))
print("Random Forest (modern, full 95-feature set):", roc_auc_score(y_test, rf.predict_proba(X_test_full)[:, 1]))
print(classification_report(y_test, rf.predict(X_test_full)))