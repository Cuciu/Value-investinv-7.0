# 📈 Investing Fundamentals Analyzer

A Flask web application that fetches financial data from Yahoo Finance (via `yfinance`), computes key fundamental metrics for up to **6 stocks** at once, and displays them in a **color-coded heatmap table** (green = good, yellow = neutral, red = poor) with a built-in valuation ("Overpriced %") model.

---

## 🎯 Thesis & Scope

**This is a *relative* capital-efficiency screen — not an absolute valuation or DCF model.**

The tool uses **Return on Retained Earnings (RORE)** and a **retained-earnings compounding model** to indicatively rank which stocks are *more or less overpriced than one another*, based on **how effectively a company reinvests its earnings**. It is designed to surface **capital-efficient compounders** before the broader market fully prices in their multi-year reinvestment payoff.

### What it IS
- A **relative ranking / screening tool** — the *ordering* of stocks is the signal, not the absolute "Overpriced %" number.
- Focused on **profitable companies that reinvest earnings efficiently** (high, durable RORE).
- A **disciplined, repeatable filter** applied consistently across a basket.

### What it is NOT
- ❌ **Not an absolute fair-value or DCF/Free-Cash-Flow model.** Systematic biases (e.g., the 3-year window) affect all stocks similarly, so the **relative comparison remains valid** even where the absolute figure should not be read literally.
- ❌ **Not built for pure-growth / pre-profit companies.** Businesses with negative or minimal earnings fall outside this model's thesis by design — they carry a different risk profile that a retained-earnings model intentionally does not capture.
- ❌ **Not financial advice** (see Disclaimer).

### A note on the 3-year window
The model was originally validated on a **5-year horizon**. The current **3-year window is a data constraint** (Yahoo Finance's free tier truncates annual statements to ~4–5 fiscal years = 3 full year-over-year intervals), **not a change in strategy**. Compounding is exponential, so a 3-year window structurally **compresses estimated value and pushes "Overpriced %" higher** across the board — treat the current output as an **early-stage momentum filter** of the same thesis. Colour thresholds in `COLOR_RULES` can be recalibrated to account for this compression.

---

## ✨ Features

- **Multi-stock comparison** — analyze up to 6 tickers side by side.
- **Core fundamentals** — P/E, RORE, CAGR, Net Income growth, EPS growth, liquidity & leverage ratios, dividends.
- **Intrinsic valuation model** — estimates fair value from retained earnings and flags **Overpriced %** vs. current price.
- **Conditional formatting** — per-column green→yellow→red heatmap, each column scored by its own "good/bad" direction.
- **Resilient data fetching** — safe fallbacks and an EPS computation fallback when Yahoo omits the `Diluted EPS` row.
- **Mobile-responsive** results table.
- *(Optional)* Google Charts dividend trendline (currently commented out).

---

## 🗂️ Project Structure

    Investing8.0-master/
    ├── App-v1.7.3.py          # Main Flask application (routes + financial logic)
    ├── templates/
    │   ├── index.html         # Input form (tickers + discount/inflation params)
    │   └── result2.html       # Color-coded results table
    ├── old/                   # Previous versions / archived files
    ├── LICENSE
    └── README.md

---

## 🔧 Requirements

- **Python 3.9+** (tested on 3.13)
- Packages: `flask`, `yfinance`, `numpy-financial`, `pandas`

Install:

    pip install flask yfinance numpy-financial pandas

---

## 🚀 Running the App

    python App-v1.7.3.py

Then open **http://127.0.0.1:5000/** in your browser.

> Runs in Flask debug mode (`app.run(debug=True)`) — for local use only, **not production**.

---

## 🖥️ Usage

1. On the home page (`/`), enter:
   - **Number of Shares** — used in the valuation model.
   - **Real Discount Rate** — see ⚠️ units note below.
   - **Average Inflation** — see ⚠️ units note below.
   - **Up to 6 stock symbols** (e.g., `AAPL`, `MSFT`, `NVDA`).
2. Submit the form → the `/result` route fetches data, computes metrics, and renders the color-coded table.

### ⚠️ Discount Rate & Inflation — Units Matter

The valuation model passes these rates directly into `numpy_financial` (`npf.npv`, `npf.fv`), which expect **decimals**, not whole-number percents:

| Intended value | Enter as |
|----------------|----------|
| 8%             | `0.08`   |
| 3%             | `0.03`   |

**If you enter `8` and `3` instead of `0.08` and `0.03`**, the effective discount rate becomes ~1100%, which crushes the estimated price and makes **every stock appear massively overpriced**. If all stocks show large positive "Overpriced %", check these inputs first.

---

## 📊 Metrics Explained

| Column | Meaning | "Good" direction |
|---|---|---|
| **Current price** | Latest close | — |
| **Last year Price** | Dec close of previous year | — |
| **Last year P/E** | Price ÷ EPS (prior year) | Lower |
| **RORE 3y** | Return on Retained Earnings over 3 years | Higher |
| **CAGR 3y** | Net income compound annual growth (3y) | Higher |
| **NetIncome Growth 3y** | Net income change over 3 years | Higher |
| **NetIncome Avg** | Avg year-over-year net income growth | Higher |
| **EPS Growth 3y** | EPS change over 3 years | Higher |
| **EPS Growth Average** | Avg year-over-year EPS growth | Higher |
| **Curr Liab/Cash %** | Current liabilities ÷ cash | Lower (more liquid) |
| **Tot Liab/Assets %** | Total liabilities ÷ total assets (leverage) | Lower |
| **Div 3y** | Dividends paid over 3 years | Higher |
| **Overpriced %** | Current price vs. model's estimated fair value | Lower |

---

## 🧮 Valuation Model ("Overpriced %")

The intrinsic value estimate is retained-earnings based:

1. **Retained earnings** per year = `shares × (EPS − dividends)`.
2. **NPV** of retained earnings discounted at `NominalDiscountRate = RealDiscountRate + AverageInflation`.
3. **Future value** of NPV and of the original investment, grown over 3 years.
4. **Estimated price** = total value ÷ shares.
5. **Overpriced %** = `100 × (current_price / estimated_price − 1)` (clamped to `0` if below −100%).

> **Limitation:** Companies with **negative or declining earnings** break the retained-earnings logic — the estimate becomes artificially low, inflating "Overpriced %". Treat such rows as **N/A / unreliable** rather than literal valuations. See **🎯 Thesis & Scope**.

---

## 🎨 Conditional Formatting

Colors are computed **server-side** in `App-v1.7.3.py`:

- Each column has a rule in `COLOR_RULES`: a **direction** (`higher`/`lower` is better) and **good/bad thresholds**.
- Values are mapped to a `[0,1]` score, then interpolated across **red (0) → yellow (0.5) → green (1)**.
- Columns not in `COLOR_RULES` (`Stock`, `Current price`, `Last year Price`) are **not colored**.

To adjust sensitivity, edit the thresholds in the `COLOR_RULES` dictionary. The template (`result2.html`) renders each cell as `cell.value` with `background-color: cell.color`.

---

## ⚠️ Known Data-Quality Caveats

Yahoo Finance data is **inconsistent across tickers and over time**. Known issues:

1. **`Diluted EPS` row missing** — Yahoo periodically drops this row. The app **falls back to computing EPS = Net Income ÷ Shares**. For higher accuracy, prefer `Diluted Average Shares` where available.
2. **Missing liabilities show as `0.00%`** — if `Total Liabilities Net Minority Interest` isn't returned for a ticker, `Tot Liab/Assets` shows `0.00%` and colors **green** (false positive). This is **missing data, not zero leverage** (e.g., NVDA/GOOGL may show this).
3. **Fiscal-year misalignment** — companies with non-December fiscal year-ends (e.g., Jan 31) can shift which year a statement maps to.
4. **`0.00` padding** — missing Net Income years are padded with `0.00`, which can zero out CAGR/growth if a padded year lands inside the 3-year window.

> See **🎯 Thesis & Scope** for how these data limits relate to the model's intended (relative, 3-year early-stage) use. Validate any individual figure against a primary source before making decisions.

---

## 🧩 Key Functions (in `App-v1.7.3.py`)

| Function | Purpose |
|---|---|
| `get_eps_history` | EPS per year (with Net Income ÷ Shares fallback) |
| `get_dividend_history` | Dividends per year (last 10 years) |
| `get_net_income_history` | Net income per year |
| `get_current_liabilities_history` | Current liabilities per year |
| `get_cash_and_cash_equivalents_history` | Cash & equivalents per year |
| `get_total_liabilities_history` | Total liabilities per year |
| `get_total_assets_history` | Total assets per year |
| `get_price_history` | Year-end close prices |
| `fundamentals` | Orchestrates all fetches + computes metrics (returns a 13-tuple) |
| `cell_color` / `score_to_color` / `normalize` | Conditional formatting engine |
| `result()` (route) | Handles form POST, builds the colored table |

---

## 🛠️ Possible Improvements / Roadmap

- [ ] Fix `get_total_liabilities_history` so NVDA/GOOGL don't show false-green `0.00%`.
- [ ] Color genuinely-missing cells **grey** instead of green.
- [ ] Recalibrate `COLOR_RULES` thresholds for the 3-year compression (e.g., Overpriced %: green `< 40%`).
- [ ] Remove `0.00` padding in Net Income; align windows to actual statement dates.
- [ ] Use `Diluted Average Shares` for EPS precision.
- [ ] Restore the validated **5-year horizon** via a free 5+ year source (e.g., **SEC EDGAR** / `edgartools` for US stocks), keeping `yfinance` for prices.
- [ ] Re-enable the Google Charts dividend trendline.
- [ ] Add caching to reduce repeated `yfinance` calls.

---

## ⚖️ Disclaimer

This tool is for **educational and informational purposes only**. It is **not financial advice**. Data is sourced from Yahoo Finance via `yfinance` and may be delayed, incomplete, or inaccurate. The "Overpriced %" is a simplified **relative** model with known limitations (see **🎯 Thesis & Scope**). Always do your own research and consult a qualified financial professional before making investment decisions.

---

## 📄 License

This project is licensed under the **GNU General Public License v3.0**.
See the [LICENSE](LICENSE) file for the full text.

Copyright (C) 2026  Alex Cuciurean
