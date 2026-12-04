# CREDITLENS — Corporate Credit Intelligence & Repayment Capacity

CREDITLENS is a ticker-driven corporate credit assessment prototype designed primarily for non-financial manufacturing companies. It retrieves **real company data** from Yahoo Finance when a user enters a ticker. It does not preload fictional borrower data or synthetic financial statements.

## What is sourced from Yahoo Finance

Using `yfinance`, the app attempts to retrieve the company profile, sector, industry, exchange, currency, annual income statement, balance sheet, cash-flow statement, five-year adjusted daily share-price history and market context. Selected monetary fields are normalised into INR crore for INR tickers and currency millions for other currencies.

Coverage varies by ticker. Missing fields remain missing; the app does not create substitute financial facts.

## What the credit analyst must supply or confirm

Yahoo Finance does not provide all information required for loan underwriting. The analyst must enter or upload a CSV/XLSX assumptions file for applicable items, including:

- Existing annual principal repayments and average debt interest rate (a prefilled rate, when available, is only an estimate from reported interest expense / average debt).
- Proposed facility amount, interest rate, tenor and repayment method.
- Maintenance-only capex. Yahoo's reported total capex is shown as a reference but is not automatically treated as maintenance capex.
- Operating net working capital balance and annual change in operating net working capital if not calculable from statement rows.
- Other mandatory cash outflows, tax assumptions and revenue growth assumptions.

Required inputs remain blank until provided where no usable Yahoo value exists. A DSCR conclusion is not produced if required values are missing.

## CFADS / DSCR methodology

The model uses an analyst-adjustable annual projection:

`CFADS = EBITDA - cash taxes - maintenance capex - change in operating NWC - other mandatory cash outflows`

Positive change in NWC is treated as cash absorbed; a negative change is treated as cash released. For forecast years after Year 1, the model estimates the NWC change using the entered / Yahoo-derived operating NWC-to-revenue ratio and the change in projected revenue; a negative NWC ratio is retained rather than forced to zero.

`DSCR = CFADS / (existing principal + existing interest + proposed principal + proposed interest)`

The debt schedule supports equal-principal, equal annual instalment (annuity), and bullet principal repayment for the proposed facility. Existing principal repayment is held at the analyst-entered annual amount (capped at outstanding debt); existing debt interest is based on an analyst-entered average rate. The proposed loan is treated as incremental. For a refinancing, the analyst must enter the existing debt and repayment schedule net of the debt to be refinanced to avoid double-counting. The projection is a simplified annual model and should be checked against detailed loan amortisation schedules.

Cash taxes are modelled from EBIT less interest at the entered effective tax rate unless the analyst explicitly chooses a reported cash-tax figure and verifies the source. An effective tax rate derived from the income statement is not identical to cash tax paid.

## Facility scope in this release

The proposed-facility engine currently models an amortising / annuity / bullet **term loan**. Working-capital indicators (DSO, DIO, DPO, cash conversion cycle and liquidity ratios) are included in the credit review, but a revolving cash-credit / overdraft drawing and renewal model is not implemented in this first version. Existing principal repayments are held at the analyst-entered annual amount in each forecast year (capped at the remaining balance); upload or confirm a detailed schedule before using it for a real credit review. Interest-rate stress is applied to the modelled average rate on all existing and proposed debt, so the scenario is not a fixed-rate / floating-rate exposure split.

## Dashboard modules

1. Credit overview and company profile
2. Repayment capacity / DSCR projections
3. Financial statement analysis
4. Stress testing and DSCR sensitivity
5. CRRI and preliminary risk flags
6. Optional Gemini AI credit memo
7. Data sources and methodology

## Original CRRI metric

CRRI (Credit Repayment Resilience Index) is an academic, preliminary screening construct. It combines DSCR (40%), net leverage (20%), liquidity (15%), interest coverage (15%) and stress DSCR (10%) where available. The thresholds are configurable design assumptions, not regulatory rules or a rating-agency methodology. The stress component uses a disclosed illustrative scenario of revenue -10%, margin -2 percentage points, interest rates +2 percentage points and DSO +15 days. The displayed coverage percentage shows how much of the weighted framework had usable inputs. Incomplete scores should not be compared with fully populated scores.

## Forensic / distress screening

The app shows the classic Altman Z formula only after the analyst confirms that the selected borrower is a manufacturing / industrial operating company and the required public-company inputs are available. Yahoo industry labels alone are not treated as definitive classification. This is a screening indicator, not a probability of default. It is not suitable for every industry. Other ratios / red flags are prompts for investigation; the app does not make fraud findings.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Enter a Yahoo Finance ticker in the sidebar. Indian examples need `.NS` or `.BO` suffixes. The app retrieves available public data. Enter facility assumptions before calculating DSCR.

## Google Colab development

The repository contains `notebooks/CREDITLENS_Colab_Development.ipynb` for dependency installation, syntax checks, credit-engine unit tests and a live Yahoo Finance smoke test using a real ticker. The app accepts CSV/XLSX assumptions in `field,value` format; it does not parse annual-report PDFs in this version. The Streamlit app deploys independently from GitHub; Colab does not need to remain running.

## Deploy to Streamlit Community Cloud

- Push the contents of this directory to a GitHub repository, keeping `app.py` and `requirements.txt` at the repository root.
- In Streamlit Community Cloud, create an app from that repository, branch `main`, main file `app.py`.
- Add `GEMINI_API_KEY`, `GEMINI_MODEL` and `GEMINI_FALLBACK_MODEL` in the Cloud app Secrets if AI memos are required.
- Never commit a real API key, `.env` file or `.streamlit/secrets.toml`.

## Important limitations and safe use

- This version retrieves public annual statements and five-year daily market history. It does not parse annual-report PDFs, audited statements uploaded as PDFs, bank statements or borrower data-room documents. Analyst-specific assumptions can be typed into the interface or uploaded through the blank `field,value` CSV / XLSX template.

- Yahoo Finance is a public-market data source accessed through `yfinance`. It is not a lender data room or guaranteed real-time feed. Field coverage and freshness vary.
- Public annual statements do not contain a borrower's detailed debt maturity schedule, covenants, sanctioned terms, actual maintenance capex split, cash tax paid, or forecast assumptions in a consistently usable way.
- The app leaves missing credit inputs for analyst entry and labels user-entered assumptions. It must not infer missing debt principal or facility terms. The synthetic figures in unit tests are test fixtures only; they are never loaded or displayed as borrower data in the application.
- The credit assessment is preliminary decision support. It does not sanction or decline loans, replace audited financial statements, bank statements, legal checks, security valuation, management assessment, or a bank's approved credit policy.
- Do not upload real confidential borrower documents to a public demonstration app. The current prototype has no enterprise authentication, tenant isolation, encrypted document store, audit trail or retention policy. Use public or anonymised data for academic demonstration.
