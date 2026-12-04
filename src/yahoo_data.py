"""Yahoo Finance retrieval and statement-field normalisation for CREDITLENS.

All monetary values are converted to a display unit: INR crore for INR tickers,
otherwise currency millions. Raw Yahoo Finance DataFrames are retained for download.
"""
from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf


def _norm(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def _safe_float(value: Any) -> float | None:
    try:
        result = float(value)
        if np.isfinite(result):
            return result
    except (TypeError, ValueError):
        pass
    return None


def _get_stmt(ticker: yf.Ticker, attr: str) -> pd.DataFrame:
    try:
        value = getattr(ticker, attr)
        return value.copy() if isinstance(value, pd.DataFrame) else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


def _find_row(frame: pd.DataFrame, aliases: list[str]) -> Any | None:
    if frame is None or frame.empty:
        return None
    normalized = {_norm(row): row for row in frame.index}
    for alias in aliases:
        key = _norm(alias)
        if key in normalized:
            return normalized[key]
    for alias in aliases:
        key = _norm(alias)
        matches = [row for norm, row in normalized.items() if key and (key in norm or norm in key)]
        if matches:
            # Prefer the closest-length match to avoid overly broad aliases.
            return sorted(matches, key=lambda row: abs(len(_norm(row)) - len(key)))[0]
    return None


def _value(frame: pd.DataFrame, aliases: list[str], period: Any | None = None) -> float | None:
    row = _find_row(frame, aliases)
    if row is None:
        return None
    series = frame.loc[row]
    if period is not None:
        if period in series.index:
            return _safe_float(series.loc[period])
        return None
    for item in series.tolist():
        val = _safe_float(item)
        if val is not None:
            return val
    return None


# Aliases are deliberately explicit; coverage differs by reporting entity and Yahoo mapping.
ALIASES: dict[str, tuple[str, list[str]]] = {
    "revenue": ("income_stmt", ["Total Revenue", "Operating Revenue", "Revenue"]),
    "cost_of_revenue": ("income_stmt", ["Cost Of Revenue", "Cost of Revenue"]),
    "gross_profit": ("income_stmt", ["Gross Profit"]),
    "ebitda": ("income_stmt", ["EBITDA", "Normalized EBITDA"]),
    "ebit": ("income_stmt", ["EBIT", "Operating Income"]),
    "depreciation_amortization": ("cash_flow", ["Depreciation And Amortization", "Depreciation Amortization Depletion", "Depreciation"]),
    "pretax_income": ("income_stmt", ["Pretax Income", "Income Before Tax"]),
    "tax_provision": ("income_stmt", ["Tax Provision", "Income Tax Expense"]),
    "net_income": ("income_stmt", ["Net Income", "Net Income Common Stockholders", "Net Income Continuous Operations"]),
    "interest_expense": ("income_stmt", ["Interest Expense Non Operating", "Interest Expense", "Interest And Debt Expense"]),
    "total_assets": ("balance_sheet", ["Total Assets"]),
    "total_debt": ("balance_sheet", ["Total Debt"]),
    "current_assets": ("balance_sheet", ["Current Assets", "Total Current Assets"]),
    "cash": ("balance_sheet", ["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents", "Cash Financial"]),
    "short_term_investments": ("balance_sheet", ["Other Short Term Investments", "Short Term Investments"]),
    "receivables": ("balance_sheet", ["Accounts Receivable", "Receivables"]),
    "inventory": ("balance_sheet", ["Inventory"]),
    "payables": ("balance_sheet", ["Accounts Payable", "Payables And Accrued Expenses", "Accounts Payable And Other Current Liabilities"]),
    "other_current_assets": ("balance_sheet", ["Other Current Assets"]),
    "current_liabilities": ("balance_sheet", ["Current Liabilities", "Total Current Liabilities"]),
    "other_current_liabilities": ("balance_sheet", ["Other Current Liabilities"]),
    "total_liabilities": ("balance_sheet", ["Total Liabilities Net Minority Interest", "Total Liabilities"]),
    "total_equity": ("balance_sheet", ["Stockholders Equity", "Total Equity Gross Minority Interest", "Common Stock Equity"]),
    "retained_earnings": ("balance_sheet", ["Retained Earnings"]),
    "current_debt": ("balance_sheet", ["Current Debt And Capital Lease Obligation", "Current Debt", "Short Term Debt"]),
    "long_term_debt": ("balance_sheet", ["Long Term Debt And Capital Lease Obligation", "Long Term Debt"]),
    "operating_cash_flow": ("cash_flow", ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities", "Total Cash From Operating Activities"]),
    "capital_expenditure": ("cash_flow", ["Capital Expenditure", "Capital Expenditures", "Purchase Of PPE"]),
    "cash_taxes_paid": ("cash_flow", ["Income Tax Paid Supplemental Data", "Taxes Refund Paid", "Cash Taxes Paid"]),
}


def _scale_for_currency(currency: str) -> tuple[float, str]:
    if (currency or "").upper() == "INR":
        return 10_000_000.0, "INR crore"
    return 1_000_000.0, f"{currency or 'Reporting currency'} millions"


def fetch_company(ticker_symbol: str) -> dict[str, Any]:
    """Fetch a real Yahoo Finance ticker, statements, historical prices and metadata."""
    symbol = (ticker_symbol or "").strip().upper()
    if not symbol:
        raise ValueError("Enter a Yahoo Finance ticker, e.g. RELIANCE.NS or AAPL.")
    ticker = yf.Ticker(symbol)
    try:
        info = ticker.get_info()
    except Exception:
        info = {}
    info = info if isinstance(info, dict) else {}
    currency = str(info.get("financialCurrency") or info.get("currency") or "").upper()
    scale, display_unit = _scale_for_currency(currency)

    statements = {
        "income_stmt": _get_stmt(ticker, "income_stmt"),
        "balance_sheet": _get_stmt(ticker, "balance_sheet"),
        "cash_flow": _get_stmt(ticker, "cash_flow"),
    }
    # Align periods primarily to reported income statement columns; include all statement dates.
    all_periods = set()
    for frame in statements.values():
        if not frame.empty:
            all_periods.update(list(frame.columns))
    periods = sorted(all_periods, key=lambda p: pd.Timestamp(p)) if all_periods else []
    records: list[dict[str, Any]] = []
    for period in periods:
        row: dict[str, Any] = {"Period": pd.Timestamp(period).strftime("%Y-%m-%d")}
        for field, (stmt_name, aliases) in ALIASES.items():
            raw = _value(statements[stmt_name], aliases, period)
            if raw is not None:
                # Statement amount fields are scaled to consistent readable units.
                # Outflow / expense fields are normalised to positive magnitudes;
                # operating cash flow and balance-sheet fields retain their signs.
                amount = raw / scale
                if field in {"depreciation_amortization", "interest_expense", "capital_expenditure", "cash_taxes_paid", "cost_of_revenue"}:
                    amount = abs(amount)
                row[field] = amount
            else:
                row[field] = np.nan
        # Derived statement fields where source fields allow it.
        if pd.isna(row.get("ebitda", np.nan)) and not pd.isna(row.get("ebit", np.nan)) and not pd.isna(row.get("depreciation_amortization", np.nan)):
            row["ebitda"] = row["ebit"] + row["depreciation_amortization"]
        if pd.isna(row.get("gross_profit", np.nan)) and not pd.isna(row.get("revenue", np.nan)) and not pd.isna(row.get("cost_of_revenue", np.nan)):
            row["gross_profit"] = row["revenue"] - row["cost_of_revenue"]
        if pd.isna(row.get("total_debt", np.nan)):
            parts = [row.get("current_debt"), row.get("long_term_debt")]
            parts = [float(x) for x in parts if x is not None and pd.notna(x)]
            if parts:
                row["total_debt"] = sum(parts)
        if pd.isna(row.get("net_debt", np.nan)) and pd.notna(row.get("total_debt", np.nan)) and pd.notna(row.get("cash", np.nan)):
            row["net_debt"] = row["total_debt"] - row["cash"]
        if pd.isna(row.get("operating_working_capital", np.nan)):
            required = [row.get("receivables"), row.get("inventory"), row.get("payables")]
            if all(x is not None and pd.notna(x) for x in required):
                other_assets = row.get("other_current_assets", 0.0)
                other_liabilities = row.get("other_current_liabilities", 0.0)
                other_assets = 0.0 if other_assets is None or pd.isna(other_assets) else other_assets
                other_liabilities = 0.0 if other_liabilities is None or pd.isna(other_liabilities) else other_liabilities
                row["operating_working_capital"] = required[0] + required[1] + other_assets - required[2] - other_liabilities
        records.append(row)
    financials = pd.DataFrame(records).sort_values("Period") if records else pd.DataFrame()
    if not financials.empty:
        financials = financials.drop_duplicates("Period", keep="last").reset_index(drop=True)
        for field in financials.columns:
            if field != "Period":
                financials[field] = pd.to_numeric(financials[field], errors="coerce")

    try:
        history = ticker.history(period="5y", interval="1d", auto_adjust=True, actions=False)
    except Exception:
        history = pd.DataFrame()
    if not currency:
        try:
            history_meta = ticker.get_history_metadata() or {}
            currency = str(history_meta.get("currency") or "").upper()
            scale, display_unit = _scale_for_currency(currency)
            # If the statement amount scaling changed after retrieval, rescale the normalised values.
            if not financials.empty and scale != 1.0:
                old_scale = _scale_for_currency(str(info.get("financialCurrency") or info.get("currency") or "").upper())[0]
                financials = financials.copy()
                amount_cols = [c for c in financials.columns if c != "Period"]
                if old_scale != scale:
                    financials[amount_cols] = financials[amount_cols] * old_scale / scale
        except Exception:
            pass
    if isinstance(history, pd.DataFrame) and not history.empty:
        history = history.copy()
        history.index = pd.to_datetime(history.index)
        try:
            if history.index.tz is not None:
                history.index = history.index.tz_localize(None)
        except Exception:
            pass

    last_close = None
    if isinstance(history, pd.DataFrame) and not history.empty and "Close" in history.columns:
        close_values = pd.to_numeric(history["Close"], errors="coerce").dropna()
        if not close_values.empty:
            last_close = _safe_float(close_values.iloc[-1])
    current_price = _safe_float(info.get("currentPrice")) or _safe_float(info.get("regularMarketPrice")) or last_close
    market = {
        "currency": currency or "N/A",
        "display_unit": display_unit,
        "scale_factor": scale,
        "current_price": current_price,
        "market_cap": (_safe_float(info.get("marketCap")) / scale) if _safe_float(info.get("marketCap")) is not None else None,
        "enterprise_value": (_safe_float(info.get("enterpriseValue")) / scale) if _safe_float(info.get("enterpriseValue")) is not None else None,
        "exchange": info.get("exchange") or info.get("fullExchangeName") or "N/A",
        "sector": info.get("sector") or "N/A",
        "industry": info.get("industry") or "N/A",
        "long_name": info.get("longName") or info.get("shortName") or symbol,
        "website": info.get("website") or "",
        "country": info.get("country") or "N/A",
        "employees": info.get("fullTimeEmployees"),
        "beta": _safe_float(info.get("beta")),
        "trailing_pe": _safe_float(info.get("trailingPE")),
    }
    if financials.empty and not market.get("current_price"):
        raise ValueError(f"Yahoo Finance returned no financial statements or price data for {symbol}. Check the ticker and try again.")
    source_status = {
        name: ("Available" if not frame.empty else "Unavailable")
        for name, frame in statements.items()
    }
    source_status["price_history"] = "Available" if isinstance(history, pd.DataFrame) and not history.empty else "Unavailable"
    return {
        "ticker": symbol,
        "market": market,
        "financials": financials,
        "statements_raw": statements,
        "price_history": history if isinstance(history, pd.DataFrame) else pd.DataFrame(),
        "source_status": source_status,
        "retrieved_at": pd.Timestamp.now(tz="Asia/Kolkata").strftime("%Y-%m-%d %H:%M:%S %Z"),
    }


def latest_period(data: dict[str, Any]) -> dict[str, Any]:
    frame = data.get("financials", pd.DataFrame())
    if frame is None or frame.empty:
        return {}
    row = frame.iloc[-1].to_dict()
    row["period"] = row.get("Period")
    if len(frame) > 1:
        prev = frame.iloc[-2]
        row["previous_period"] = prev.get("Period")
        for field in ["revenue", "ebitda", "net_income", "operating_cash_flow", "receivables", "inventory", "total_debt", "total_assets"]:
            current = _safe_float(row.get(field))
            previous = _safe_float(prev.get(field))
            row[f"{field}_growth_pct"] = ((current / previous) - 1) * 100 if current is not None and previous not in (None, 0) else None
            row[f"previous_{field}"] = previous
        prev_nwc = _safe_float(prev.get("operating_working_capital"))
        cur_nwc = _safe_float(row.get("operating_working_capital"))
        row["change_in_nwc_yoy"] = cur_nwc - prev_nwc if cur_nwc is not None and prev_nwc is not None else None
        prev_assets = _safe_float(prev.get("total_assets"))
        cur_assets = _safe_float(row.get("total_assets"))
        avg_assets = (prev_assets + cur_assets) / 2 if prev_assets is not None and cur_assets is not None else None
        ni = _safe_float(row.get("net_income"))
        ocf = _safe_float(row.get("operating_cash_flow"))
        row["average_total_assets"] = avg_assets
        row["accruals_to_average_assets"] = ((ni - ocf) / avg_assets) if ni is not None and ocf is not None and avg_assets not in (None, 0) else None
        row["ocf_to_net_income"] = (ocf / ni) if ocf is not None and ni is not None and ni > 0 else None
    else:
        row["previous_period"] = None
    return row
