import sys
import types
import importlib

import numpy as np
import pandas as pd


class FakeTicker:
    def __init__(self, symbol):
        self.symbol = symbol
        dates = [pd.Timestamp("2024-03-31"), pd.Timestamp("2025-03-31")]
        self.income_stmt = pd.DataFrame(
            [
                [800_000_000, 1_000_000_000],
                [100_000_000, 150_000_000],
                [70_000_000, 110_000_000],
                [90_000_000, 130_000_000],
                [20_000_000, 25_000_000],
                [60_000_000, 90_000_000],
                [6_000_000, 10_000_000],
            ],
            index=["Total Revenue", "EBITDA", "EBIT", "Pretax Income", "Tax Provision", "Net Income", "Interest Expense"],
            columns=dates,
        )
        self.balance_sheet = pd.DataFrame(
            [
                [1_500_000_000, 1_700_000_000],
                [500_000_000, 600_000_000],
                [100_000_000, 120_000_000],
                [150_000_000, 180_000_000],
                [200_000_000, 220_000_000],
                [100_000_000, 115_000_000],
                [300_000_000, 350_000_000],
                [1_000_000_000, 1_100_000_000],
                [600_000_000, 650_000_000],
                [250_000_000, 300_000_000],
                [50_000_000, 60_000_000],
                [150_000_000, 180_000_000],
            ],
            index=["Total Assets", "Current Assets", "Cash And Cash Equivalents", "Accounts Receivable", "Inventory", "Accounts Payable", "Current Liabilities", "Total Liabilities Net Minority Interest", "Stockholders Equity", "Retained Earnings", "Current Debt", "Long Term Debt"],
            columns=dates,
        )
        self.cash_flow = pd.DataFrame(
            [
                [90_000_000, 120_000_000],
                [-30_000_000, -40_000_000],
                [20_000_000, 25_000_000],
                [-5_000_000, -6_000_000],
            ],
            index=["Operating Cash Flow", "Capital Expenditure", "Depreciation And Amortization", "Income Tax Paid Supplemental Data"],
            columns=dates,
        )

    def get_info(self):
        return {
            "financialCurrency": "INR", "currency": "INR", "currentPrice": 125.0,
            "marketCap": 5_000_000_000, "enterpriseValue": 5_500_000_000,
            "longName": "Test Components Limited", "exchange": "NSI",
            "sector": "Industrials", "industry": "Auto Parts", "country": "India",
        }

    def history(self, **kwargs):
        return pd.DataFrame({"Close": [110.0, 125.0], "Volume": [1000, 1200]}, index=pd.to_datetime(["2025-01-01", "2025-01-02"]))


# Supply a small test double for the optional yfinance package import.
sys.modules.setdefault("yfinance", types.SimpleNamespace(Ticker=FakeTicker))
yahoo_data = importlib.import_module("src.yahoo_data")


def test_yahoo_statement_fields_are_scaled_to_inr_crore():
    data = yahoo_data.fetch_company("TEST.NS")
    latest = yahoo_data.latest_period(data)
    assert data["ticker"] == "TEST.NS"
    assert data["market"]["display_unit"] == "INR crore"
    assert round(latest["revenue"], 2) == 100.0
    assert round(latest["ebitda"], 2) == 15.0
    assert round(latest["total_debt"], 2) == 24.0
    assert round(latest["net_debt"], 2) == 12.0
    assert latest["change_in_nwc_yoy"] is not None


def test_yahoo_mapper_keeps_unavailable_values_missing():
    data = yahoo_data.fetch_company("TEST.NS")
    latest = yahoo_data.latest_period(data)
    assert "maintenance_capex" not in latest
    assert np.isnan(data["financials"].iloc[-1]["short_term_investments"])


def test_cash_tax_and_capex_are_normalised_as_positive_outflows():
    data = yahoo_data.fetch_company("TEST.NS")
    latest = yahoo_data.latest_period(data)
    assert round(latest["capital_expenditure"], 2) == 4.0
    assert round(latest["cash_taxes_paid"], 2) == 0.6
