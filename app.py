from __future__ import annotations

import yfinance as yf
import hashlib
import io
import os
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.credit_engine import (
    altman_z_public_manufacturing,
    calculate_credit_metrics,
    calculate_crri,
    preliminary_flags,
    project_cfads,
)
from src.yahoo_data import fetch_company, latest_period

st.set_page_config(
    page_title="CREDITLENS | Corporate Credit Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .block-container {padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1500px;}
    .main-title {font-size: 2.15rem; font-weight: 800; letter-spacing: -0.04em; color: #17324D;}
    .sub-title {color: #607286; font-size: .98rem; margin-top: -.45rem;}
    .eyebrow {font-size: .74rem; text-transform: uppercase; letter-spacing: .12em; color: #0F766E; font-weight: 700;}
    div[data-testid="stMetric"] {background: #F5F8FA; border: 1px solid #E3EAF0; padding: 13px 14px; border-radius: 12px;}
    div[data-testid="stTabs"] button {font-weight: 650;}
    div[data-testid="stPlotlyChart"] {border: 1px solid #E7EDF2; border-radius: 12px; padding: 4px;}
    .small-note {color: #637487; font-size: .82rem;}
    .source-pill {display:inline-block; padding: 2px 8px; border-radius: 10px; font-size: .72rem; background:#EAF2F8; color:#244B68;}
</style>
""", unsafe_allow_html=True)


@st.cache_data(ttl=1800, show_spinner=False)
def cached_company(symbol: str) -> dict[str, Any]:
    return fetch_company(symbol)


def _safe_float(v: Any) -> float | None:
    try:
        n = float(v)
        return n if np.isfinite(n) else None
    except (TypeError, ValueError):
        return None


def _get_latest(latest: dict[str, Any], key: str) -> float | None:
    return _safe_float(latest.get(key))


def _currency_prefix(market: dict[str, Any]) -> str:
    c = market.get("currency", "")
    return "₹" if c == "INR" else (f"{c} " if c and c != "N/A" else "")


def _money(value: Any, prefix: str = "", suffix: str = "") -> str:
    n = _safe_float(value)
    return f"{prefix}{n:,.2f}{suffix}" if n is not None else "N/A"


def _multiple(value: Any) -> str:
    n = _safe_float(value)
    return f"{n:.2f}x" if n is not None else "N/A"


def _pct(value: Any) -> str:
    n = _safe_float(value)
    return f"{n:.1f}%" if n is not None else "N/A"


def _period_label(period: Any) -> str:
    try:
        return pd.Timestamp(period).strftime("%Y")
    except Exception:
        return str(period)


def _resolve_market_cap(market: dict[str, Any], latest: dict[str, Any]) -> float | None:
    mcap = _safe_float(market.get("market_cap"))
    if mcap is not None:
        return mcap
    price = _safe_float(market.get("current_price"))
    scale = _safe_float(market.get("scale_factor")) or 1.0
    for share_key in ("shares_outstanding", "implied_shares", "shares"):
        shares = _safe_float(market.get(share_key)) or _safe_float(latest.get(share_key))
        if price is not None and shares is not None and shares > 0:
            raw_val = price * shares
            # If raw_val is already in display units vs raw currency units, normalize cleanly
            if market.get("currency") == "INR" and market.get("display_unit") == "INR crore" and raw_val > 1e8:
                return raw_val / 1e7
            return raw_val / scale if scale > 1 and raw_val > 1e8 else raw_val
    return None


def _effective_tax_rate(latest: dict[str, Any]) -> float | None:
    pretax = _get_latest(latest, "pretax_income")
    tax = _get_latest(latest, "tax_provision")
    if pretax and tax is not None and pretax > 0:
        rate = max(0.0, min(45.0, tax / pretax * 100.0))
        return rate
    return None


def _derive_source_inputs(data: dict[str, Any]) -> dict[str, float | None]:
    latest = latest_period(data)
    market = data.get("market", {})
    revenue = _get_latest(latest, "revenue")
    ebitda = _get_latest(latest, "ebitda")
    ebit = _get_latest(latest, "ebit")
    da = _get_latest(latest, "depreciation_amortization")
    debt = _get_latest(latest, "total_debt")
    cash = _get_latest(latest, "cash")
    margin = (ebitda / revenue * 100.0) if revenue not in (None, 0) and ebitda is not None else None
    if da is None and ebitda is not None and ebit is not None:
        da = ebitda - ebit
    previous_debt = _get_latest(latest, "previous_total_debt")
    interest_expense = _get_latest(latest, "interest_expense")
    avg_debt = (debt + previous_debt) / 2 if debt is not None and previous_debt is not None else debt
    implied_rate = (abs(interest_expense) / avg_debt * 100.0) if interest_expense is not None and avg_debt not in (None, 0) else None
    return {
        "revenue": revenue,
        "ebitda_margin_pct": margin,
        "depreciation": da,
        "tax_rate_pct": _effective_tax_rate(latest),
        "change_in_nwc": _get_latest(latest, "change_in_nwc_yoy"),
        "cash_balance": cash,
        "receivables": _get_latest(latest, "receivables"),
        "inventory": _get_latest(latest, "inventory"),
        "payables": _get_latest(latest, "payables"),
        "current_assets": _get_latest(latest, "current_assets"),
        "current_liabilities": _get_latest(latest, "current_liabilities"),
        "total_assets": _get_latest(latest, "total_assets"),
        "total_liabilities": _get_latest(latest, "total_liabilities"),
        "retained_earnings": _get_latest(latest, "retained_earnings"),
        "net_worth": _get_latest(latest, "total_equity"),
        "existing_debt": debt,
        "existing_interest_rate_pct": implied_rate,
        "reported_ebit": ebit,
        "reported_operating_cash_flow": _get_latest(latest, "operating_cash_flow"),
        "reported_capex": _get_latest(latest, "capital_expenditure"),
        "reported_cash_taxes": _get_latest(latest, "cash_taxes_paid"),
        "market_cap": _resolve_market_cap(market, latest),
        "cogs": _get_latest(latest, "cost_of_revenue"),
        "operating_nwc": _get_latest(latest, "operating_working_capital"),
    }


def _num_input(label: str, key: str, default: float | None, help_text: str = "", min_value: float | None = None, max_value: float | None = None, step: float = 0.1, format_str: str = "%.2f") -> float | None:
    kwargs: dict[str, Any] = {"label": label, "value": default, "step": step, "format": format_str, "key": key, "help": help_text}
    if min_value is not None:
        kwargs["min_value"] = min_value
    if max_value is not None:
        kwargs["max_value"] = max_value
    return st.number_input(**kwargs)


def _get_user_inputs(source: dict[str, Any], market: dict[str, Any]) -> dict[str, Any] | None:
    unit = market.get("display_unit", "currency units")
    source_values = _derive_source_inputs(source)
    uploaded_overrides = st.session_state.get("input_overrides", {})

    def preset(field: str) -> float | None:
        uploaded = _safe_float(uploaded_overrides.get(field))
        return uploaded if uploaded is not None else source_values.get(field)

    reported_capex = source_values.get("reported_capex")
    prefix = _currency_prefix(market)
    st.markdown("### Credit assumptions and facility details")
    st.info(
        "Fields may be prefilled from Yahoo Finance or the optional analyst-input template. Facility terms, annual existing principal, maintenance capex and other borrower-specific assumptions are not reliably available from Yahoo Finance and must be entered or confirmed by the analyst. "
        "Blank required inputs will prevent a DSCR conclusion. All amounts use the same display unit: " + unit + "."
        " The proposed term loan is treated as incremental; for a refinancing, enter existing debt and repayments after removing the debt being refinanced to avoid double-counting."
    )
    if reported_capex is not None:
        st.caption(f"Yahoo Finance reports total capital expenditure of {_money(abs(reported_capex), prefix)} in the latest period. This may include expansion capex; it is not automatically treated as maintenance capex.")
    with st.form(f"credit_form_{source['ticker']}"):
        a, b, c = st.columns(3)
        values: dict[str, Any] = {}
        with a:
            st.markdown("**A. Operating baseline**")
            st.caption("Historical baseline fields are prefilled from Yahoo Finance where available. Maintenance capex is an analyst input.")
            values["revenue"] = _num_input("Revenue", "in_revenue", preset("revenue"), min_value=0.0)
            values["ebitda_margin_pct"] = _num_input("EBITDA margin (%)", "in_ebitda_margin", preset("ebitda_margin_pct"), min_value=-100.0, max_value=100.0)
            values["depreciation"] = _num_input("Depreciation & amortisation", "in_depreciation", preset("depreciation"), min_value=0.0)
            values["tax_rate_pct"] = _num_input("Tax-rate assumption for cash-tax model (%)", "in_tax_rate", preset("tax_rate_pct"), min_value=0.0, max_value=60.0)
            values["maintenance_capex"] = _num_input("Maintenance capex", "in_maintenance_capex", preset("maintenance_capex"), help_text="Enter maintenance-only capex. Do not automatically use total capex unless the analyst has reviewed the split.", min_value=0.0)
            values["operating_nwc"] = _num_input("Operating NWC balance (proxy)", "in_operating_nwc", preset("operating_nwc"), help_text="Yahoo-derived proxy where receivables, inventory and payables are available. Used to project working-capital investment as revenue changes. Can be negative.")
            values["change_in_nwc"] = _num_input("Annual change in operating NWC", "in_change_nwc", preset("change_in_nwc"), help_text="Positive = cash absorbed; negative = cash released. Yahoo-derived value is a proxy from receivables + inventory - payables.")
            values["other_mandatory_cash_outflow"] = _num_input("Other mandatory cash outflows", "in_other_outflow", preset("other_mandatory_cash_outflow"), help_text="Enter zero only if the analyst has confirmed there are no other mandatory cash outflows.", min_value=0.0)
        with b:
            st.markdown("**B. Existing borrower position**")
            st.caption("Reported balances are prefilled where Yahoo Finance provides them; the principal schedule must be confirmed by the analyst.")
            values["existing_debt"] = _num_input("Existing interest-bearing debt", "in_existing_debt", preset("existing_debt"), min_value=0.0)
            values["existing_annual_principal"] = _num_input("Annual existing principal due (held constant per year)", "in_existing_principal", preset("existing_annual_principal"), help_text="Not reliably available from Yahoo Finance. Enter from the borrower's debt schedule / lender statements.", min_value=0.0)
            values["existing_interest_rate_pct"] = _num_input("Existing debt average interest rate (%)", "in_existing_rate", preset("existing_interest_rate_pct"), help_text="Where prefilled, this is an approximation from reported interest expense / average debt. Confirm against loan schedules.", min_value=0.0, max_value=60.0)
            values["cash_balance"] = _num_input("Cash and short-term investments", "in_cash", preset("cash_balance"), min_value=0.0)
            values["current_assets"] = _num_input("Current assets", "in_current_assets", preset("current_assets"), min_value=0.0)
            values["current_liabilities"] = _num_input("Current liabilities", "in_current_liabilities", preset("current_liabilities"), min_value=0.0)
            values["receivables"] = _num_input("Trade receivables", "in_receivables", preset("receivables"), min_value=0.0)
            values["inventory"] = _num_input("Inventory", "in_inventory", preset("inventory"), min_value=0.0)
            values["payables"] = _num_input("Trade payables", "in_payables", preset("payables"), min_value=0.0)
        with c:
            st.markdown("**C. Proposed facility & forecast**")
            st.caption("This release models a proposed corporate term loan. Facility terms and forward assumptions are supplied by the credit analyst.")
            values["proposed_loan"] = _num_input("Proposed term-loan amount", "in_proposed_loan", preset("proposed_loan"), min_value=0.0)
            values["proposed_interest_rate_pct"] = _num_input("Proposed interest rate (%)", "in_proposed_rate", preset("proposed_interest_rate_pct"), min_value=0.0, max_value=60.0)
            tenor_default = int(preset("tenor_years")) if preset("tenor_years") is not None else 5
            values["tenor_years"] = st.number_input("Facility tenor (years)", min_value=1, max_value=30, value=max(1, min(30, tenor_default)), step=1, key=f"in_tenor_{source['ticker']}")
            values["repayment_method"] = st.selectbox("Repayment structure", ["Equal principal", "Equal annual instalment (annuity)", "Bullet (principal at maturity)"], key=f"in_repayment_{source['ticker']}")
            values["revenue_growth_pct"] = _num_input("Annual revenue growth assumption (%)", "in_growth", preset("revenue_growth_pct") if preset("revenue_growth_pct") is not None else 0.0, min_value=-50.0, max_value=100.0)
            values["minimum_dscr"] = _num_input("Minimum DSCR policy threshold (x)", "in_min_dscr", preset("minimum_dscr") if preset("minimum_dscr") is not None else 1.25, min_value=0.1, max_value=5.0)
            values["target_dscr"] = _num_input("Target DSCR (x)", "in_target_dscr", preset("target_dscr") if preset("target_dscr") is not None else 1.50, min_value=0.1, max_value=5.0)
        st.markdown("**Cash-tax treatment**")
        use_cash_tax = st.checkbox("Use actual cash taxes paid from Yahoo Finance (only if the line item is verified)", value=False, key=f"tax_override_{source['ticker']}")
        values["cash_tax_override_enabled"] = use_cash_tax
        if use_cash_tax:
            values["cash_taxes_paid"] = _num_input("Cash taxes paid in latest year", "in_cash_taxes", preset("cash_taxes_paid"), min_value=0.0)
        else:
            values["cash_taxes_paid"] = 0.0
        st.caption("Debt principal schedules, loan pricing, maintenance-only capex, other mandatory cash outflows and policy DSCR thresholds require analyst confirmation. The 1.25x / 1.50x values are editable illustrations, not universal regulatory requirements. Enter 0 only where the analyst has confirmed a nil amount.")
        submitted = st.form_submit_button("Calculate repayment capacity", type="primary", use_container_width=True)
    if submitted:
        values["borrower_name"] = market.get("long_name", source["ticker"])
        values["ticker"] = source["ticker"]
        values["currency"] = market.get("currency")
        values["display_unit"] = unit
        values["cogs"] = source_values.get("cogs")
        values["total_assets"] = source_values.get("total_assets")
        values["total_liabilities"] = source_values.get("total_liabilities")
        values["retained_earnings"] = source_values.get("retained_earnings")
        values["net_worth"] = source_values.get("net_worth")
        values["market_cap"] = source_values.get("market_cap")
        values["ebit"] = source_values.get("reported_ebit")
        required = ["revenue", "ebitda_margin_pct", "depreciation", "maintenance_capex", "operating_nwc", "change_in_nwc", "other_mandatory_cash_outflow", "existing_debt", "existing_annual_principal", "existing_interest_rate_pct", "proposed_loan", "proposed_interest_rate_pct"]
        if not use_cash_tax:
            required.append("tax_rate_pct")
        missing = [name for name in required if values.get(name) is None]
        if values.get("revenue") is not None and values["revenue"] <= 0:
            missing.append("revenue must be positive")
        if values.get("proposed_loan") is not None and values["proposed_loan"] <= 0:
            missing.append("proposed loan must be positive")
        if values.get("target_dscr", 0) < values.get("minimum_dscr", 0):
            missing.append("target DSCR must be at least the minimum DSCR")
        if use_cash_tax and values.get("cash_taxes_paid") is None:
            missing.append("cash taxes paid")
        if missing:
            st.session_state["credit_inputs"] = None
            st.error("Complete or verify the following required inputs before calculating DSCR: " + ", ".join(missing))
        else:
            provenance: dict[str, str] = {}
            tracked_fields = [
                "revenue", "ebitda_margin_pct", "depreciation", "tax_rate_pct", "maintenance_capex",
                "operating_nwc", "change_in_nwc", "other_mandatory_cash_outflow", "existing_debt", "existing_annual_principal",
                "existing_interest_rate_pct", "cash_balance", "current_assets", "current_liabilities",
                "receivables", "inventory", "payables", "proposed_loan", "proposed_interest_rate_pct",
                "other_mandatory_cash_outflow", "revenue_growth_pct", "minimum_dscr", "target_dscr",
            ]
            for field in tracked_fields:
                entered = _safe_float(values.get(field))
                upload_value = _safe_float(uploaded_overrides.get(field))
                yahoo_value = _safe_float(source_values.get(field))
                if upload_value is not None and entered is not None and abs(upload_value - entered) < 1e-8:
                    provenance[field] = "Analyst-uploaded assumption"
                elif yahoo_value is not None and entered is not None and abs(yahoo_value - entered) < 1e-8:
                    provenance[field] = "Yahoo Finance prefill — analyst to verify"
                else:
                    provenance[field] = "Analyst-entered / adjusted"
            values["input_provenance"] = provenance
            st.session_state["credit_inputs"] = values
            st.success("Inputs saved. CREDITLENS will use these assumptions for the current ticker analysis.")
    return st.session_state.get("credit_inputs")


def _chart_financials(financials: pd.DataFrame, market: dict[str, Any], key_prefix: str) -> None:
    if financials.empty:
        st.info("Yahoo Finance did not return annual statements for this ticker.")
        return
    data = financials.copy()
    data["Period"] = data["Period"].map(_period_label)
    col1, col2 = st.columns(2)
    with col1:
        metrics = [x for x in ["revenue", "ebitda", "net_income"] if x in data.columns and data[x].notna().any()]
        if metrics:
            fig = px.bar(
                data,
                x="Period",
                y=metrics,
                barmode="group",
                title="Revenue, EBITDA and net income",
                labels={"value": market.get("display_unit"), "variable": "Measure"},
            )
            fig.update_layout(template="plotly_white", height=360, margin=dict(l=10, r=10, t=55, b=10), legend_title_text="")
            st.plotly_chart(fig, use_container_width=True, key=f"{key_prefix}_rev_ebitda_ni")
    with col2:
        if {"revenue", "ebitda"}.issubset(data.columns):
            data["EBITDA margin"] = data["ebitda"] / data["revenue"].replace(0, np.nan) * 100
            if "net_income" in data.columns:
                data["Net margin"] = data["net_income"] / data["revenue"].replace(0, np.nan) * 100
            cols = [x for x in ["EBITDA margin", "Net margin"] if x in data and data[x].notna().any()]
            if cols:
                fig = px.line(
                    data,
                    x="Period",
                    y=cols,
                    markers=True,
                    title="Profitability trend",
                    labels={"value": "%", "variable": "Margin"},
                )
                fig.update_layout(template="plotly_white", height=360, margin=dict(l=10, r=10, t=55, b=10), legend_title_text="")
                st.plotly_chart(fig, use_container_width=True, key=f"{key_prefix}_margins")




def _resolve_market_metrics(
    ticker_symbol: str, market: dict[str, Any], latest: dict[str, Any]
) -> tuple[float | None, float | None, float | None]:
  scale = _safe_float(market.get("scale_factor")) or (
      1e7
      if market.get("currency") == "INR"
      and market.get("display_unit") == "INR crore"
      else 1.0
  )
  price = _safe_float(market.get("current_price"))
  mcap = _safe_float(market.get("market_cap"))
  ev = _safe_float(market.get("enterprise_value"))
  beta = _safe_float(market.get("beta"))

  if mcap is None or price is None:
    try:
      fi = yf.Ticker(ticker_symbol).fast_info
      if price is None:
        price = _safe_float(
            fi.get("lastPrice")
            or fi.get("last_price")
            or fi.get("previousClose")
        )
      if mcap is None:
        raw_mcap = _safe_float(fi.get("marketCap") or fi.get("market_cap"))
        if raw_mcap is not None:
          mcap = (
              raw_mcap / scale if scale > 1 and raw_mcap > 1e6 else raw_mcap
          )
      if mcap is None and price is not None:
        shares = _safe_float(fi.get("shares"))
        if shares is not None and shares > 0:
          raw_mcap = price * shares
          mcap = (
              raw_mcap / scale if scale > 1 and raw_mcap > 1e6 else raw_mcap
          )
    except Exception:
      pass

  if mcap is None and price is not None:
    for share_key in (
        "ordinary_shares",
        "share_issued",
        "shares_outstanding",
        "diluted_shares",
    ):
      shares = _safe_float(latest.get(share_key)) or _safe_float(
          market.get(share_key)
      )
      if shares is not None and shares > 0:
        raw_mcap = price * shares
        mcap = raw_mcap / scale if scale > 1 and raw_mcap > 1e6 else raw_mcap
        break

  if ev is None and mcap is not None:
    total_debt = _safe_float(latest.get("total_debt"))
    cash = _safe_float(latest.get("cash"))
    if total_debt is not None and cash is not None:
      ev = mcap + total_debt - cash

  return mcap, ev, beta
    
def _render_company_overview(company: dict[str, Any]) -> None:
    market = company["market"]
    financials = company["financials"]
    latest = latest_period(company)
    prefix = _currency_prefix(market)
    mcap = _resolve_market_cap(market, latest)
    beta = _safe_float(market.get("beta"))

    st.subheader("Borrower and company profile")
    st.markdown(f"### {market.get('long_name')}  ·  `{company['ticker']}`")
    st.caption(f"{market.get('exchange')} | {market.get('sector')} | {market.get('industry')} | {market.get('country')} | Reporting currency: {market.get('currency')}")
    st.caption(f"Yahoo Finance retrieval: {company['retrieved_at']} | Monetary units: {market.get('display_unit')}")
    if market.get("industry") == "N/A" or "manufact" not in str(market.get("industry", "")).lower():
        st.warning("This CREDITLENS build is designed around manufacturing borrowers. The ticker is still analysed, but confirm that the company is a manufacturing business before interpreting industry-specific indicators.")
    mcap, ev, beta = _resolve_market_metrics(company["ticker"], market, latest)
    metrics = st.columns(4)
    metrics[0].metric("Share price", _money(market.get("current_price"), prefix))
    metrics[1].metric("Market capitalisation", _money(mcap, prefix))
    metrics[2].metric("Enterprise value", _money(ev, prefix))
    metrics[3].metric("Beta", _multiple(beta))
    st.markdown("#### Latest reported financial period")
    fields = [
        ("Revenue", "revenue"), ("EBITDA", "ebitda"), ("EBIT", "ebit"),
        ("Net income", "net_income"), ("Operating cash flow", "operating_cash_flow"),
        ("Total debt", "total_debt"), ("Cash", "cash"), ("Total assets", "total_assets"),
    ]
    cols = st.columns(4)
    for i, (label, field) in enumerate(fields):
        cols[i % 4].metric(label, _money(latest.get(field), prefix))

    _chart_financials(financials, market, key_prefix=f"overview_{company['ticker']}")

    if not company["price_history"].empty:
        prices = company["price_history"].reset_index()
        date_col = prices.columns[0]
        if "Close" in prices.columns:
            fig = px.line(prices, x=date_col, y="Close", title=f"{company['ticker']} — adjusted daily price history")
            fig.update_layout(template="plotly_white", height=310, yaxis_title=f"Price ({market.get('currency')})", margin=dict(l=10, r=10, t=50, b=10))
            st.plotly_chart(fig, use_container_width=True, key=f"price_history_{company['ticker']}")


def _render_repayment(inputs: dict[str, Any], market: dict[str, Any]) -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any]]:
    metrics = calculate_credit_metrics(inputs)
    prefix = _currency_prefix(market)
    projection = metrics["projection"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Year 1 DSCR", _multiple(metrics.get("dscr")))
    c2.metric("Minimum projected DSCR", _multiple(metrics.get("minimum_projected_dscr")))
    c3.metric("Year 1 CFADS", _money(metrics.get("cfads"), prefix))
    c4.metric("Year 1 total debt service", _money(metrics.get("debt_service"), prefix))
    if metrics.get("dscr") is not None:
        if metrics["dscr"] < 1:
            st.error("Modelled CFADS is below scheduled principal and interest. This is a significant repayment warning under the entered assumptions.")
        elif metrics["dscr"] < metrics["minimum_dscr"]:
            st.warning(f"DSCR is below the configured minimum threshold of {metrics['minimum_dscr']:.2f}x.")
        elif metrics["dscr"] < metrics["target_dscr"]:
            st.warning(f"DSCR meets the configured minimum but is below the target of {metrics['target_dscr']:.2f}x.")
        else:
            st.success("Modelled base-case DSCR is at or above the configured target. Verify inputs and downside resilience before relying on this result.")
    fig = go.Figure()
    fig.add_trace(go.Bar(x=projection["Year"], y=projection["CFADS"], name="CFADS"))
    fig.add_trace(go.Bar(x=projection["Year"], y=projection["Debt service"], name="Debt service"))
    fig.update_layout(barmode="group", title="Projected CFADS vs total debt service", template="plotly_white", height=370, yaxis_title=market.get("display_unit"), margin=dict(l=10, r=10, t=55, b=10))
    st.plotly_chart(fig, use_container_width=True, key=f"cfads_vs_debt_service_{inputs['ticker']}")

    dscr_fig = px.line(projection, x="Year", y="DSCR", markers=True, title="Projected DSCR across facility tenor")
    dscr_fig.add_hline(y=metrics["minimum_dscr"], line_dash="dash", annotation_text="Configured minimum")
    dscr_fig.add_hline(y=metrics["target_dscr"], line_dash="dot", annotation_text="Configured target")
    dscr_fig.update_layout(template="plotly_white", height=330, yaxis_title="DSCR (x)", margin=dict(l=10, r=10, t=55, b=10))
    st.plotly_chart(dscr_fig, use_container_width=True, key=f"projected_dscr_{inputs['ticker']}")

    st.markdown("#### Annual repayment schedule")
    st.dataframe(projection.style.format({c: "{:,.2f}" for c in projection.select_dtypes(include=[np.number]).columns}), use_container_width=True, hide_index=True)
    csv = projection.to_csv(index=False).encode("utf-8")
    st.download_button("Download repayment projection CSV", csv, f"{inputs['ticker']}_repayment_projection.csv", "text/csv", key=f"dl_repayment_{inputs['ticker']}")
    flags = preliminary_flags(inputs, metrics)
    st.markdown("#### Credit review flags")
    for flag in flags:
        message = f"**{flag['signal']}** — {flag['detail']}"
        if flag["severity"] == "High":
            st.error(message)
        elif flag["severity"] == "Medium":
            st.warning(message)
        else:
            st.success(message)
    return metrics, projection, {"flags": flags}


def _render_stress(inputs: dict[str, Any], metrics: dict[str, Any], market: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    st.markdown("### Downside assumptions")
    left, right = st.columns(2)
    with left:
        rev_shock = st.slider("Revenue decline (%)", 0, 50, 10, 1, key="stress_revenue")
        margin_shock = st.slider("EBITDA margin compression (percentage points)", 0.0, 15.0, 2.0, 0.5, key="stress_margin")
    with right:
        rate_shock = st.slider("Average interest-rate increase on all debt (percentage points)", 0.0, 8.0, 2.0, 0.25, key="stress_rate")
        dso_shock = st.slider("Additional receivables collection delay (days)", 0, 180, 15, 5, key="stress_dso")
    stressed = project_cfads(inputs, rate_shock_pp=rate_shock, revenue_shock_pct=rev_shock, margin_shock_pp=margin_shock, dso_shock_days=dso_shock)
    first = stressed.iloc[0]
    base_dscr = metrics.get("dscr")
    stress_dscr = _safe_float(first.get("DSCR"))
    c1, c2, c3 = st.columns(3)
    c1.metric("Base-case DSCR", _multiple(base_dscr))
    c2.metric("Stressed Year 1 DSCR", _multiple(stress_dscr), delta=(stress_dscr - base_dscr) if stress_dscr is not None and base_dscr is not None else None, delta_color="inverse")
    c3.metric("Stressed CFADS", _money(first.get("CFADS"), _currency_prefix(market)))
    if stress_dscr is not None and stress_dscr < metrics["minimum_dscr"]:
        st.error("The selected downside scenario breaches the configured minimum DSCR. Review facility sizing, repayment structure, liquidity buffers and covenants.")
    elif stress_dscr is not None:
        st.info("Compare this downside DSCR with the lender's approved policy and the borrower's ability to absorb further shocks.")
    fig = px.line(stressed, x="Year", y="DSCR", markers=True, title="DSCR under selected downside assumptions")
    fig.add_hline(y=metrics["minimum_dscr"], line_dash="dash", annotation_text="Configured minimum")
    fig.update_layout(template="plotly_white", height=330, yaxis_title="DSCR (x)", margin=dict(l=10, r=10, t=55, b=10))
    st.plotly_chart(fig, use_container_width=True, key=f"stressed_dscr_{inputs['ticker']}")

    declines = [0, 5, 10, 15, 20, 25]
    rate_shocks = [0, 1, 2, 3, 4]
    matrix = []
    for decline in declines:
        row = {"Revenue decline": f"{decline}%"}
        for rate in rate_shocks:
            scenario = project_cfads(inputs, rate_shock_pp=rate, revenue_shock_pct=decline, margin_shock_pp=margin_shock, dso_shock_days=dso_shock)
            row[f"+{rate} pp rate"] = _safe_float(scenario.iloc[0]["DSCR"])
        matrix.append(row)
    sensitivity = pd.DataFrame(matrix)
    st.markdown("#### DSCR sensitivity matrix")
    st.caption(f"Margin compression held at {margin_shock:.1f} pp; additional DSO held at {dso_shock} days. Each cell is a model output, not a forecast.")
    st.dataframe(sensitivity.style.format({c: "{:.2f}x" for c in sensitivity.columns if c != "Revenue decline"}).background_gradient(cmap="RdYlGn", subset=[c for c in sensitivity.columns if c != "Revenue decline"]), hide_index=True, use_container_width=True)
    return stressed, {"revenue_decline_pct": rev_shock, "margin_compression_pp": margin_shock, "rate_shock_pp": rate_shock, "additional_dso_days": dso_shock, "stress_dscr": stress_dscr, "sensitivity": sensitivity}


def _earnings_quality_flags(latest: dict[str, Any]) -> list[dict[str, str]]:
    flags: list[dict[str, str]] = []
    ocf_ni = _safe_float(latest.get("ocf_to_net_income"))
    accruals = _safe_float(latest.get("accruals_to_average_assets"))
    revenue_growth = _safe_float(latest.get("revenue_growth_pct"))
    receivables_growth = _safe_float(latest.get("receivables_growth_pct"))
    inventory_growth = _safe_float(latest.get("inventory_growth_pct"))
    if _safe_float(latest.get("ebitda")) is not None and _safe_float(latest.get("ebitda")) < 0:
        flags.append({"severity": "High", "signal": "Negative reported EBITDA", "detail": "Operating earnings are negative in the latest Yahoo Finance period. Review one-off items, cost base, segment performance and the borrower's ability to generate cash before using a standard EBITDA-based credit assessment."})
    if ocf_ni is not None:
        if ocf_ni < 0:
            flags.append({"severity": "High", "signal": "Operating cash flow is negative while net income is positive", "detail": "Review working-capital movements, non-cash earnings, customer collections and one-off items."})
        elif ocf_ni < 0.8:
            flags.append({"severity": "Medium", "signal": "Operating cash flow trails accounting earnings", "detail": f"Operating cash flow / net income is {ocf_ni:.2f}x. Review the cash conversion trend over more than one period."})
    if accruals is not None and accruals > 0.10:
        flags.append({"severity": "Medium", "signal": "High accruals relative to average assets", "detail": f"(Net income − operating cash flow) / average assets is {accruals:.1%}. This is a screening prompt, not evidence of manipulation."})
    if revenue_growth is not None and receivables_growth is not None and receivables_growth - revenue_growth > 15:
        flags.append({"severity": "Medium", "signal": "Receivables growth materially exceeds revenue growth", "detail": f"Receivables growth is {receivables_growth:.1f}% versus revenue growth of {revenue_growth:.1f}%. Review ageing, customer concentration and credit terms."})
    if revenue_growth is not None and inventory_growth is not None and inventory_growth - revenue_growth > 15:
        flags.append({"severity": "Medium", "signal": "Inventory growth materially exceeds revenue growth", "detail": f"Inventory growth is {inventory_growth:.1f}% versus revenue growth of {revenue_growth:.1f}%. Review slow-moving / obsolete stock and demand planning."})
    if not flags:
        flags.append({"severity": "Low", "signal": "No selected earnings-quality trigger from available data", "detail": "Absence of a flag does not establish earnings quality. Inspect cash-flow notes, receivable ageing and inventory schedules."})
    return flags


def _render_financial_health(inputs: dict[str, Any], metrics: dict[str, Any], latest: dict[str, Any], market: dict[str, Any], is_manufacturing_confirmed: bool) -> None:
    a, b, c, d = st.columns(4)
    a.metric("Net debt / EBITDA", _multiple(metrics.get("net_debt_ebitda")))
    b.metric("Current ratio", _multiple(metrics.get("current_ratio")))
    c.metric("Quick ratio", _multiple(metrics.get("quick_ratio")))
    d.metric("Interest coverage", _multiple(metrics.get("interest_coverage")))
    e, f, g = st.columns(3)
    e.metric("DSO", f"{metrics['dso']:.0f} days" if metrics.get("dso") is not None else "N/A")
    f.metric("DIO", f"{metrics['dio']:.0f} days" if metrics.get("dio") is not None else "N/A")
    g.metric("Cash conversion cycle", f"{metrics['ccc']:.0f} days" if metrics.get("ccc") is not None else "N/A")
    zdata = dict(inputs)
    zdata["revenue"] = inputs.get("revenue", 0.0)
    zdata["ebit"] = latest.get("ebit")
    zscore = altman_z_public_manufacturing(zdata) if is_manufacturing_confirmed else None
    st.markdown("#### Earnings quality and working-capital signals")
    forensic_rows = [
        {"Indicator": "Operating cash flow / net income", "Value": _multiple(latest.get("ocf_to_net_income"))},
        {"Indicator": "Accruals / average assets", "Value": _pct((latest.get("accruals_to_average_assets") * 100) if latest.get("accruals_to_average_assets") is not None else None)},
        {"Indicator": "Revenue growth", "Value": _pct(latest.get("revenue_growth_pct"))},
        {"Indicator": "Receivables growth", "Value": _pct(latest.get("receivables_growth_pct"))},
        {"Indicator": "Inventory growth", "Value": _pct(latest.get("inventory_growth_pct"))},
    ]
    st.dataframe(pd.DataFrame(forensic_rows), hide_index=True, use_container_width=True)
    st.markdown("#### Financial distress screening")
    if zscore is not None:
        st.metric("Altman Z-Score – public manufacturing formulation", f"{zscore:.2f}")
        st.caption("Classic Altman Z formulation for publicly traded manufacturing firms. It is a screening indicator with sector, accounting and jurisdiction limitations; it is not a probability of default or a lending decision.")
    else:
        if not is_manufacturing_confirmed:
            st.info("Altman Z-Score is not shown until the analyst confirms this is a manufacturing company. The classic public-manufacturer formulation is not suitable for every sector.")
        else:
            st.info("Altman Z-Score is unavailable because one or more required fields (market capitalisation, retained earnings, total liabilities, total assets, current assets/current liabilities or EBIT) were not returned. Do not substitute guessed values.")
    with st.expander("Show source financial statement data"):
        st.write("Latest annual reported period: ", latest.get("period", "N/A"))
        st.dataframe(pd.DataFrame([latest]), use_container_width=True)


def _render_crri(metrics: dict[str, Any], stress_dscr: float | None) -> None:
    enriched = dict(metrics)
    enriched["stress_dscr"] = stress_dscr
    score = calculate_crri(enriched)
    st.markdown("### CREDITLENS Repayment Resilience Index (CRRI)")
    st.caption("A transparent, preliminary internal screening construct. Weights and bands are configurable design assumptions, not a regulator, rating-agency or lender-approved credit rating. Its stress component uses the app's standard sensitivity case: revenue -10%, EBITDA margin -2 percentage points, interest rates +2 percentage points and DSO +15 days.")
    if score["score"] is None:
        st.info("CRRI cannot be calculated because no score components are available.")
        return
    x, y = st.columns([1, 2])
    x.metric("CRRI screening score", f"{score['score']:.0f}/100")
    x.metric("Weight coverage", f"{score['coverage_pct']:.0f}%")
    table = pd.DataFrame([{"Component": n, "Score (0–100)": s, "Weight (%)": w} for n, s, w in score["components"]])
    y.dataframe(table.style.format({"Score (0–100)": "{:.0f}", "Weight (%)": "{:.0f}"}), hide_index=True, use_container_width=True)
    if score["coverage_pct"] < 100:
        st.warning("CRRI coverage is incomplete. The overall score is calculated only across available components; it must not be compared directly with a fully populated borrower score.")


def _ai_credit_brief(inputs: dict[str, Any], metrics: dict[str, Any], flags: list[dict[str, str]], market: dict[str, Any]) -> str:
    api_key = ""
    try:
        api_key = str(st.secrets.get("GEMINI_API_KEY", ""))
    except Exception:
        api_key = ""
    api_key = api_key or os.getenv("GEMINI_API_KEY", "") or st.session_state.get("gemini_key", "")
    if not api_key:
        return "Gemini API key is not configured. Add GEMINI_API_KEY to Streamlit Secrets or enter it in the sidebar."
    try:
        from google import genai
        client = genai.Client(api_key=api_key)
        ai_inputs = {k: v for k, v in inputs.items() if k != "input_provenance"}
        ai_metrics = {k: v for k, v in metrics.items() if k != "projection"}
        prompt = f"""You are assisting a corporate credit analyst reviewing a real listed borrower in a manufacturing / industrial context. Produce a concise preliminary credit review memo from ONLY the supplied data. Do not invent facts, fill missing values, claim the borrower is creditworthy, or approve/decline a loan. Distinguish Yahoo Finance figures from analyst-entered assumptions. State that CFADS is modelled and list key assumptions. Explain DSCR, projected minimum DSCR, leverage, liquidity, interest coverage, working capital and risk flags. If an input is missing, explicitly say so. Include source/data limitations and analyst follow-up questions. Use cautious language.\n\nTicker/company: {inputs.get('ticker')} / {market.get('long_name')}\nIndustry: {market.get('industry')}\nDisplay units: {inputs.get('display_unit')}\nEntered inputs: {ai_inputs}\nCalculated credit metrics: {ai_metrics}\nRule-based flags: {flags}\n"""
        try:
            primary_model = str(st.secrets.get("GEMINI_MODEL", "gemini-3.8-flash"))
            fallback_model = str(st.secrets.get("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite"))
        except Exception:
            primary_model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
            fallback_model = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")
        try:
            response = client.models.generate_content(model=primary_model, contents=prompt)
        except Exception as primary_error:
            if "503" not in str(primary_error) or not fallback_model or fallback_model == primary_model:
                raise
            response = client.models.generate_content(model=fallback_model, contents=prompt)
        return (response.text or "No text returned by Gemini.").strip()
    except Exception as exc:
        return f"Gemini analysis unavailable: {exc}"


def _render_data_sources(company: dict[str, Any], latest: dict[str, Any]) -> None:
    st.markdown("### Data provenance and coverage")
    status_rows = [{"Data source": name.replace("_", " ").title(), "Status": status} for name, status in company["source_status"].items()]
    st.dataframe(pd.DataFrame(status_rows), hide_index=True, use_container_width=True)
    st.caption("Yahoo Finance data is public-market information retrieved via yfinance at analysis time. It is not an audited lender data room. Verify financial figures against audited statements and official filings.")
    col1, col2 = st.columns(2)
    with col1:
        if not company["financials"].empty:
            st.download_button("Download standardised annual financials", company["financials"].to_csv(index=False).encode("utf-8"), f"{company['ticker']}_annual_financials.csv", "text/csv", key=f"dl_fin_{company['ticker']}")
    with col2:
        st.download_button("Download raw source mapping summary", pd.DataFrame([latest]).to_csv(index=False).encode("utf-8"), f"{company['ticker']}_latest_period_inputs.csv", "text/csv", key=f"dl_raw_{company['ticker']}")
    with st.expander("Raw Yahoo Finance statements"):
        for name, frame in company["statements_raw"].items():
            st.markdown(f"**{name.replace('_', ' ').title()}**")
            if frame.empty:
                st.info("Not returned for this ticker.")
            else:
                st.dataframe(frame, use_container_width=True)


def main() -> None:
    st.markdown('<div class="eyebrow">CORPORATE CREDIT INTELLIGENCE</div>', unsafe_allow_html=True)
    st.markdown('<div class="main-title">CREDITLENS</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Real-company credit analysis · DSCR-led repayment capacity · Manufacturing borrower focus</div>', unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("## 🏦 CREDITLENS")
        st.caption("Analyse a real listed company using its Yahoo Finance ticker.")
        ticker_input = st.text_input("Yahoo Finance ticker", placeholder="e.g. HINDALCO.NS, TATAMOTORS.NS, CAT")
        st.caption("Use exchange suffixes where needed: .NS / .BO for Indian listings. The app does not preload fictional borrower data.")
        if st.button("Fetch real company data", type="primary", use_container_width=True):
            if not ticker_input.strip():
                st.error("Enter a Yahoo Finance ticker first.")
            else:
                try:
                    with st.spinner(f"Retrieving Yahoo Finance data for {ticker_input.strip().upper()}..."):
                        company_data = cached_company(ticker_input.strip().upper())
                    st.session_state["company_data"] = company_data
                    st.session_state["credit_inputs"] = None
                    st.session_state.pop("ai_memo", None)
                    st.session_state.pop("input_overrides", None)
                    st.session_state.pop("input_upload_signature", None)
                    for key in list(st.session_state.keys()):
                        if str(key).startswith("in_") or str(key).startswith("tax_override_"):
                            st.session_state.pop(key, None)
                    st.success("Real company data retrieved.")
                except Exception as exc:
                    st.error(f"Unable to retrieve ticker data: {exc}")
        if st.button("Clear current company", use_container_width=True):
            cached_company.clear()
            for key in ["company_data", "credit_inputs", "ai_memo", "stress_scenario", "input_overrides"]:
                st.session_state.pop(key, None)
            st.rerun()
        template_path = os.path.join(os.path.dirname(__file__), "templates", "credit_assumptions_template.csv")
        if os.path.exists(template_path):
            with open(template_path, "rb") as f:
                st.download_button("Download blank credit-input template", f.read(), "credit_assumptions_template.csv", "text/csv", use_container_width=True)
        uploaded = st.file_uploader("Optional analyst assumptions (CSV / XLSX)", type=["csv", "xlsx"], help="Use a two-column field,value file based on the blank template. Uploaded values prefill the editable inputs; they do not replace Yahoo Finance source data.")
        if uploaded is not None:
            uploaded_bytes = uploaded.getvalue()
            upload_signature = hashlib.sha256(uploaded_bytes).hexdigest()
            if upload_signature != st.session_state.get("input_upload_signature"):
                try:
                    if uploaded.name.lower().endswith(".csv"):
                        upload_df = pd.read_csv(io.BytesIO(uploaded_bytes))
                    else:
                        upload_df = pd.read_excel(io.BytesIO(uploaded_bytes))
                    upload_df.columns = [str(c).strip().lower() for c in upload_df.columns]
                    if {"field", "value"}.issubset(set(upload_df.columns)):
                        overrides = {
                            str(r["field"]).strip(): _safe_float(r["value"])
                            for _, r in upload_df.iterrows()
                            if str(r["field"]).strip() and _safe_float(r["value"]) is not None
                        }
                        st.session_state["input_overrides"] = overrides
                        st.session_state["credit_inputs"] = None
                        st.session_state.pop("ai_memo", None)
                        st.session_state["input_upload_signature"] = upload_signature
                        for old_key in list(st.session_state.keys()):
                            if str(old_key).startswith("in_"):
                                st.session_state.pop(old_key, None)
                        st.success(f"Loaded {len(overrides)} analyst input(s). Review them in the credit form before calculating.")
                    else:
                        st.error("Upload must contain columns named field and value.")
                except Exception as exc:
                    st.error(f"Could not read the assumptions file: {exc}")
        if st.session_state.get("input_overrides"):
            st.caption(f"Loaded analyst assumptions: {len(st.session_state['input_overrides'])} field(s). These prefill the form and remain editable.")
            if st.button("Clear uploaded assumptions", use_container_width=True):
                st.session_state.pop("input_overrides", None)
                st.session_state.pop("input_upload_signature", None)
                st.session_state["credit_inputs"] = None
                st.session_state.pop("ai_memo", None)
                for old_key in list(st.session_state.keys()):
                    if str(old_key).startswith("in_"):
                        st.session_state.pop(old_key, None)
                st.rerun()
        try:
            configured_gemini_key = str(st.secrets.get("GEMINI_API_KEY", ""))
        except Exception:
            configured_gemini_key = os.getenv("GEMINI_API_KEY", "")
        if not configured_gemini_key:
            st.text_input("Gemini API key (optional)", type="password", key="gemini_key")
        st.divider()
        st.markdown("**Data policy**")
        st.caption("Yahoo Finance ticker data are the factual company baseline. Loan schedules, proposed facility terms, maintenance capex and some cash-flow assumptions are not fabricated; the analyst must enter or confirm them.")
        st.caption("CREDITLENS is an academic decision-support prototype, not a lender-approved rating or credit sanction system.")

    company = st.session_state.get("company_data")
    if not company:
        st.info("Enter a real Yahoo Finance ticker in the sidebar and click **Fetch real company data** to begin. No fabricated borrower or synthetic company financials are loaded.")
        st.markdown("### What CREDITLENS retrieves from Yahoo Finance")
        cols = st.columns(4)
        cols[0].markdown("**Income statement**\n\nRevenue, cost of revenue, EBITDA, EBIT, interest, tax and net income fields where provided.")
        cols[1].markdown("**Balance sheet**\n\nAssets, liabilities, equity, debt, cash, receivables, inventory and payables.")
        cols[2].markdown("**Cash flow**\n\nOperating cash flow, depreciation, capital expenditure and tax cash-flow fields where available.")
        cols[3].markdown("**Market context**\n\nMarket capitalisation, enterprise value, share-price history and industry classification.")
        st.markdown("### Repayment capacity methodology")
        st.latex(r"CFADS = EBITDA - Cash\ Taxes - Maintenance\ Capex - \Delta NWC - Other\ Mandatory\ Cash\ Outflows")
        st.latex(r"DSCR = \frac{CFADS}{Existing\ and\ Proposed\ Principal + Interest}")
        st.warning("Yahoo Finance does not provide a complete borrower debt maturity schedule or proposed loan terms. The analyst must enter or confirm those inputs before the app calculates a DSCR.")
        return

    market = company["market"]
    latest = latest_period(company)
    industry_text = f"{market.get('sector', '')} {market.get('industry', '')}".lower()
    industry_hint = any(term in industry_text for term in ["manufact", "auto parts", "steel", "aluminum", "industrial machinery", "building materials", "paper products", "electrical equipment", "chemicals", "packaging"])
    is_manufacturing_confirmed = st.checkbox(
        "I confirm that this borrower is a manufacturing / industrial operating company (required to display the classic public-manufacturer Altman Z screen).",
        value=industry_hint,
        key=f"manufacturing_confirm_{company['ticker']}",
        help="Yahoo sector labels are not sufficient to determine the applicable Altman model. Confirm the business classification yourself before using the manufacturing formulation.",
    )
    if not is_manufacturing_confirmed:
        st.info("The real ticker data will still be analysed. The manufacturing-specific Altman Z screen stays disabled until you confirm the borrower's business type.")

    tabs = st.tabs([
        "Credit overview", "Repayment capacity", "Financial analysis",
        "Stress testing", "CRRI & risk flags", "AI credit memo", "Data & methodology"
    ])

    with tabs[0]:
        _render_company_overview(company)
        st.markdown("### Analyst-confirmed facility and CFADS inputs")
        st.caption("Values prefilled from Yahoo Finance are shown with their source label. Missing credit-specific fields are intentionally blank; enter them using borrower information or documented analyst assumptions.")
        inputs = _get_user_inputs(company, market)
        if inputs:
            metrics = calculate_credit_metrics(inputs)
            base_stress = project_cfads(inputs, revenue_shock_pct=10, margin_shock_pp=2, rate_shock_pp=2, dso_shock_days=15)
            metrics["stress_dscr"] = _safe_float(base_stress.iloc[0]["DSCR"])
            _render_crri(metrics, metrics["stress_dscr"])
        else:
            st.info("Complete the inputs and submit the form to unlock DSCR, CRRI and scenario analysis.")

    inputs = st.session_state.get("credit_inputs")
    if inputs:
        metrics = calculate_credit_metrics(inputs)
        standard_stress = project_cfads(inputs, revenue_shock_pct=10, margin_shock_pp=2, rate_shock_pp=2, dso_shock_days=15)
        metrics["stress_dscr"] = _safe_float(standard_stress.iloc[0]["DSCR"])

        with tabs[1]:
            st.subheader("Repayment capacity assessment")
            st.caption("CFADS = EBITDA − modelled cash taxes − maintenance capex − change in operating NWC − other mandatory cash outflows. Debt service includes the existing debt schedule plus the proposed facility.")
            _render_repayment(inputs, market)

        with tabs[2]:
            st.subheader("Financial statement analysis")
            financials = company["financials"]
            if financials.empty:
                st.info("No annual financial statement data was returned for this ticker.")
            else:
                st.dataframe(financials, hide_index=True, use_container_width=True)
                _chart_financials(financials, market, key_prefix=f"fin_tab_active_{company['ticker']}")
            st.markdown("#### Selected historical indicators")
            indicators = {
                "Revenue growth (%)": latest.get("revenue_growth_pct"),
                "EBITDA growth (%)": latest.get("ebitda_growth_pct"),
                "Net income growth (%)": latest.get("net_income_growth_pct"),
                "Operating cash flow growth (%)": latest.get("operating_cash_flow_growth_pct"),
                "Operating cash flow / total debt": div_safe(latest.get("operating_cash_flow"), latest.get("total_debt")),
                "Net debt": latest.get("net_debt"),
                "Total debt": latest.get("total_debt"),
            }
            st.dataframe(pd.DataFrame([{"Metric": key, "Value": value} for key, value in indicators.items()]), hide_index=True, use_container_width=True)

        with tabs[3]:
            st.subheader("Stress testing and sensitivity analysis")
            stressed, scenario = _render_stress(inputs, metrics, market)
            st.session_state["stress_scenario"] = scenario

        with tabs[4]:
            st.subheader("Credit risk and early-warning indicators")
            _render_financial_health(inputs, metrics, latest, market, is_manufacturing_confirmed)
            st.markdown("#### CRRI – Credit Repayment Resilience Index")
            _render_crri(metrics, metrics.get("stress_dscr"))
            st.markdown("#### Rule-based early-warning flags")
            combined_flags = preliminary_flags(inputs, metrics) + _earnings_quality_flags(latest)
            for flag in combined_flags:
                msg = f"**{flag['signal']}** — {flag['detail']}"
                if flag["severity"] == "High":
                    st.error(msg)
                elif flag["severity"] == "Medium":
                    st.warning(msg)
                else:
                    st.success(msg)

        with tabs[5]:
            st.subheader("AI-assisted preliminary credit memo")
            st.caption("Gemini receives calculated metrics and explicitly labelled analyst assumptions. It must not invent missing borrower information or approve / decline credit.")
            if st.button("Generate AI credit memo", type="primary", key="generate_credit_memo"):
                with st.spinner("Generating an evidence-based preliminary credit memo..."):
                    memo = _ai_credit_brief(inputs, metrics, preliminary_flags(inputs, metrics) + _earnings_quality_flags(latest), market)
                    st.session_state["ai_memo"] = memo
            if st.session_state.get("ai_memo"):
                st.markdown(st.session_state["ai_memo"])
                st.download_button("Download credit memo", st.session_state["ai_memo"].encode("utf-8"), f"{company['ticker']}_credit_memo.txt", "text/plain", key=f"dl_memo_{company['ticker']}")
            else:
                st.info("Add GEMINI_API_KEY in Streamlit Secrets or enter it in the sidebar when prompted to generate AI commentary.")

        with tabs[6]:
            st.subheader("Data sources, assumptions and methodology")
            _render_data_sources(company, latest)
            st.markdown("#### CFADS and DSCR definitions")
            st.latex(r"CFADS = EBITDA - Cash\ Taxes - Maintenance\ Capex - \Delta NWC - Other\ Mandatory\ Cash\ Outflows")
            st.latex(r"DSCR = \frac{CFADS}{Scheduled\ Principal + Interest}")
            st.markdown("#### Input-level provenance")
            provenance = inputs.get("input_provenance", {})
            if provenance:
                st.dataframe(pd.DataFrame([{"Input field": k.replace("_", " ").title(), "Input source": v} for k, v in provenance.items()]), hide_index=True, use_container_width=True)
            st.markdown("**Input provenance:** Yahoo Finance values are dynamic public-data fields; editable fields such as maintenance capex, existing annual principal, debt interest rates and proposed facility terms are analyst inputs. Check all fields against borrower-provided documents before relying on them.")
            st.markdown("**Limitations:** Annual public financial statements are not a substitute for management accounts, bank statements, sanctioned debt schedules, covenant certificates or verified cash-flow forecasts. This academic prototype does not issue a credit sanction or probability-of-default rating.")
    else:
        with tabs[1]:
            st.info("Complete the analyst-confirmed facility and CFADS inputs in the Credit overview tab to calculate repayment capacity.")
        with tabs[2]:
            st.subheader("Financial statements retrieved for the real ticker")
            if company["financials"].empty:
                st.info("No annual statements were returned by Yahoo Finance for this ticker.")
            else:
                st.dataframe(company["financials"], hide_index=True, use_container_width=True)
                _chart_financials(company["financials"], market, key_prefix=f"fin_tab_empty_{company['ticker']}")
        for index in [3, 4, 5]:
            with tabs[index]:
                st.info("Complete the analyst-confirmed facility and CFADS inputs in the Credit overview tab to unlock this module.")
        with tabs[6]:
            st.subheader("Data sources and methodology")
            _render_data_sources(company, latest)
            st.caption("Yahoo Finance does not provide every borrower-level input required for underwriting. Missing values must be entered and verified by the analyst.")


def div_safe(a: Any, b: Any) -> float | None:
    a, b = _safe_float(a), _safe_float(b)
    if a is None or b in (None, 0):
        return None
    return a / b


if __name__ == "__main__":
    main()
