"""Transparent credit calculations for ticker-driven manufacturing borrower review.

Monetary inputs must use one consistent unit (INR crore for Indian listings,
otherwise the selected Yahoo Finance currency millions). CFADS is an analyst
modelled measure, not a figure assumed to be directly reported by Yahoo Finance.
"""
from __future__ import annotations
from typing import Any
import math
import pandas as pd


def num(data: dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        value = float(data.get(key, default))
        return value if math.isfinite(value) else default
    except (TypeError, ValueError):
        return default


def div(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    try:
        aa, bb = float(a), float(b)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(aa) or not math.isfinite(bb) or abs(bb) < 1e-12:
        return None
    value = aa / bb
    return value if math.isfinite(value) else None


def optional_num(data: dict[str, Any], key: str) -> float | None:
    value = data.get(key)
    if value is None:
        return None
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def debt_schedule(data: dict[str, Any], rate_shock_pp: float = 0.0) -> pd.DataFrame:
    """Annual debt service schedule for existing and proposed debt."""
    years = max(1, int(num(data, "tenor_years", 5)))
    old_balance = max(0.0, num(data, "existing_debt"))
    old_principal_annual = max(0.0, num(data, "existing_annual_principal"))
    old_rate = max(0.0, num(data, "existing_interest_rate_pct") + rate_shock_pp) / 100.0
    new_balance = max(0.0, num(data, "proposed_loan"))
    new_rate = max(0.0, num(data, "proposed_interest_rate_pct") + rate_shock_pp) / 100.0
    method = str(data.get("repayment_method", "Equal principal"))
    if method == "Equal annual instalment (annuity)" and new_balance > 0:
        annual_payment = new_balance / years if new_rate == 0 else new_balance * new_rate / (1 - (1 + new_rate) ** (-years))
    else:
        annual_payment = 0.0
    rows = []
    for year in range(1, years + 1):
        old_interest = old_balance * old_rate
        old_principal = min(old_balance, old_principal_annual)
        old_balance_close = max(0.0, old_balance - old_principal)
        new_interest = new_balance * new_rate
        if method == "Equal annual instalment (annuity)":
            new_payment = min(new_balance + new_interest, annual_payment)
            new_principal = min(new_balance, max(0.0, new_payment - new_interest))
        elif method == "Bullet (principal at maturity)":
            new_principal = new_balance if year == years else 0.0
        else:
            new_principal = min(new_balance, num(data, "proposed_loan") / years)
        new_balance_close = max(0.0, new_balance - new_principal)
        total_principal = old_principal + new_principal
        total_interest = old_interest + new_interest
        rows.append({
            "Year": f"Year {year}",
            "Existing opening debt": old_balance,
            "Existing principal": old_principal,
            "Existing interest": old_interest,
            "New loan opening balance": new_balance,
            "New loan principal": new_principal,
            "New loan interest": new_interest,
            "Total principal": total_principal,
            "Total interest": total_interest,
            "Total debt service": total_principal + total_interest,
            "Closing existing debt": old_balance_close,
            "Closing new loan debt": new_balance_close,
            "Closing total debt": old_balance_close + new_balance_close,
        })
        old_balance, new_balance = old_balance_close, new_balance_close
    return pd.DataFrame(rows)


def project_cfads(data: dict[str, Any], rate_shock_pp: float = 0.0,
                  revenue_shock_pct: float = 0.0, margin_shock_pp: float = 0.0,
                  dso_shock_days: float = 0.0) -> pd.DataFrame:
    """Project CFADS and DSCR across the proposed facility tenor.

    CFADS = EBITDA - cash taxes - maintenance capex - change in operating NWC
            - other mandatory operating cash outflows.
    Positive change in NWC means cash is absorbed. This model requires the user
    to validate maintenance capex, taxes and working-capital assumptions.
    """
    years = max(1, int(num(data, "tenor_years", 5)))
    revenue0 = num(data, "revenue")
    margin0 = num(data, "ebitda_margin_pct") / 100.0
    depreciation0 = num(data, "depreciation")
    tax_rate = min(1.0, max(0.0, num(data, "tax_rate_pct") / 100.0))
    capex_ratio = num(data, "maintenance_capex") / revenue0 if revenue0 > 0 else 0.0
    nwc_ratio = num(data, "operating_nwc") / revenue0 if revenue0 > 0 else 0.0
    growth = num(data, "revenue_growth_pct") / 100.0
    other_outflow = max(0.0, num(data, "other_mandatory_cash_outflow"))
    initial_delta_nwc = num(data, "change_in_nwc")
    tax_override = bool(data.get("cash_tax_override_enabled", False))
    tax_override_amount = max(0.0, num(data, "cash_taxes_paid"))
    schedule = debt_schedule(data, rate_shock_pp=rate_shock_pp)
    previous_revenue = revenue0
    rows = []
    for i, ds in schedule.iterrows():
        year = i + 1
        revenue = revenue0 * ((1 + growth) ** (year - 1)) * (1 - revenue_shock_pct / 100.0)
        # Preserve negative EBITDA margins: forcing them to zero would conceal distress.
        margin = max(-1.0, margin0 - margin_shock_pp / 100.0)
        ebitda = revenue * margin
        depreciation = depreciation0 * (revenue / revenue0) if revenue0 > 0 else depreciation0
        ebit = ebitda - depreciation
        if year == 1:
            delta_nwc = initial_delta_nwc + (revenue * max(0.0, dso_shock_days) / 365.0)
        else:
            # Retain the sign of the operating-NWC ratio: negative operating NWC
            # can release cash as sales expand (supplier/customer-funded cycles).
            delta_nwc = nwc_ratio * (revenue - previous_revenue)
            delta_nwc += revenue * max(0.0, dso_shock_days) / 365.0 if year == 1 else 0.0
        total_interest = float(ds["Total interest"])
        cash_taxes = (tax_override_amount * (revenue / revenue0 if revenue0 > 0 else 1.0)) if tax_override else max(0.0, ebit - total_interest) * tax_rate
        maintenance_capex = max(0.0, revenue * capex_ratio)
        cfads = ebitda - cash_taxes - maintenance_capex - delta_nwc - other_outflow
        debt_service = float(ds["Total debt service"])
        dscr = div(cfads, debt_service)
        rows.append({
            "Year": ds["Year"], "Revenue": revenue, "EBITDA": ebitda,
            "EBIT": ebit, "Cash taxes (modelled)": cash_taxes,
            "Maintenance capex": maintenance_capex,
            "Change in NWC (cash absorbed +)": delta_nwc,
            "Other mandatory outflows": other_outflow,
            "CFADS": cfads, "Principal": ds["Total principal"],
            "Interest": total_interest, "Debt service": debt_service,
            "DSCR": dscr, "Closing total debt": ds["Closing total debt"],
        })
        previous_revenue = revenue
    return pd.DataFrame(rows)


def calculate_credit_metrics(data: dict[str, Any]) -> dict[str, Any]:
    """Calculate repayment and financial-risk metrics from verified inputs."""
    projection = project_cfads(data)
    first = projection.iloc[0] if not projection.empty else {}
    valid_dscr = projection["DSCR"].dropna() if not projection.empty else pd.Series(dtype=float)
    dscr = float(first["DSCR"]) if first is not None and pd.notna(first.get("DSCR")) else None
    min_dscr = float(valid_dscr.min()) if len(valid_dscr) else None

    revenue = optional_num(data, "revenue")
    ebitda = (revenue * num(data, "ebitda_margin_pct") / 100.0) if revenue is not None else None
    cash = optional_num(data, "cash_balance")
    existing_debt = optional_num(data, "existing_debt")
    proposed_loan = optional_num(data, "proposed_loan")
    net_debt = (existing_debt + (proposed_loan or 0.0) - cash) if existing_debt is not None and cash is not None else None
    current_ratio = div(optional_num(data, "current_assets"), optional_num(data, "current_liabilities"))
    quick_numerator = None
    if cash is not None and optional_num(data, "receivables") is not None:
        quick_numerator = cash + optional_num(data, "receivables")
    quick_ratio = div(quick_numerator, optional_num(data, "current_liabilities"))
    # A negative / zero EBITDA denominator makes net-debt/EBITDA non-interpretable.
    net_debt_ebitda = div(net_debt, ebitda) if ebitda is not None and ebitda > 0 else None

    interest_first = float(first.get("Interest", 0.0)) if not projection.empty else 0.0
    depreciation = optional_num(data, "depreciation")
    ebit = (ebitda - depreciation) if ebitda is not None and depreciation is not None else optional_num(data, "ebit")
    interest_cover = div(ebit, interest_first) if interest_first > 0 else None
    dso = div((optional_num(data, "receivables") * 365.0) if optional_num(data, "receivables") is not None and revenue is not None else None, revenue)
    cogs = optional_num(data, "cogs")
    cogs_magnitude = abs(cogs) if cogs is not None else None
    dio = div((optional_num(data, "inventory") * 365.0) if optional_num(data, "inventory") is not None and cogs_magnitude is not None else None, cogs_magnitude)
    dpo = div((optional_num(data, "payables") * 365.0) if optional_num(data, "payables") is not None and cogs_magnitude is not None else None, cogs_magnitude)
    ccc = (dio + dso - dpo) if None not in (dio, dso, dpo) else None
    cfads = float(first.get("CFADS", 0.0)) if not projection.empty else None
    debt_service = float(first.get("Debt service", 0.0)) if not projection.empty else None
    min_dscr_hurdle = num(data, "minimum_dscr", 1.25)
    target_dscr = max(min_dscr_hurdle, num(data, "target_dscr", 1.50))
    return {
        "projection": projection, "dscr": dscr, "minimum_projected_dscr": min_dscr,
        "cfads": cfads, "debt_service": debt_service, "net_debt": net_debt,
        "net_debt_ebitda": net_debt_ebitda, "current_ratio": current_ratio,
        "quick_ratio": quick_ratio, "interest_coverage": interest_cover,
        "dso": dso, "dio": dio, "dpo": dpo, "ccc": ccc,
        "minimum_dscr": min_dscr_hurdle, "target_dscr": target_dscr,
    }


def calculate_crri(metrics: dict[str, Any]) -> dict[str, Any]:
    """Preliminary transparent scorecard. Missing components are excluded, coverage shown."""
    components: list[tuple[str, float | None, float]] = []
    dscr = metrics.get("dscr")
    min_dscr = metrics.get("minimum_dscr", 1.25)
    target = metrics.get("target_dscr", 1.50)
    dscr_score = None if dscr is None else (0 if dscr < 0.8 else 25 if dscr < 1 else 50 if dscr < min_dscr else 75 if dscr < target else 100)
    leverage = metrics.get("net_debt_ebitda")
    lev_score = None if leverage is None else (100 if leverage <= 1 else 80 if leverage <= 2 else 60 if leverage <= 3 else 40 if leverage <= 4 else 20 if leverage <= 5 else 0)
    liquidity = metrics.get("current_ratio")
    liq_score = None if liquidity is None else (100 if liquidity >= 2 else 80 if liquidity >= 1.5 else 60 if liquidity >= 1.2 else 40 if liquidity >= 1 else 20)
    coverage = metrics.get("interest_coverage")
    cov_score = None if coverage is None else (100 if coverage >= 4 else 80 if coverage >= 3 else 60 if coverage >= 2 else 40 if coverage >= 1.5 else 0)
    stress_dscr = metrics.get("stress_dscr")
    stress_score = None if stress_dscr is None else (100 if stress_dscr >= target else 70 if stress_dscr >= min_dscr else 40 if stress_dscr >= 1 else 0)
    components = [("DSCR", dscr_score, 40), ("Net leverage", lev_score, 20), ("Liquidity", liq_score, 15), ("Interest coverage", cov_score, 15), ("Stress DSCR", stress_score, 10)]
    observed = [(score, weight) for _, score, weight in components if score is not None]
    coverage_pct = sum(weight for _, weight in observed)
    score = sum(score * weight for score, weight in observed) / coverage_pct if coverage_pct else None
    return {"score": score, "coverage_pct": coverage_pct, "components": components}


def preliminary_flags(data: dict[str, Any], metrics: dict[str, Any]) -> list[dict[str, str]]:
    flags: list[dict[str, str]] = []
    dscr, hurdle = metrics.get("dscr"), metrics.get("minimum_dscr", 1.25)
    if dscr is None:
        flags.append({"severity": "High", "signal": "DSCR not available", "detail": "Required CFADS, existing debt service or proposed facility inputs are missing."})
    elif dscr < 1:
        flags.append({"severity": "High", "signal": "Cash flow does not cover debt service", "detail": f"Base-case DSCR is {dscr:.2f}x, below 1.00x."})
    elif dscr < hurdle:
        flags.append({"severity": "High", "signal": "DSCR below configured minimum", "detail": f"Base-case DSCR {dscr:.2f}x is below the configured lender threshold {hurdle:.2f}x."})
    elif dscr < metrics.get("target_dscr", 1.5):
        flags.append({"severity": "Medium", "signal": "DSCR below target", "detail": f"Base-case DSCR {dscr:.2f}x is below configured target {metrics.get('target_dscr', 1.5):.2f}x."})
    else:
        flags.append({"severity": "Low", "signal": "Base-case DSCR meets target", "detail": "Verify all source inputs and review downside performance before making a credit recommendation."})
    lev = metrics.get("net_debt_ebitda")
    if lev is not None and lev > 4:
        flags.append({"severity": "High", "signal": "Elevated net leverage", "detail": f"Net debt / EBITDA is {lev:.2f}x; compare against sector norms and lender policy."})
    elif lev is not None and lev > 3:
        flags.append({"severity": "Medium", "signal": "Moderate-to-high net leverage", "detail": f"Net debt / EBITDA is {lev:.2f}x."})
    current = metrics.get("current_ratio")
    if current is not None and current < 1:
        flags.append({"severity": "High", "signal": "Current liabilities exceed current assets", "detail": f"Current ratio is {current:.2f}x."})
    elif current is not None and current < 1.2:
        flags.append({"severity": "Medium", "signal": "Tight current liquidity", "detail": f"Current ratio is {current:.2f}x."})
    stress = metrics.get("stress_dscr")
    if stress is not None and stress < hurdle:
        flags.append({"severity": "High", "signal": "Stress case breaches DSCR threshold", "detail": f"Stressed DSCR is {stress:.2f}x, below {hurdle:.2f}x."})
    return flags


def altman_z_public_manufacturing(data: dict[str, Any]) -> float | None:
    """Classic Altman Z formula for publicly traded manufacturing companies.

    Do not use for financial institutions, private firms, or where inputs are
    incomplete. This is an indicative distress-screening model, not a PD model.
    """
    assets = optional_num(data, "total_assets")
    liabilities = optional_num(data, "total_liabilities")
    current_assets = optional_num(data, "current_assets")
    current_liabilities = optional_num(data, "current_liabilities")
    retained = optional_num(data, "retained_earnings")
    ebit = optional_num(data, "ebit")
    sales = optional_num(data, "revenue")
    market_cap = optional_num(data, "market_cap")
    if any(v is None for v in [assets, liabilities, current_assets, current_liabilities, retained, ebit, sales, market_cap]):
        return None
    if assets <= 0 or liabilities <= 0:
        return None
    working_capital = current_assets - current_liabilities
    return (1.2 * working_capital / assets + 1.4 * retained / assets +
            3.3 * ebit / assets + 0.6 * market_cap / liabilities +
            1.0 * sales / assets)

