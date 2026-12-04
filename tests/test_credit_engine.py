from src.credit_engine import (
    calculate_credit_metrics,
    calculate_crri,
    debt_schedule,
    project_cfads,
    altman_z_public_manufacturing,
)


def sample_assumptions():
    # Pure unit-test fixture; it is not loaded by the application as a borrower profile.
    return {
        "revenue": 100.0,
        "ebitda_margin_pct": 20.0,
        "depreciation": 5.0,
        "tax_rate_pct": 25.0,
        "maintenance_capex": 5.0,
        "change_in_nwc": 2.0,
        "other_mandatory_cash_outflow": 0.0,
        "existing_debt": 40.0,
        "existing_annual_principal": 4.0,
        "existing_interest_rate_pct": 10.0,
        "proposed_loan": 20.0,
        "proposed_interest_rate_pct": 10.0,
        "tenor_years": 4,
        "repayment_method": "Equal principal",
        "revenue_growth_pct": 0.0,
        "minimum_dscr": 1.25,
        "target_dscr": 1.50,
        "cash_balance": 5.0,
        "current_assets": 30.0,
        "current_liabilities": 20.0,
        "receivables": 10.0,
        "inventory": 8.0,
        "payables": 7.0,
        "cogs": 60.0,
        "total_assets": 80.0,
        "total_liabilities": 45.0,
        "retained_earnings": 12.0,
        "ebit": 15.0,
        "market_cap": 90.0,
    }


def test_debt_schedule_equal_principal():
    data = sample_assumptions()
    schedule = debt_schedule(data)
    assert len(schedule) == 4
    assert round(schedule.iloc[0]["Total principal"], 6) == 9.0
    assert round(schedule.iloc[0]["Total interest"], 6) == 6.0
    assert round(schedule.iloc[0]["Total debt service"], 6) == 15.0


def test_cfads_and_dscr_are_deterministic():
    data = sample_assumptions()
    projection = project_cfads(data)
    # EBITDA 20 - cash taxes ((EBIT 15 - interest 6) * 25%) 2.25
    # - maintenance capex 5 - change in NWC 2 = CFADS 10.75.
    assert round(projection.iloc[0]["CFADS"], 6) == 10.75
    assert round(projection.iloc[0]["Debt service"], 6) == 15.0
    assert round(projection.iloc[0]["DSCR"], 6) == round(10.75 / 15.0, 6)


def test_stress_scenario_reduces_dscr():
    data = sample_assumptions()
    base = project_cfads(data).iloc[0]["DSCR"]
    stress = project_cfads(data, revenue_shock_pct=15, margin_shock_pp=3, rate_shock_pp=2, dso_shock_days=30).iloc[0]["DSCR"]
    assert stress < base


def test_credit_metrics_do_not_create_missing_liquidity_ratios():
    data = sample_assumptions()
    data["current_assets"] = None
    data["current_liabilities"] = None
    metrics = calculate_credit_metrics(data)
    assert metrics["current_ratio"] is None
    assert metrics["quick_ratio"] is None


def test_crri_reports_coverage():
    result = calculate_crri({"dscr": 1.5, "minimum_dscr": 1.25, "target_dscr": 1.5})
    assert result["score"] == 100
    assert result["coverage_pct"] == 40


def test_altman_requires_complete_inputs():
    assert altman_z_public_manufacturing({"total_assets": 100}) is None
    result = altman_z_public_manufacturing(sample_assumptions())
    assert result is not None


def test_bullet_schedule_has_principal_at_maturity():
    data = sample_assumptions()
    data["repayment_method"] = "Bullet (principal at maturity)"
    schedule = debt_schedule(data)
    assert schedule.iloc[0]["New loan principal"] == 0
    assert schedule.iloc[-1]["New loan principal"] == 20


def test_negative_ebitda_is_not_floored_in_cfads_projection():
    data = sample_assumptions()
    data["ebitda_margin_pct"] = -5.0
    result = project_cfads(data)
    assert result.iloc[0]["EBITDA"] < 0
    assert result.iloc[0]["CFADS"] < 0


def test_negative_operating_nwc_can_release_cash_when_revenue_grows():
    data = sample_assumptions()
    data["operating_nwc"] = -10.0
    data["change_in_nwc"] = 0.0
    data["revenue_growth_pct"] = 10.0
    result = project_cfads(data)
    assert result.iloc[1]["Change in NWC (cash absorbed +)"] < 0


def test_net_debt_to_ebitda_is_not_scored_when_ebitda_is_negative():
    data = sample_assumptions()
    data["ebitda_margin_pct"] = -5.0
    metrics = calculate_credit_metrics(data)
    assert metrics["net_debt_ebitda"] is None
