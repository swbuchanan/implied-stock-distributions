"""End-to-end recovery of a known density, and the identities the fit obeys.

The strongest check available here: price a chain from Black's formula at a
known volatility, run the whole pipeline on it, and compare the recovered
risk-neutral density with the analytic lognormal.

The constraint set also implies two exact identities, which hold whatever
the data are and are therefore checked on every fit:

    integral f_Q = g'(x_upper) - g'(0) = 1
    E_Q[S_T]     = F (g(0) - g(x_upper)) = F
"""

import numpy as np
import pytest
from scipy.interpolate import BSpline

from implied_stock_distributions.errors import ChainQualityError
from implied_stock_distributions.fitting import (
    build_call_spline_program,
    constraint_bounds,
    construct_risk_neutral_distribution_from_spline,
    fit_shape_constrained_call_spline,
    pricing_error_scale,
    select_call_equivalent_quotes,
)
from implied_stock_distributions.forwards import estimate_forward_and_rate
from implied_stock_distributions.smoothing import create_density_from_chain

from .synthetic import lognormal_cdf, lognormal_density, synthetic_chain


def _fit(chain, **kwargs):
    estimates, _ = estimate_forward_and_rate(chain)
    return fit_shape_constrained_call_spline(
        chain,
        forward=estimates["forward"],
        risk_free_rate=estimates["risk_free_rate"],
        **kwargs,
    )


def test_recovers_the_lognormal_density():
    chain, truth = synthetic_chain(strike_step=50.0)
    distribution = construct_risk_neutral_distribution_from_spline(
        _fit(chain, roughness_penalty=10.0)
    )

    grid = distribution["strike_grid"]
    exact = lognormal_density(
        grid, truth["forward"], truth["volatility"], truth["time_to_expiry"]
    )

    traded = (grid > 0.62 * truth["forward"]) & (grid < 1.3 * truth["forward"])
    l1_error = np.trapezoid(
        np.abs(distribution["density"][traded] - exact[traded]), grid[traded]
    )
    assert l1_error < 0.05


def test_recovers_the_lognormal_cdf():
    chain, truth = synthetic_chain(strike_step=50.0)
    distribution = construct_risk_neutral_distribution_from_spline(
        _fit(chain, roughness_penalty=10.0)
    )

    grid = distribution["strike_grid"]
    exact = lognormal_cdf(
        grid, truth["forward"], truth["volatility"], truth["time_to_expiry"]
    )
    assert np.max(np.abs(distribution["cdf"] - exact)) < 0.02


def test_mass_is_one_and_mean_is_the_forward():
    """Both follow from the boundary conditions, not from renormalising."""
    chain, truth = synthetic_chain(strike_step=50.0, noise=0.4, seed=7)
    fit = _fit(chain, roughness_penalty=100.0)
    distribution = construct_risk_neutral_distribution_from_spline(fit)

    assert distribution["mass"] == pytest.approx(1.0, abs=1e-4)
    assert distribution["mean"] == pytest.approx(fit["forward"], rel=1e-4)
    assert distribution["cdf_start"] == pytest.approx(0.0, abs=1e-6)
    assert distribution["cdf_end"] == pytest.approx(1.0, abs=1e-6)


def test_density_is_never_negative():
    """The point of the constraints: no arbitrage even with noisy quotes."""
    chain, _ = synthetic_chain(strike_step=25.0, noise=0.8, skew=-0.35, seed=13)
    fit = _fit(chain, roughness_penalty=100.0)
    distribution = construct_risk_neutral_distribution_from_spline(fit)

    assert distribution["minimum_density"] > -1e-8


def test_call_curve_is_decreasing_and_convex():
    chain, _ = synthetic_chain(strike_step=25.0, noise=0.8, seed=17)
    fit = _fit(chain, roughness_penalty=100.0)

    grid = np.linspace(0.0, fit["x_upper"], 4000)
    first = fit["spline"].derivative(1)(grid)
    second = fit["spline"].derivative(2)(grid)

    # Curvature is constrained at the breakpoints and is linear between
    # them, so non-negativity everywhere follows -- up to whatever slack
    # the solver leaves, which is measured against the size of the density
    # rather than against zero.
    assert np.all(first <= 1e-6)
    assert np.all(first >= -1 - 1e-6)
    assert np.all(second >= -1e-4 * second.max())


def test_a_larger_penalty_gives_a_smoother_fit():
    chain, _ = synthetic_chain(strike_step=25.0, noise=1.0, seed=23)

    rough = _fit(chain, roughness_penalty=1.0)
    smooth = _fit(chain, roughness_penalty=1e4)

    def curvature(fit):
        grid = np.linspace(0.0, fit["x_upper"], 2000)
        return float(np.trapezoid(fit["spline"].derivative(2)(grid) ** 2, grid))

    assert curvature(smooth) < curvature(rough)
    assert (
        smooth["quotes"]["standardized_residual"].abs().mean()
        > rough["quotes"]["standardized_residual"].abs().mean()
    )


def test_extrapolated_mass_is_reported():
    """A chain with a narrow strike range must admit how much it invented."""
    narrow, _ = synthetic_chain(
        strike_step=25.0, lower_moneyness=0.90, upper_moneyness=1.10
    )
    wide, _ = synthetic_chain(
        strike_step=25.0, lower_moneyness=0.50, upper_moneyness=1.50
    )

    narrow_fit = _fit(narrow, roughness_penalty=100.0)
    wide_fit = _fit(wide, roughness_penalty=100.0)

    assert narrow_fit["extrapolated_mass"] > wide_fit["extrapolated_mass"]
    assert narrow_fit["extrapolated_mass"] > 0.01


def test_constraint_bounds_describe_the_same_program():
    chain, _ = synthetic_chain(strike_step=100.0)
    estimates, _ = estimate_forward_and_rate(chain)

    quotes = select_call_equivalent_quotes(
        chain, estimates["forward"], estimates["discount_factor"]
    )
    x = quotes["strike_price"].to_numpy(float) / estimates["forward"]
    y = quotes["call_equivalent_price"].to_numpy(float) / (
        estimates["discount_factor"] * estimates["forward"]
    )

    program = build_call_spline_program(x, y, np.full_like(y, 1e-4), 2.5)
    matrix, lower, upper = constraint_bounds(program)

    # Four boundary equalities, then convexity at every breakpoint.
    assert matrix.shape[0] == 4 + len(program["breakpoints"])
    assert np.all(lower <= upper)
    assert int(np.sum(lower == upper)) == 6
    np.testing.assert_array_equal(lower[:4], [1.0, 0.0, -1.0, 0.0])
    np.testing.assert_array_equal(lower[4:], 0.0)
    np.testing.assert_array_equal(upper[[4, -1]], 0.0)
    assert np.all(np.isinf(upper[5:-1]))


def test_the_minimal_constraint_set_implies_the_dropped_bounds():
    """A convex curve pinned at both ends needs nothing else.

    The value bounds ``max(1 - x, 0) <= g <= 1`` and the slope bounds
    ``-1 <= g' <= 0`` used to be imposed at every breakpoint. They follow
    from convexity and the four boundary conditions, so adding them back
    must not change the fit, and the fit without them must satisfy them.
    """
    import cvxpy as cp

    chain, _ = synthetic_chain(strike_step=25.0)
    fit = _fit(chain, roughness_penalty=10.0)
    breakpoints = fit["breakpoints"]

    values = fit["spline"](breakpoints)
    slopes = fit["spline"].derivative(1)(breakpoints)
    tolerance = 1e-7
    assert np.all(values >= np.maximum(1.0 - breakpoints, 0.0) - tolerance)
    assert np.all(values <= 1.0 + tolerance)
    assert np.all(slopes >= -1.0 - tolerance)
    assert np.all(slopes <= tolerance)

    # The same program with the redundant rows added back.
    estimates, _ = estimate_forward_and_rate(chain)
    forward = estimates["forward"]
    discount = estimates["discount_factor"]
    quotes = fit["quotes"]
    x = quotes["strike_price"].to_numpy(float) / forward
    y = quotes["call_equivalent_price"].to_numpy(float) / (discount * forward)
    scale = pricing_error_scale(quotes["spread"].to_numpy(float), forward, discount)
    program = build_call_spline_program(x, y, scale, fit["x_upper"])

    matrix, lower, upper = constraint_bounds(program)
    c = cp.Variable(program["n_coefficients"])
    objective = cp.Minimize(
        cp.sum_squares(cp.multiply(1 / scale, program["basis_matrix"] @ c - y))
        + 10.0 * cp.quad_form(c, cp.psd_wrap(program["roughness_matrix"]))
    )
    full_constraints = [
        matrix[np.isfinite(lower)] @ c >= lower[np.isfinite(lower)],
        matrix[np.isfinite(upper)] @ c <= upper[np.isfinite(upper)],
        program["value_basis"] @ c >= np.maximum(1.0 - breakpoints, 0.0),
        program["value_basis"] @ c <= 1.0,
        program["first_basis"] @ c >= -1.0,
        program["first_basis"] @ c <= 0.0,
    ]
    cp.Problem(objective, full_constraints).solve(solver=cp.CLARABEL)

    dense = np.linspace(0.0, fit["x_upper"], 2000)
    full_curve = BSpline(program["knots"], c.value, 3, extrapolate=False)(dense)
    np.testing.assert_allclose(fit["spline"](dense), full_curve, atol=1e-7)


def test_duplicate_strikes_are_rejected():
    """Two settlement conventions merged into one chain must not fit quietly."""
    import pandas as pd

    chain, _ = synthetic_chain(strike_step=50.0)
    estimates, _ = estimate_forward_and_rate(chain)

    # An out-of-the-money call, so it survives quote selection.
    duplicated = chain.loc[
        chain["put_call"].eq("call")
        & chain["strike_price"].gt(estimates["forward"])
    ].head(1).copy()
    duplicated["mid_price"] *= 1.02

    contaminated = pd.concat([chain, duplicated], ignore_index=True)

    with pytest.raises(ChainQualityError):
        select_call_equivalent_quotes(
            contaminated, estimates["forward"], estimates["discount_factor"]
        )


def test_iv_baseline_also_recovers_the_lognormal():
    """The baseline must be a fair one: right answer on clean data."""
    chain, truth = synthetic_chain(strike_step=25.0)
    estimates, _ = estimate_forward_and_rate(chain)

    result = create_density_from_chain(
        chain,
        forward=estimates["forward"],
        risk_free_rate=estimates["risk_free_rate"],
    )

    grid = result["strike_grid"]
    exact = lognormal_density(
        grid, truth["forward"], truth["volatility"], truth["time_to_expiry"]
    )
    traded = (grid > 0.62 * truth["forward"]) & (grid < 1.3 * truth["forward"])

    assert np.trapezoid(
        np.abs(result["density"][traded] - exact[traded]), grid[traded]
    ) < 0.05
    assert result["iv_of_strike"](truth["forward"]) == pytest.approx(
        truth["volatility"], abs=1e-3
    )


def test_iv_baseline_uses_both_wings():
    """It must see the same strikes as the constrained fit, not calls only."""
    chain, _ = synthetic_chain(strike_step=25.0)
    estimates, _ = estimate_forward_and_rate(chain)

    result = create_density_from_chain(
        chain,
        forward=estimates["forward"],
        risk_free_rate=estimates["risk_free_rate"],
    )

    strikes = result["observed_strikes"]
    assert strikes.min() < 0.75 * estimates["forward"]
    assert strikes.max() > 1.15 * estimates["forward"]


def _legacy_bounds(program):
    """Independent reconstruction of the full pre-simplification matrix."""
    x = program["breakpoints"]
    n = len(x)
    matrix = np.vstack([
        program[f"{name}_basis"] for name in ("value", "first", "second")
    ])
    lower = np.r_[np.maximum(1 - x, 0), -np.ones(n), np.zeros(n)]
    upper = np.r_[np.ones(n), np.zeros(n), np.full(n, np.inf)]
    upper[n - 1] = 0
    upper[n] = -1
    lower[2 * n - 1] = 0
    upper[[2 * n, -1]] = 0
    return matrix, lower, upper


def _add_tick_puts(quotes, forward, discount):
    import pandas as pd

    first = 25 * np.ceil(0.30 * forward / 25)
    strikes = np.arange(first, quotes.strike_price.min(), 25)
    puts = pd.DataFrame({
        "strike_price": strikes,
        "put_call": "put",
        "bid_price": 0.05,
        "ask_price": 0.10,
        "spread": 0.05,
        "call_equivalent_price": 0.075 + discount * (forward - strikes),
    })
    return pd.concat([puts, quotes], ignore_index=True)


@pytest.mark.parametrize("penalty", [10, 1000])
@pytest.mark.parametrize("stressed", [False, True])
def test_full_matrix_price_and_tail_moment_agreement(monkeypatch, penalty, stressed):
    import pandas as pd

    from implied_stock_distributions import fitting
    from implied_stock_distributions.evaluation import common_strike_grid
    from implied_stock_distributions.synthetic import SyntheticMarket, build_chain
    from implied_stock_distributions.validation import risk_neutral_skewness

    chain, _ = build_chain(
        pd.Timestamp("2018-01-17"), pd.Timestamp("2018-02-16"), 30,
        2700, 0.15, SyntheticMarket(), np.random.default_rng(42),
    )
    estimates, _ = estimate_forward_and_rate(chain)
    forward, discount = estimates["forward"], estimates["discount_factor"]
    quotes = select_call_equivalent_quotes(chain, forward, discount)
    if stressed:
        quotes = _add_tick_puts(quotes, forward, discount)

    def solve():
        fit = _fit(chain, quotes=quotes, roughness_penalty=penalty)
        assert np.max(np.abs(fit["spline"].derivative(2)([0, fit["x_upper"]]))) < 1e-6
        grid = common_strike_grid(forward, extra_points=fit["breakpoints"] * forward)
        dist = construct_risk_neutral_distribution_from_spline(fit, strike_grid=grid)
        skew = risk_neutral_skewness(dist["strike_grid"], dist["density"])
        return dist["call_prices"] / (discount * forward), skew

    prices, skew = solve()
    monkeypatch.setattr(fitting, "constraint_bounds", _legacy_bounds)
    old_prices, old_skew = solve()
    np.testing.assert_allclose(prices, old_prices, atol=1e-8, rtol=0)
    assert skew == pytest.approx(old_skew, abs=0.01)


def test_backend_failure_is_a_labelled_chain_failure(monkeypatch):
    import cvxpy as cp

    from implied_stock_distributions.errors import SolverError, failure_reason

    def fail(*args, **kwargs):
        raise cp.error.SolverError("backend failed")

    monkeypatch.setattr(cp.Problem, "solve", fail)
    chain, _ = synthetic_chain(strike_step=50)
    with pytest.raises(SolverError) as exc:
        _fit(chain, roughness_penalty=10)
    assert isinstance(exc.value.__cause__, cp.error.SolverError)
    assert failure_reason(exc.value) == "solver_failure"


@pytest.mark.parametrize("index", [0, 2, -3, 10])
def test_bad_raw_solution_is_rejected_before_clipping(monkeypatch, index):
    from implied_stock_distributions import fitting
    from implied_stock_distributions.errors import SolverError

    solve = fitting._solve_with_cvxpy

    def corrupt(program, penalty):
        coefficients, _, objective = solve(program, penalty)
        coefficients[index] += 0.001
        return coefficients, "optimal_inaccurate", objective

    monkeypatch.setattr(fitting, "_solve_with_cvxpy", corrupt)
    chain, _ = synthetic_chain(strike_step=50)
    with pytest.raises(SolverError, match="Unverified"):
        _fit(chain, roughness_penalty=10)
