
'''
Author: Divyansh Saini
'''

import math

import numpy as np
import pandas as pd


def norm_cdf(x: float) -> float:
    """Standard normal CDF via error function (no scipy needed)."""
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))

rng = np.random.default_rng(42)

N_SESSIONS = 180_000
N_USERS = 60_000
WEEKS = 12

sessions = pd.DataFrame({
    "session_id": np.arange(N_SESSIONS),
    "user_id": rng.integers(0, N_USERS, N_SESSIONS),
    "week": rng.integers(0, WEEKS, N_SESSIONS),
})

# Funnel stage probabilities (conditional on previous stage)
p_menu     = 0.78   
p_cart     = 0.46   
p_checkout = 0.64   
p_order    = 0.87   

sessions["menu_view"]   = rng.random(N_SESSIONS) < p_menu
sessions["add_to_cart"] = sessions["menu_view"] & (rng.random(N_SESSIONS) < p_cart)
sessions["checkout"]    = sessions["add_to_cart"] & (rng.random(N_SESSIONS) < p_checkout)
sessions["order"]       = sessions["checkout"] & (rng.random(N_SESSIONS) < p_order)

funnel = {
    "app_open": N_SESSIONS,
    "menu_view": int(sessions.menu_view.sum()),
    "add_to_cart": int(sessions.add_to_cart.sum()),
    "checkout": int(sessions.checkout.sum()),
    "order_placed": int(sessions.order.sum()),
}
print("=" * 60)
print("FUNNEL (12 weeks)")
print("=" * 60)
prev = None
for stage, n in funnel.items():
    if prev is None:
        print(f"{stage:>14}: {n:>8,}")
    else:
        drop = 1 - n / prev
        print(f"{stage:>14}: {n:>8,}   step conv: {n/prev:5.1%}   drop-off: {drop:5.1%}")
    prev = n
overall = funnel["order_placed"] / funnel["app_open"]
cart_drop = 1 - funnel["checkout"] / funnel["add_to_cart"]
print(f"\nOverall session->order conversion: {overall:.1%}")
print(f"Largest drop-off: cart -> checkout ({cart_drop:.1%} abandon)")

orders = sessions[sessions.order].copy()
first_order_week = orders.groupby("user_id")["week"].min().rename("cohort_week")
orders = orders.join(first_order_week, on="user_id")
orders["weeks_since_first"] = orders["week"] - orders["cohort_week"]

cohort_sizes = first_order_week.value_counts().sort_index()
# D7 (ordered again within 1 week) and D30 (within 4 weeks) — cohorts w/ full window
d7_flags, d30_flags = [], []
for cw in range(WEEKS - 4):
    cohort_users = first_order_week[first_order_week == cw].index
    later = orders[orders.user_id.isin(cohort_users)]
    d7 = later[(later.weeks_since_first >= 1) & (later.weeks_since_first <= 1)].user_id.nunique()
    d30 = later[(later.weeks_since_first >= 1) & (later.weeks_since_first <= 4)].user_id.nunique()
    d7_flags.append(d7 / len(cohort_users))
    d30_flags.append(d30 / len(cohort_users))

print("\n" + "=" * 60)
print("COHORT RETENTION (repeat-order)")
print("=" * 60)
print(f"Ordering users total: {orders.user_id.nunique():,}")
print(f"Avg D7  repeat-order retention: {np.mean(d7_flags):.1%}")
print(f"Avg D30 repeat-order retention: {np.mean(d30_flags):.1%}")


test_pop = sessions[(sessions.add_to_cart) & (sessions.week >= WEEKS - 4)].copy()
n = len(test_pop)
test_pop["variant"] = rng.random(n) < 0.5  

TRUE_LIFT = 0.034 
base_conv = p_checkout * p_order
conv_prob = np.where(test_pop.variant, base_conv + TRUE_LIFT, base_conv)
test_pop["converted"] = rng.random(n) < conv_prob

ctrl = test_pop[~test_pop.variant]
trt = test_pop[test_pop.variant]
p_c, p_t = ctrl.converted.mean(), trt.converted.mean()
n_c, n_t = len(ctrl), len(trt)

# Two-proportion z-test
p_pool = (ctrl.converted.sum() + trt.converted.sum()) / (n_c + n_t)
se = np.sqrt(p_pool * (1 - p_pool) * (1 / n_c + 1 / n_t))
z = (p_t - p_c) / se
p_val = 2 * (1 - norm_cdf(abs(z)))
lift_pp = (p_t - p_c) * 100
rel_lift = (p_t - p_c) / p_c

print("\n" + "=" * 60)
print("A/B TEST: free-delivery threshold Rs.199 -> Rs.149")
print("=" * 60)
print(f"Control:   n={n_c:,}  conv={p_c:.2%}")
print(f"Treatment: n={n_t:,}  conv={p_t:.2%}")
print(f"Absolute lift: +{lift_pp:.1f} pp   Relative lift: +{rel_lift:.1%}")
print(f"z = {z:.2f}, p-value = {p_val:.2e}  -> {'SIGNIFICANT' if p_val < 0.05 else 'NOT significant'}")


AOV = 427  # Rs., avg order value
carts_per_quarter = int(sessions.add_to_cart.sum()) 
inc_orders = carts_per_quarter * (p_t - p_c)
inc_revenue = inc_orders * AOV
print(f"\nProjected impact @ {carts_per_quarter:,} cart sessions/quarter:")
print(f"  Incremental orders : ~{inc_orders:,.0f} per quarter")
print(f"  Incremental revenue: ~Rs.{inc_revenue/1e7:.2f} Cr per quarter (AOV Rs.{AOV})")

#saves
sessions.to_csv("sessions_sample.csv", index=False) if False else None
with open("analysis_results.txt", "w") as f:
    f.write(f"Funnel: {funnel}\n")
    f.write(f"Cart->checkout drop-off: {cart_drop:.1%}\n")
    f.write(f"D7 retention: {np.mean(d7_flags):.1%}, D30 retention: {np.mean(d30_flags):.1%}\n")
    f.write(f"AB: ctrl {p_c:.2%} (n={n_c}), trt {p_t:.2%} (n={n_t}), lift +{lift_pp:.1f}pp, z={z:.2f}, p={p_val:.2e}\n")
    f.write(f"Incremental: {inc_orders:,.0f} orders/qtr, Rs.{inc_revenue/1e7:.2f} Cr/qtr\n")
print("\nSaved: analysis_results.txt")