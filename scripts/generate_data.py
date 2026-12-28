"""Generate a SYNTHETIC, imbalanced credit-risk dataset (30,000 rows, ~7% default).

Not real customer data. Run: python scripts/generate_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(42)
N = 30_000


def main():
    age = rng.integers(21, 70, N)
    income = np.round(np.exp(rng.normal(10.9, 0.55, N)), -2)
    employment_years = np.clip(rng.normal((age - 21) * 0.45, 3, N), 0, 40).round(1)
    loan_amount = np.round(income * rng.uniform(0.1, 1.1, N), -2)
    credit_history_years = np.clip(rng.normal((age - 18) * 0.5, 3, N), 0.5, 45).round(1)
    late_payments = rng.poisson(np.clip(1.6 - credit_history_years * 0.04, 0.2, None))
    utilization = np.clip(rng.beta(2, 3.2, N), 0, 1).round(3)
    open_accounts = rng.integers(1, 16, N)
    home = rng.choice(["rent", "own", "mortgage"], N, p=[0.42, 0.18, 0.40])
    purpose = rng.choice(["debt_consolidation", "home_improvement", "education", "medical", "small_business", "other"],
                         N, p=[0.32, 0.16, 0.12, 0.12, 0.14, 0.14])
    df = pd.DataFrame(dict(age=age, annual_income=income, employment_years=employment_years,
                           loan_amount=loan_amount, credit_history_years=credit_history_years,
                           late_payments_2y=late_payments, credit_utilization=utilization,
                           open_accounts=open_accounts, home_ownership=home, loan_purpose=purpose))
    df["loan_to_income"] = (df.loan_amount / df.annual_income).round(3)

    z = (-5.3
         + 2.2 * df.loan_to_income
         + 0.55 * df.late_payments_2y
         + 1.8 * df.credit_utilization
         - 0.035 * df.credit_history_years
         - 0.03 * df.employment_years
         + 0.45 * (df.home_ownership == "rent")
         + 0.5 * (df.loan_purpose == "small_business")
         + 0.35 * (df.loan_purpose == "medical")
         + 0.35 * np.sin(df.age / 8.0) * (df.loan_to_income > 0.6)     # mild non-linearity
         + rng.normal(0, 0.3, N))                                       # label noise (lower = easier task)
    SHARPNESS = 2.2   # design parameter: higher = more separable classes (easier benchmark)
    lo, hi = -5.0, 5.0            # calibrate intercept so prevalence is ~7%
    for _ in range(50):
        mid = (lo + hi) / 2
        if (1 / (1 + np.exp(-SHARPNESS * (z + mid)))).mean() < 0.07:
            lo = mid
        else:
            hi = mid
    p = 1 / (1 + np.exp(-SHARPNESS * (z + mid)))
    df["default"] = (rng.random(N) < p).astype(int)
    out = ROOT / "data" / "raw" / "credit_risk.csv"
    df.to_csv(out, index=False)
    print(f"wrote {len(df)} rows, default rate {df['default'].mean():.3%} -> {out}")


if __name__ == "__main__":
    main()
