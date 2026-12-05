from __future__ import annotations

import os
from datetime import date

from hypothesis import HealthCheck, settings

from bondengine.instruments import bond_from_dict

# Derandomised: the same examples every run, so CI is reproducible; the
# evolutionary fuzzer (bondengine.fuzz) is where open-ended search happens.
settings.register_profile("ci", derandomize=True, max_examples=150, deadline=None, database=None,
                          suppress_health_check=[HealthCheck.too_slow])
settings.register_profile("thorough", derandomize=False, max_examples=2000, deadline=None, database=None,
                          suppress_health_check=[HealthCheck.too_slow])
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "ci"))


def make_bond(**kw):
    base = {"id": "T", "issue": date(2020, 1, 15), "maturity": date(2030, 1, 15), "coupon": "7.00",
            "frequency": 2, "daycount": "30/360"}
    base.update(kw)
    return bond_from_dict(base)
