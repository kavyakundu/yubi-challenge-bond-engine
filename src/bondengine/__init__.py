"""bondengine: a verifiable, explainable fixed-income pricing engine.

Layering (each layer depends only on the ones above it):

    conventions  -> daycount, calendars, schedules       (exact, rational)
    instruments  -> term sheets -> cash-flow programs    (exact, rational)
    compile      -> cash-flow program -> exp-sum kernel  (exact, rational)
    kernel       -> vectorised float64 evaluation        (fast path)
    certify      -> interval-arithmetic enclosures       (proof path)
    curve/risk   -> bootstrapping, adjoint sensitivities
    explain      -> Shapley P&L attribution
"""

__version__ = "1.0.0"
