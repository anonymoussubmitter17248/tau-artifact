from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class RingPlan:
    name: str
    frac_bits: int | None = None
    total_bits: int | None = None
    truncation_mode: str | None = None
    description: str = ""


DEFAULT_RING_PLAN = "default"
F12_RING52_PLAN = "f12_ring52"
F12_RING36_PLAN = "f12_ring36"
F10_RING48_PLAN = "f10_ring48"
F10_RING32_PLAN = "f10_ring32"
F10_RING30_PLAN = "f10_ring30"

RING_PLANS: dict[str, RingPlan] = {
    DEFAULT_RING_PLAN: RingPlan(
        name=DEFAULT_RING_PLAN,
        description="Use the benchmark case's existing fixed-point and ring parameters.",
    ),
    F12_RING52_PLAN: RingPlan(
        name=F12_RING52_PLAN,
        frac_bits=12,
        total_bits=52,
        truncation_mode="local",
        description="Experimental reduced-ring local-truncation mode with f=12 and ring=52.",
    ),
    F12_RING36_PLAN: RingPlan(
        name=F12_RING36_PLAN,
        frac_bits=12,
        total_bits=36,
        truncation_mode="local",
        description="Experimental reduced-ring local-truncation mode with f=12 and ring=36.",
    ),
    F10_RING48_PLAN: RingPlan(
        name=F10_RING48_PLAN,
        frac_bits=10,
        total_bits=48,
        truncation_mode="local",
        description="Experimental local-truncation mode with f=10 and ring=48 for models whose residual/nonlinear path does not fit smaller rings.",
    ),
    F10_RING32_PLAN: RingPlan(
        name=F10_RING32_PLAN,
        frac_bits=10,
        total_bits=32,
        truncation_mode="local",
        description="Experimental reduced-ring local-truncation mode with f=10 and ring=32.",
    ),
    F10_RING30_PLAN: RingPlan(
        name=F10_RING30_PLAN,
        frac_bits=10,
        total_bits=30,
        truncation_mode="local",
        description="Experimental reduced-ring local-truncation mode with f=10 and ring=30.",
    ),
}

RING_PLAN_CHOICES: tuple[str, ...] = tuple(RING_PLANS)


def apply_ring_plan_to_args(args: object) -> RingPlan:
    plan_name = str(getattr(args, "ring_plan", DEFAULT_RING_PLAN) or DEFAULT_RING_PLAN)
    try:
        plan = RING_PLANS[plan_name]
    except KeyError as exc:
        raise ValueError(f"unknown ring plan: {plan_name}") from exc
    if plan.name == DEFAULT_RING_PLAN:
        return plan
    if plan.truncation_mode is not None:
        current_mode = str(getattr(args, "truncation_mode", ""))
        if current_mode != str(plan.truncation_mode):
            raise ValueError(f"ring plan {plan.name!r} requires truncation_mode={plan.truncation_mode!r}")
    if plan.name in {F12_RING52_PLAN, F12_RING36_PLAN, F10_RING48_PLAN, F10_RING32_PLAN, F10_RING30_PLAN}:
        defer_ln = os.environ.get("ACTFUNCTION_LAYERNORM_DEFER_INNER_FINAL_TRUNC", "").strip().lower()
        if defer_ln in {"1", "true", "yes", "on"}:
            raise ValueError(f"ring plan {plan.name!r} is incompatible with deferred inner LayerNorm final truncation")
    if plan.frac_bits is not None:
        setattr(args, "frac_bits", int(plan.frac_bits))
    if plan.total_bits is not None:
        setattr(args, "total_bits", int(plan.total_bits))
    setattr(args, "ring_plan", plan.name)
    return plan
