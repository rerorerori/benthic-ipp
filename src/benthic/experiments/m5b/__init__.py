"""M5b calibration-aware IPP experiment package (imports M5 without modifying it)."""

from benthic.experiments.m5b.conditions import (
    CONDITIONS,
    M5B_ADAPTIVE_STRATEGIES,
    NZ_STRATEGIES,
    ConditionSpec,
    get_condition,
    make_m5b_model,
)
from benthic.experiments.m5b.runner import (
    M5bRunJob,
    build_m5b_jobs,
    execute_m5b_job,
    run_m5b_jobs_parallel,
)

__all__ = [
    "CONDITIONS",
    "M5B_ADAPTIVE_STRATEGIES",
    "NZ_STRATEGIES",
    "ConditionSpec",
    "M5bRunJob",
    "build_m5b_jobs",
    "execute_m5b_job",
    "get_condition",
    "make_m5b_model",
    "run_m5b_jobs_parallel",
]
