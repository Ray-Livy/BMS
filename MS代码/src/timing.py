"""Aggregate model compute intervals independently of reporting and QMC."""

from src.priors import MODELS


def union_seconds(intervals):
    end=None
    nanoseconds=0
    for left,right in sorted(intervals):
        if right<left:
            raise ValueError("Invalid timing interval")
        nanoseconds+=max(0,right-(left if end is None else max(left,end)))
        end=right if end is None else max(end,right)
    return nanoseconds/1e9


FIELDS=("worker_pids","initialization_likelihood_seconds","warmup_compute_seconds","production_compute_seconds",
        "checkpoint_io_seconds","posterior_sampling_active_seconds","active_intervals_ns",
        "posterior_export_seconds","diagnostics_seconds")


def case_timing(runs, qmc, qmc_seconds, resume):
    models={m:{key:runs[m].get(key) for key in FIELDS} for m in MODELS}
    intervals=[window for row in models.values() for window in row["active_intervals_ns"] or ()]
    start=min((a for a,_ in intervals),default=None)
    end=max((b for _,b in intervals),default=None)
    wall=0. if start is None else (end-start)/1e9
    active=union_seconds(intervals)
    def total(name):
        return sum(row[name] or 0. for row in models.values())
    return dict(models=models,resumed=resume,mcmc_sampling_start_ns=start,mcmc_sampling_end_ns=end,
                five_model_mcmc_parallel_wall_seconds=wall,
                five_model_mcmc_active_parallel_wall_seconds=active,
                sum_model_mcmc_active_seconds=total("posterior_sampling_active_seconds"),
                case_calculation_seconds=active,
                mcmc_checkpoint_io_seconds=total("checkpoint_io_seconds"),
                posterior_export_seconds=total("posterior_export_seconds"),
                mcmc_diagnostics_seconds=total("diagnostics_seconds"), qmc_seconds=qmc_seconds,
                qmc_models={row["model"]:{key:row.get(key) for key in (
                    "worker_pid","seconds","power","total_parameter_points","started_ns","ended_ns")} for row in qmc},
                mcmc_wall_definition="first to last compute interval, including gaps between workers",
                active_parallel_definition="union of initialization likelihood, warmup and production compute intervals")
