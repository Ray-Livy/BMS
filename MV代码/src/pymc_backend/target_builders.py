"""Explicit physical and unconstrained targets for later sampler integration."""
from .likelihoods import terms
from .parameter_transforms import transformed


def physical_target(model,theta,data,priors=None):
    return terms(model,theta,data,priors)


def unconstrained_target(model,z,data,priors=None):
    theta,log_jacobian=transformed(model,z,data,priors)
    target=physical_target(model,theta,data,priors)
    return theta,target.log_target+log_jacobian,log_jacobian


def pymc_model(model,data,priors=None):
    """Single Flat variable in z, with exactly one explicit transform Jacobian."""
    import pymc as pm
    from src.priors import names
    from .tensor_ops import f64

    labels=names(model)
    with pm.Model() as instance:
        z=pm.Flat("z",shape=len(labels),dtype="float64")
        theta, log_p, _ = unconstrained_target(model, z, data, priors)
        for i,label in enumerate(labels):
            pm.Deterministic(label,theta[i])
        if model == "MINV":
            pm.Deterministic("tf", f64(data.t_min) + f64(data.y0) / theta[0])
        pm.Potential("log_target",log_p)
    return instance

