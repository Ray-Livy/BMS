"""Inverse-velocity predictions in physical parameter order."""
import pytensor.tensor as pt

from src.priors import names
from .tensor_ops import f64, parameters


def predict(model,theta,data):
    theta=parameters(theta,len(names(model)))
    t=f64(data.t)
    p=[theta[...,i,None] for i in range(len(names(model)))]
    if model == "MINV":
        elapsed = f64(data.t - data.t_min)
        prediction = f64(data.y0) - p[0] * elapsed
        duration = data.t_last - data.t_min
        q_max = f64(data.y0 / duration)
        rounded = (elapsed <= f64(duration)) & (prediction <= f64(0.)) & (p[0] < q_max)
        return pt.switch(rounded, (q_max - p[0]) * f64(duration), prediction)
    tf=p[-2]
    dt=tf-t
    t0=f64(data.t_min)
    if model=="INV":
        exponent=p[1]-f64(1.)
        # INV accepts tf=t_last. Its zero prediction is exact at that boundary.
        zero=pt.eq(dt,f64(0.))
        value=pt.exp((pt.log(p[0])+pt.log(exponent)+pt.log(pt.switch(zero,f64(1.),dt)))/exponent)
        return pt.switch(zero,f64(0.),value)
    if model=="SINV":
        return p[0]*dt
    if model=="KINV":
        return p[0]*(dt/t0)*(t/t0)
    if model=="OINV":
        from .oinv_stable import prediction_tensor
        return prediction_tensor(theta,data)
    raise ValueError(f"Unknown model {model}")

