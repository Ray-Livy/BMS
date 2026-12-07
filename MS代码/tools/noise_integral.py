"""Normalized noise integral for independent evidence validation."""
import numpy as np
from scipy.special import gammainc, gammaincc, gammaln


def loguniform_sigma_log_integral_ss(ss,n,lo,hi):
    k=n/2
    s=np.asarray(ss,dtype=float)/2
    small,large=s/hi**2,s/lo**2
    mass=np.where(small<k,gammainc(k,large)-gammainc(k,small),
                  gammaincc(k,small)-gammaincc(k,large))
    with np.errstate(divide="ignore",invalid="ignore"):
        const=-n/2*np.log(2*np.pi)-np.log(np.log(hi/lo))
        value=const+gammaln(k)-k*np.log(s)+np.log(mass)-np.log(2.)
        at_zero=const-n*np.log(lo)+np.log1p(-(lo/hi)**n)-np.log(n)
    return np.where(large<1e-12,at_zero,np.where(np.isfinite(value),value,-np.inf))


def loguniform_sigma_log_integral(residual,lo,hi):
    return loguniform_sigma_log_integral_ss(np.sum(residual**2,axis=1),residual.shape[1],lo,hi)
