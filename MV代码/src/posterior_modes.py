"""Shared marginal mode-omission check for independent posterior runs."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


def marginal_modes(draws, pooled):
    """Flag a well-separated pooled marginal basin missing from any ensemble."""
    result = []
    for dim, values in enumerate(pooled.T):
        lo, hi = np.quantile(values,[.001,.999])
        if not hi > lo:
            continue
        hist, edges = np.histogram(values,bins=48,range=(lo,hi))
        smooth = gaussian_filter1d(hist.astype(float),1.)
        peaks = find_peaks(np.r_[0.,smooth,0.],prominence=.10*smooth.max())[0]-1
        splits = [a+int(np.argmin(smooth[a:b+1])) for a,b in zip(peaks[:-1],peaks[1:])
                  if np.min(smooth[a:b+1]) <= .40*min(smooth[a],smooth[b])]
        if not splits:
            continue
        boundaries = [-np.inf,*[edges[k+1] for k in splits],np.inf]
        masses = [[float(np.mean((a <= part[:,dim]) & (part[:,dim] < b))) for part in draws]
                  for a,b in zip(boundaries[:-1],boundaries[1:])]
        # Equal weighting of the independent runs avoids masking a short run.
        unresolved = any(np.mean(row)>=.05 and min(row)<.01 for row in masses)
        result.append(dict(parameter_index=dim, boundaries=boundaries, masses_by_basin=masses,
                           omission_flag=bool(unresolved)))
    return result



