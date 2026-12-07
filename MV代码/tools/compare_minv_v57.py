"""Reproduce the V5.6/V5.7 MINV evidence and posterior comparison."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CASES = ("Abbotsford", "卧龙寺滑坡")


def sample(root, output, draws, chains):
    """Load exactly one source tree in this process, including spawned PyMC workers."""
    sys.path.insert(0, str(root))
    import numpy as np
    from src.case_data import load_cases
    from src.configuration import read_config
    from src.io_utils import write_json
    from src.priors import names
    from src.pymc_backend.smc import run_smc_target
    from src.pymc_backend.smc_settings import VALID

    settings = read_config(root / "config" / "production.yaml")
    priors = settings["priors"]
    priors["shared"]["tf"]["lower"] = "t_last"
    cfg = dict(settings["smc_sampling"], draws=draws, chains=chains, cores=1)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "settings.json", dict(source=str(root), priors=priors, smc_sampling=cfg))
    for case in CASES:
        workbook = ROOT / "examples" / "Other" / f"{case}_最终加速阶段.xlsx"
        (_, data, audit, _), = load_cases([workbook], priors=priors)
        folder = output / case
        receipt = run_smc_target("MINV", "anchor", folder, cfg, data, priors, list(range(1, len(data.t))))
        if receipt["status"] not in VALID:
            raise RuntimeError(receipt["error"])
        with np.load(folder / "particles.npz") as archive:
            q_or_tf = archive["physical"][..., 0].ravel()
        if names("MINV")[0] == "tf":
            tf = q_or_tf
            q = data.y0 / (tf - data.t_min)
        else:
            q = q_or_tf
            tf = data.t_min + data.y0 / q
        levels = [.005, .025, .5, .975, .99, .995]
        write_json(folder / "posterior_summary.json", dict(
            workbook_sha256=audit["sha256"], quantile_levels=levels,
            q=np.quantile(q, levels).tolist(), tf=np.quantile(tf, levels).tolist(),
            tail_probability=float(np.mean(tf > data.t_last + 450))))
        print(f"{case}: {receipt['logZ']:.8f}, {receipt['seconds']:.2f}s", flush=True)


def integrate_case(data, priors, output, case):
    """Integrate sigma on log scale, then integrate one physical slope coordinate."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.integrate import quad
    from scipy.optimize import brentq
    from scipy.special import logsumexp, roots_legendre
    from src.priors import minv_q_bounds, sigma_e_bounds, tf_bounds

    t0, last, y0 = data.t_min, data.t_last, data.y0
    tf_lo, tf_hi = tf_bounds(data, priors)
    q_lo, q_hi = minv_q_bounds(data, priors)
    sigma_lo, sigma_hi = sigma_e_bounds(data, priors)
    x, residual = data.t[1:] - t0, data.y[1:] - y0
    ls = -np.dot(x, residual) / np.dot(x, x)
    levels = np.array([.005, .025, .5, .975, .99, .995])

    def marginal(order):
        nodes, weights = roots_legendre(order)
        log_lo, log_hi = np.log([sigma_lo, sigma_hi])
        half_width = (log_hi - log_lo) / 2
        log_sigma = (log_lo + log_hi) / 2 + half_width * nodes
        sigma = np.exp(log_sigma)
        const = (np.log(weights * half_width / (sigma_hi - sigma_lo))
                 + (1 - len(x)) * log_sigma - len(x) * np.log(2 * np.pi) / 2)

        def log_likelihood(q):
            squared = np.sum((residual + np.asarray(q)[..., None] * x)**2, axis=-1)
            return logsumexp(const - squared[..., None] / (2 * sigma**2), axis=-1)

        return log_likelihood

    likelihood = marginal(192)
    check = marginal(96)
    center = float(np.clip(ls, q_lo, q_hi))
    shift = float(likelihood(center))
    const_q = 1 / (q_hi - q_lo)
    const_tf = y0 / (tf_hi - tf_lo)
    modes = {"v56": lambda q: const_tf / q**2,
             "v57": lambda q: const_q + np.zeros_like(q)}
    q_tail = y0 / (last + 450 - t0)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    colors = {"v56": "#a15a2c", "v57": "#0b6070"}
    q_grid, tf_grid = np.linspace(q_lo, q_hi, 1800), np.linspace(tf_lo, tf_hi, 1800)
    result = dict(t0=t0, t_last=last, y0=y0, T=last-t0, tf_bounds=[tf_lo, tf_hi],
                  q_bounds=[q_lo, q_hi], least_squares_q=float(ls),
                  least_squares_tf=float(t0 + y0 / ls) if ls > 0 else None,
                  quantile_levels=levels.tolist(), reference={})
    for version, prior_q in modes.items():
        def integral(a, b, loglike=likelihood):
            points = [center] if a < center < b else None
            return quad(lambda q: float(np.exp(loglike(q) - shift) * prior_q(q)), a, b,
                        points=points, epsabs=1e-13, epsrel=2e-10)[0]

        z = integral(q_lo, q_hi)
        check_z = integral(q_lo, q_hi, loglike=check)
        if not np.isclose(z, check_z, rtol=1e-7, atol=0):
            raise ValueError(f"{case}: sigma quadrature did not converge")
        q_tf = y0 / (tf_grid - t0)
        jacobian = y0 / (tf_grid - t0)**2
        alternate_z = quad(lambda tf: float(np.exp(likelihood(y0 / (tf - t0)) - shift)
                                * prior_q(y0 / (tf - t0)) * y0 / (tf - t0)**2),
                           tf_lo, tf_hi, points=[t0 + y0 / center],
                           epsabs=1e-13, epsrel=2e-10)[0]
        if not np.isclose(z, alternate_z, rtol=1e-7, atol=0):
            raise ValueError(f"{case}: q and tf evidence disagree")
        q_quantile = lambda prob: brentq(lambda q: integral(q_lo, q) / z - prob, q_lo, q_hi,
                                        xtol=1e-14)
        sampled_q_quantiles = [q_quantile(prob) for prob in levels]
        tf_quantiles = [t0 + y0 / q_quantile(1 - prob) for prob in levels]
        prior_tf_quantiles = (tf_lo + levels * (tf_hi - tf_lo) if version == "v56"
                              else t0 + y0 / (q_hi - levels * (q_hi - q_lo)))
        result["reference"][version] = dict(
            logZ=float(np.log(z) + shift), tf_coordinate_logZ=float(np.log(alternate_z) + shift),
            q=sampled_q_quantiles, tf=tf_quantiles, prior_tf=prior_tf_quantiles.tolist(),
            tail_probability=integral(q_lo, q_tail) / z)
        label = "V5.6 uniform tf" if version == "v56" else "V5.7 uniform q"
        style = dict(label=label, color=colors[version])
        axes[0, 0].plot(q_grid, prior_q(q_grid), **style)
        axes[0, 1].plot(tf_grid, prior_q(q_tf) * jacobian, **style)
        axes[1, 0].plot(q_grid, np.exp(likelihood(q_grid) - shift) * prior_q(q_grid) / z, **style)
        axes[1, 1].plot(tf_grid, np.exp(likelihood(q_tf) - shift) * prior_q(q_tf) * jacobian / z, **style)
    for axis, title, xlabel in zip(axes.flat, ("Prior", "Prior", "Posterior", "Posterior"),
                                   ("q (1/mm)", "tf (Excel Time, d)", "q (1/mm)", "tf (Excel Time, d)")):
        axis.set(xlabel=xlabel, ylabel=f"{title} density")
        axis.grid(alpha=.2)
    axes[0, 0].legend()
    for axis in axes[:, 1]:
        axis.set_yscale("log")
        axis.set_ylabel(f"{axis.get_ylabel()} (log scale)")
        axis.axvline(last + 450, color="grey", linestyle=":")
    axes[1, 1].text(.98, .96, "Dotted line: t_last + 450", ha="right", va="top",
                    transform=axes[1, 1].transAxes)
    fig.suptitle(f"{'Wolongsi' if case == CASES[1] else case} · MINV")
    fig.savefig(output / f"{case}_MINV_distributions.png", dpi=180)
    plt.close(fig)
    return result


def compare(args):
    sys.path.insert(0, str(ROOT))
    from src.case_data import load_cases
    from src.configuration import read_config
    from src.io_utils import read, write_json

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    priors = read_config()["priors"]
    results = {}
    for case in CASES:
        (_, data, _, _), = load_cases([ROOT / "examples" / "Other" / f"{case}_最终加速阶段.xlsx"], priors=priors)
        results[case] = integrate_case(data, priors, output, case)
    write_json(output / "quadrature.json", results)
    for version, tree in (("v56", args.baseline.resolve()), ("v57", ROOT)):
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--sample-source", str(tree),
                        "--output", str(output / version), "--draws", str(args.draws),
                        "--chains", str(args.chains)], cwd=tree, check=True)
    for case, result in results.items():
        result["smc"] = {}
        for version in ("v56", "v57"):
            folder = output / version / case
            result["smc"][version] = dict(posterior=read(folder / "posterior_summary.json"),
                                          **read(folder / "target.json"))
    write_json(output / "comparison.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--sample-source", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=512)
    parser.add_argument("--chains", type=int, default=4)
    args = parser.parse_args()
    if args.sample_source:
        sample(args.sample_source, args.output, args.draws, args.chains)
    else:
        if args.baseline is None:
            parser.error("--baseline must point to an unmodified V5.6 source tree")
        compare(args)

