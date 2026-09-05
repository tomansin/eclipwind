"""
fit.py
-------------
Análisis del mejor modelo a partir de una grilla de chi².
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

from .binary import Binary
from .lc import LC


def _fit_gauss_profile(unique_vals, chi2_profile, best_val, clip_factor=5.0):
    """Fit chi²(p) = c + a·exp((p-mu)²/(2·sigma²)) using only points near the minimum.

    clip_factor: keep points with chi² < chi2_min + clip_factor*(chi2_max - chi2_min).
    """
    def model(x, a, mu, sigma, c):
        return c + a * np.exp(0.5 * ((x - mu) / sigma) ** 2)

    chi2_min = chi2_profile.min()
    chi2_range = chi2_profile.max() - chi2_min
    cutoff = chi2_min + clip_factor * chi2_range if chi2_range > 0 else np.inf
    mask = chi2_profile <= cutoff
    xfit, yfit = unique_vals[mask], chi2_profile[mask]

    if len(xfit) < 4:
        xfit, yfit = unique_vals, chi2_profile  # fallback: use all

    span = xfit[-1] - xfit[0]
    p0 = [
        max(yfit.max() - chi2_min, 1e-10),  # a
        best_val,                             # mu
        span / 4,                             # sigma
        chi2_min,                             # c
    ]
    bounds = ([0, unique_vals[0], 1e-12, 0], [np.inf, unique_vals[-1], np.inf, np.inf])
    try:
        popt, _ = curve_fit(model, xfit, yfit, p0=p0, bounds=bounds, maxfev=5000)
        return model, popt
    except RuntimeError:
        return None, None


def _load_result(result):
    if isinstance(result, (str, bytes)):
        data = np.load(result, allow_pickle=True)
        return {
            "params":      data["params"],
            "chi2":        data["chi2"],
            "param_names": list(data["param_names"]),
            "phases":      data["phases"],
            "phase":       data["phase"],
            "mag":         data["mag"],
            "mag_err":     data["mag_err"],
            "b_params":    data["b_params"].item(),
            "lc_params":   data["lc_params"].item(),
            "w_params":    data["w_params"].item(),
            "wO_params":   data["wO_params"].item(),
        }
    return result


def best_fit(result):
    """
    Encuentra el mejor modelo y reporta diagnósticos de chi².

    Parameters
    ----------
    result : dict or str
        Salida de ``compute_grid`` o ruta a un archivo ``.npz``.

    Returns
    -------
    dict
        ``best`` (dict param→valor), ``chi2_best``, ``chi2_red``,
        ``delta_chi2``, ``threshold``, ``N_data``, ``N_params``.
    """
    r = _load_result(result)
    params_arr  = r["params"]
    chi2_arr    = r["chi2"]
    param_names = r["param_names"]
    N_data      = len(r["phase"])
    N_params    = len(param_names)

    if len(chi2_arr) == 0:
        raise ValueError(
            "La grilla no tiene modelos válidos (chi2 vacío). "
            "Revisá el log del script para ver qué errores ocurrieron."
        )
    idx_best   = np.argmin(chi2_arr)
    best       = dict(zip(param_names, params_arr[idx_best]))
    chi2_best  = float(chi2_arr[idx_best])
    chi2_red   = chi2_best / (N_data - N_params)
    delta_chi2 = max(1.0, chi2_red)
    threshold  = chi2_best + delta_chi2

    if chi2_red > 1.5:
        print(f"WARNING: chi2_red = {chi2_red:.2f} >> 1")
        print(f"  Factor de inflación: sqrt({chi2_red:.2f}) = {np.sqrt(chi2_red):.2f}")
        print("  Posibles causas: modelo incompleto, sistemáticos, o sigmas subestimados.")
    elif chi2_red < 0.5:
        print(f"WARNING: chi2_red = {chi2_red:.2f} << 1")
        print("  Posibles causas: errores sobreestimados o grilla muy gruesa.")
    else:
        print(f"chi2_red = {chi2_red:.3f}  (ajuste aceptable)")

    print(f"\nMejor modelo (delta_chi2 = {delta_chi2:.2f}):")
    for name, val in best.items():
        print(f"  {name} = {val:.4f}")

    return {
        "best":       best,
        "chi2_best":  chi2_best,
        "chi2_red":   chi2_red,
        "delta_chi2": delta_chi2,
        "threshold":  threshold,
        "N_data":     N_data,
        "N_params":   N_params,
    }


def uncertainties(result, fit=None):
    """
    Calcula incertezas de 1-sigma desde los perfiles de chi² marginados.

    Parameters
    ----------
    result : dict or str
        Salida de ``compute_grid`` o ruta a un archivo ``.npz``.
    fit : dict, optional
        Salida de ``best_fit``. Si no se provee, se calcula internamente.

    Returns
    -------
    dict
        ``{nombre: (valor, err_lo, err_hi)}`` para cada parámetro.
    """
    r = _load_result(result)
    if fit is None:
        fit = best_fit(r)

    params_arr  = r["params"]
    chi2_arr    = r["chi2"]
    param_names = r["param_names"]
    best        = fit["best"]
    threshold   = fit["threshold"]
    delta_chi2  = fit["delta_chi2"]

    errs = {}
    print(f"Incertezas (delta_chi2 = {delta_chi2:.2f}, 1-sigma):")
    for i, name in enumerate(param_names):
        vals         = params_arr[:, i]
        unique_vals  = np.unique(vals)
        chi2_profile = np.array([chi2_arr[vals == v].min() for v in unique_vals])

        model, popt = _fit_gauss_profile(unique_vals, chi2_profile, best[name])
        if model is not None and popt is not None:
            fine      = np.linspace(unique_vals[0], unique_vals[-1], 10000)
            chi2_fine = model(fine, *popt)
            above_fine = chi2_fine >= threshold
            lo_fine   = fine[~above_fine & (fine <= best[name])]
            hi_fine   = fine[~above_fine & (fine >= best[name])]
            lo_bound  = lo_fine.min() if len(lo_fine) > 0 else unique_vals[0]
            hi_bound  = hi_fine.max() if len(hi_fine) > 0 else unique_vals[-1]
        else:
            above    = chi2_profile >= threshold
            lo       = unique_vals[~above & (unique_vals <= best[name])]
            hi       = unique_vals[~above & (unique_vals >= best[name])]
            lo_bound = lo.min() if len(lo) > 0 else unique_vals[0]
            hi_bound = hi.max() if len(hi) > 0 else unique_vals[-1]

        err_lo = best[name] - lo_bound
        err_hi = hi_bound   - best[name]
        errs[name] = (best[name], err_lo, err_hi)
        print(f"  {name} = {best[name]:.4f}  -{err_lo:.4f} / +{err_hi:.4f}")

    return errs


def plot_profiles(result, fit=None, axes=None):
    """
    Grafica los perfiles de chi² marginados para cada parámetro libre.

    Parameters
    ----------
    result : dict or str
        Salida de ``compute_grid`` o ruta a un archivo ``.npz``.
    fit : dict, optional
        Salida de ``best_fit``. Si no se provee, se calcula internamente.
    axes : array-like of Axes, optional
        Ejes de matplotlib. Si no se provee, se crean nuevos.

    Returns
    -------
    matplotlib.figure.Figure
    """
    r = _load_result(result)
    if fit is None:
        fit = best_fit(r)

    params_arr  = r["params"]
    chi2_arr    = r["chi2"]
    param_names = r["param_names"]
    best        = fit["best"]
    chi2_best   = fit["chi2_best"]
    chi2_red    = fit["chi2_red"]
    delta_chi2  = fit["delta_chi2"]
    threshold   = fit["threshold"]
    N_params    = len(param_names)

    if axes is None:
        fig, axes = plt.subplots(1, N_params, figsize=(4 * N_params, 4))
        axes = np.atleast_1d(axes)
    else:
        fig = np.atleast_1d(axes)[0].get_figure()

    for i, (ax, name) in enumerate(zip(axes, param_names)):
        vals         = params_arr[:, i]
        unique_vals  = np.unique(vals)
        chi2_profile = np.array([chi2_arr[vals == v].min() for v in unique_vals])

        ax.plot(unique_vals, chi2_profile, 'o', ms=5, zorder=3)

        model, popt = _fit_gauss_profile(unique_vals, chi2_profile, best[name])
        fine = np.linspace(unique_vals[0], unique_vals[-1], 1000)
        if model is not None and popt is not None:
            chi2_fine  = model(fine, *popt)
            ax.plot(fine, chi2_fine, '-', lw=1.2, zorder=2)
            above_fine = chi2_fine >= threshold
            lo_fine    = fine[~above_fine & (fine <= best[name])]
            hi_fine    = fine[~above_fine & (fine >= best[name])]
            lo_bound   = lo_fine.min() if len(lo_fine) > 0 else unique_vals[0]
            hi_bound   = hi_fine.max() if len(hi_fine) > 0 else unique_vals[-1]
        else:
            above    = chi2_profile >= threshold
            lo       = unique_vals[~above & (unique_vals <= best[name])]
            hi       = unique_vals[~above & (unique_vals >= best[name])]
            lo_bound = lo.min() if len(lo) > 0 else unique_vals[0]
            hi_bound = hi.max() if len(hi) > 0 else unique_vals[-1]

        ax.axhline(chi2_best, color='green', lw=1, ls='--',
                   label=f'$\\chi^2_{{\\min}} = {chi2_best:.1f}$')
        ax.axhline(threshold, color='red', lw=1, ls='--',
                   label=f'$\\chi^2_{{\\min}} + {delta_chi2:.2f}$')
        ax.axvline(best[name], color='gray', lw=0.8, ls=':')
        ax.axvline(lo_bound, color='red', lw=0.8, ls=':')
        ax.axvline(hi_bound, color='red', lw=0.8, ls=':')

        ax.set_xlabel(name)
        ax.set_ylabel('$\\chi^2$' if i == 0 else '')
        ax.legend(fontsize=7)
        ax.set_title(f'{name} = {best[name]:.3f}', fontsize=9)

    fig.suptitle(
        f'Perfiles $\\chi^2$ marginados   ($\\chi^2_{{\\mathrm{{red}}}} = {chi2_red:.3f}$)',
        y=1.02,
    )
    plt.tight_layout()
    return fig


def plot_lc(result, fit=None):
    """
    Grafica la curva de luz del mejor modelo junto a los datos y residuos.

    ``b_params``, ``lc_params`` y parámetros de viento se leen automáticamente
    desde ``result``.

    Parameters
    ----------
    result : dict or str
        Salida de ``compute_grid`` o ruta a un archivo ``.npz``.
    fit : dict, optional
        Salida de ``best_fit``. Si no se provee, se calcula internamente.

    Returns
    -------
    matplotlib.figure.Figure
    """
    r = _load_result(result)
    if fit is None:
        fit = best_fit(r)

    phases    = r["phases"]
    Sphase    = r["phase"]
    Smag      = r["mag"]
    Smag_err  = r["mag_err"]
    b_params  = r["b_params"]
    lc_params = r["lc_params"]
    w_params  = r.get("w_params")
    wO_params = r.get("wO_params")
    best      = fit["best"]
    chi2_red  = fit["chi2_red"]

    b_over  = {k: v for k, v in best.items() if not k.startswith(("w:", "wO:"))}
    w_over  = {k[2:]: v for k, v in best.items() if k.startswith("w:")}
    wO_over = {k[3:]: v for k, v in best.items() if k.startswith("wO:")}
    bp_best  = {**b_params,  **b_over}
    wp_best  = ({**w_params,  **w_over}  if w_params  is not None else None)
    wOp_best = ({**wO_params, **wO_over} if wO_params is not None else None)

    b_best   = Binary(bp_best)
    mag_best = -2.5 * np.log10(
        LC(b_best, lc_params, phases=phases, w_params=wp_best, wO_params=wOp_best)
    )

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(8, 6),
        gridspec_kw={"height_ratios": [3, 1]},
        sharex=True,
    )
    ax1.errorbar(Sphase, Smag, yerr=Smag_err, fmt=".k", zorder=0, label="datos")
    ax1.plot(phases, mag_best, "r-", lw=1.5, label="mejor modelo")
    ax1.invert_yaxis()
    ax1.set_ylabel("magnitud")
    ax1.legend()

    residuos = Smag - np.interp(Sphase, phases, mag_best)
    ax2.errorbar(Sphase, residuos, yerr=Smag_err, fmt=".k")
    ax2.axhline(0, color="r", lw=1)
    ax2.set_ylabel("residuos")
    ax2.set_xlabel("fase")
    fig.suptitle(f"$\\chi^2_{{\\mathrm{{red}}}} = {chi2_red:.3f}$", y=1.01)
    plt.tight_layout()
    return fig
