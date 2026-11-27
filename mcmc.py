"""
mcmc.py
-------
Ajuste de curvas de luz por MCMC usando emcee.

Reemplaza el enfoque de grillas de chi² con un muestreo bayesiano
de la distribución posterior de los parámetros.

Referencias
-----------
Foreman-Mackey et al. (2013)   emcee, muestreador de ensemble afín invariante
                                (la implementación actual es emcee v3,
                                Foreman-Mackey et al. 2018).
Good & Weare (2010)             StretchMove, una de las propuestas por defecto.
ter Braak & Dragulescu (2008)   DEMove, la otra propuesta por defecto.
Foreman-Mackey (2016)           corner, usado en los corner plots.
Sharma (2017)                  Revisión de los métodos MCMC bayesianos en
                                astronomía.
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import emcee
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline

from .binary import Binary
from .lc import LC
from .roche import Roche
from .utils import route_params

# ── Funciones de log-probabilidad ────────────────────────────────────────────


def _log_prior(theta, param_names, priors, bounds):
    """Log-prior gaussiano con bounds opcionales."""
    for i, name in enumerate(param_names):
        lo, hi = _get_bound(bounds, name)
        if theta[i] < lo or theta[i] > hi:
            return -np.inf
    logp = 0.0
    for i, name in enumerate(param_names):
        mu, sigma = priors[name]
        logp += -0.5 * ((theta[i] - mu) / sigma) ** 2
    return logp


def _strip_jitter(param_names, theta=None):
    """
    Quita el parámetro ``"jitter"`` de ``param_names`` (y de ``theta``).

    ``jitter`` no es un parámetro físico del modelo (``Binary``/``LC``),
    solo se usa en el likelihood. Filtrarlo evita pasarlo a
    ``route_params`` / ``Binary`` por descuido.

    Parameters
    ----------
    param_names : list of str
    theta : array_like, optional
        Vector de valores en el mismo orden que ``param_names``.

    Returns
    -------
    (names_clean, theta_clean)
        Copias sin ``"jitter"``. Si ``theta is None``, devuelve
        ``(names_clean, None)``.
    """
    if "jitter" not in param_names:
        return param_names, theta
    mask = np.array([n != "jitter" for n in param_names])
    names_clean = [n for n in param_names if n != "jitter"]
    theta_clean = theta[mask] if theta is not None else None
    return names_clean, theta_clean


def _get_bound(bounds, name):
    """
    Devuelve ``(lo, hi)`` normalizado para ``name`` en ``bounds``.

    Acepta ``None`` en cualquiera de los extremos y lo convierte a
    ``±inf``. Si ``name`` no está en ``bounds``, devuelve ``(-inf, inf)``.
    """
    lo, hi = bounds.get(name, (None, None))
    lo = -np.inf if lo is None else lo
    hi = np.inf if hi is None else hi
    return lo, hi


def _mu_from_ratio(musum, muratio):
    """
    Convierte suma y razón de llenado a los factores de llenado.

    ``musum = mu1 + mu2`` y ``muratio = mu2/mu1``, de modo que
    ``mu1 = musum/(1 + muratio)`` y ``mu2 = musum*muratio/(1 + muratio)``.

    Parameters
    ----------
    musum : float
        Suma de los factores de llenado, ``mu1 + mu2``.
    muratio : float
        Razón de llenado, ``mu2/mu1``.

    Returns
    -------
    (mu1, mu2)
        Factores de llenado de la primaria y la secundaria.

    Raises
    ------
    ValueError
        Si ``muratio <= -1`` o si algún factor de llenado queda fuera del
        rango físico ``0 < mu <= 1``.
    """
    if muratio <= -1.0:
        raise ValueError(f"muratio debe ser > -1; se dio {muratio}")
    mu1 = musum / (1.0 + muratio)
    mu2 = musum * muratio / (1.0 + muratio)
    if not (0.0 < mu1 <= 1.0) or not (0.0 < mu2 <= 1.0):
        raise ValueError(
            f"Factores de llenado fuera de rango físico (0, 1]: "
            f"mu1={mu1:.6g}, mu2={mu2:.6g} (musum={musum:.6g}, "
            f"muratio={muratio:.6g})"
        )
    return mu1, mu2


def _expand_params(param_names, theta, b_params, w_params, wO_params):
    """
    Ruta los parámetros muestreados al modelo, resolviendo la
    reparametrización de los factores de llenado.

    Si aparecen ``"musum"`` o ``"muratio"``, se combinan para obtener
    ``mu1`` y ``mu2`` (los nombres derivados se reemplazan por estos en
    el vector que llega al modelo). Si el usuario muestrea ``"mu1"`` o
    ``"mu2"`` directamente, se usan tal cual.

    En ambos casos se valida que los factores de llenado queden en el
    rango físico ``0 < mu <= 1``; si no, se lanza ``ValueError``.

    Parameters
    ----------
    param_names : list of str
        Nombres de los parámetros muestreados, en orden.
    theta : array_like
        Valores de esos parámetros.
    b_params, w_params, wO_params : dict
        Parámetros base, con los valores fijos.

    Returns
    -------
    (bp, wp, wOp)
        Dicionarios de parámetros para ``Binary`` / ``LC``.

    Raises
    ------
    ValueError
        Si algún par ``musum``/``muratio`` es inválido o inconsistente.
    """
    names = list(param_names)
    values = np.asarray(theta, dtype=float)

    if "musum" in names or "muratio" in names:
        sampled = dict(zip(names, values))

        musum = sampled.get("musum")
        if musum is None:
            musum = b_params.get("musum")
        if musum is None:
            musum = b_params["mu1"] + b_params["mu2"]

        muratio = sampled.get("muratio")
        if muratio is None:
            muratio = b_params.get("muratio")
        if muratio is None:
            if b_params["mu1"] == 0:
                raise ValueError(
                    "No se puede deducir ``muratio`` de ``mu1 = 0``; "
                    "fijá ``muratio`` en ``b_params`` o muestrealo."
                )
            muratio = b_params["mu2"] / b_params["mu1"]

        mu1, mu2 = _mu_from_ratio(musum, muratio)

        # Reemplazar los nombres derivados por mu1/mu2 en el orden original
        keep = [n for n in names if n not in ("musum", "muratio")]
        keep_vals = [sampled[n] for n in keep]
        insert_at = min(
            (i for i, n in enumerate(names) if n in ("musum", "muratio")),
            default=len(keep),
        )
        keep.insert(insert_at, "mu1")
        keep.insert(insert_at + 1, "mu2")
        keep_vals = np.array(
            [mu1 if n == "mu1" else mu2 if n == "mu2" else sampled[n] for n in keep],
            dtype=float,
        )
        names, values = keep, keep_vals

    return route_params(names, values, b_params, w_params, wO_params)


def _critical_radii(b_params):
    """
    Radios polares de los lóbulos críticos, en unidades de ``a``.

    Dependen solo del parámetro ``q`` (y del tamaño de grilla ``N``), no
    del factor de llenado, así que se calculan una sola vez.

    Parameters
    ----------
    b_params : dict
        Parámetros base del binario (se usan ``q``, ``N1`` y ``N2``).

    Returns
    -------
    (Rp_cr1, Rp_cr2)
        Radios polares críticos de primaria y secundaria, adimensionales.
    """
    q = b_params["q"]
    rp1 = Roche(q, 1.0, 1, b_params["N1"]).Rp_cr
    rp2 = Roche(1.0 / q, 1.0, 1, b_params["N2"]).Rp_cr
    return rp1, rp2


def _fixed_mu(b_params):
    """
    Factores de llenado fijos tomados de ``b_params``.

    Admite que ``b_params`` los defina directamente (``mu1``, ``mu2``) o
    mediante la reparametrización (``musum``, ``muratio``).

    Returns
    -------
    (mu1, mu2) : (float or None, float or None)
        ``(None, None)`` si ``b_params`` no define los factores.
    """
    if "mu1" in b_params and "mu2" in b_params:
        return float(b_params["mu1"]), float(b_params["mu2"])
    if "musum" in b_params and "muratio" in b_params:
        return _mu_from_ratio(b_params["musum"], b_params["muratio"])
    return None, None


def _derived_samples(result, flat, b_params):
    """
    Calcula los parámetros derivados del posterior, muestra a muestra.

    Resuelve ``mu1``/``mu2`` desde la reparametrización
    ``(musum, muratio)`` o los toma directo si se muestrearon, y devuelve
    además los radios polares de Roche ``Rp1`` y ``Rp2``.

    Si sólo uno de los dos factores fue muestreado, el otro se toma fijo de
    ``b_params`` y se repite en todas las muestras (con incerteza nula).

    Parameters
    ----------
    result : dict
        Resultado de ``run_mcmc`` (ya cargado).
    flat : ndarray
        Muestras aplanadas post-burn-in, ``(nsamples, ndim)``.
    b_params : dict
        Parámetros base del binario.

    Returns
    -------
    dict
        ``{"mu1": ndarray, "mu2": ndarray, "Rp1": ndarray, "Rp2": ndarray}``
        con un valor por muestra. ``Rp1`` y ``Rp2`` son adimensionales
        (unidades de ``a``).
    """
    param_names = [str(n) for n in result["param_names"]]
    values = dict(zip(param_names, np.asarray(flat, dtype=float).T))

    if "musum" in values or "muratio" in values:
        musum = values.get("musum")
        muratio = values.get("muratio")
        if musum is None or muratio is None:
            raise ValueError(
                "Para reportar mu1/mu2 hacen falta ambos: 'musum' y 'muratio'."
            )
        mu1 = musum / (1.0 + muratio)
        mu2 = musum * muratio / (1.0 + muratio)
    else:
        nsamples = np.asarray(flat).shape[0]
        fixed_mu1, fixed_mu2 = _fixed_mu(b_params)

        def _factor(key):
            """Factor de llenado muestreado, o fijo en ``b_params``."""
            if key in values:
                return np.asarray(values[key], dtype=float)
            fixed = fixed_mu1 if key == "mu1" else fixed_mu2
            if fixed is None:
                raise ValueError(
                    f"Falta '{key}' en la cadena y no está fijado en b_params; "
                    "no se pueden derivar los factores de llenado."
                )
            # Factor fijo: se repite en todas las muestras
            return np.full(nsamples, fixed)

        mu1 = _factor("mu1")
        mu2 = _factor("mu2")

    rp_cr1, rp_cr2 = _critical_radii(b_params)

    return {
        "mu1": mu1,
        "mu2": mu2,
        "Rp1": rp_cr1 * mu1,
        "Rp2": rp_cr2 * mu2,
    }


def _log_likelihood(
    theta,
    param_names,
    b_params,
    lc_params,
    phases,
    obs_phase,
    obs_mag,
    obs_mag_err,
    w_params,
    wO_params,
):
    """Log-likelihood gaussiano con jitter aditivo opcional.

    Incluye el término de normalización ``-Σ ln(σ_total)`` que es esencial
    cuando ``jitter`` es un parámetro libre: sin él, la verosimilitud es
    monótonamente creciente en ``jitter`` y el posterior queda dominado
    por el prior. Se omite la constante ``-0.5·N·ln(2π)`` porque no depende
    de parámetros.
    """
    jitter = 0.0
    if "jitter" in param_names:
        jitter = theta[param_names.index("jitter")]

    names_clean, theta_clean = _strip_jitter(param_names, theta)

    bp, wp, wOp = _expand_params(
        names_clean, theta_clean, b_params, w_params, wO_params
    )

    # Los factores de llenado tienen que estar en el rango físico (0, 1].
    # Si no, la muestra se rechaza, en lugar de dejar que el resolvedor de
    # la superficie de Roche falle al convergir.
    for key in ("mu1", "mu2"):
        mu = bp.get(key)
        if mu is not None and not (0.0 < mu <= 1.0):
            raise ValueError(
                f"Factor de llenado fuera de rango físico (0, 1]: {key}={mu:.6g}"
            )

    b = Binary(bp)
    model_flux = LC(b, lc_params, phases=phases, w_params=wp, wO_params=wOp)
    model_mag = -2.5 * np.log10(model_flux)
    # La curva modelo es suave pero con gradientes fuertes en los eclipses.
    # La interpolación cúbica converge mucho más rápido que la lineal con el
    # número de fases (ver ``make_phase_grid`` / ``verify_phase_grid.py``).
    if len(phases) >= 8 and np.all(np.diff(phases) > 0):
        model_interp = CubicSpline(phases, model_mag)(obs_phase)
    else:
        model_interp = np.interp(obs_phase, phases, model_mag)
    sigma_total = np.sqrt(obs_mag_err**2 + jitter**2)
    chi2 = np.sum(((obs_mag - model_interp) / sigma_total) ** 2)
    log_norm = np.sum(np.log(sigma_total))
    return -0.5 * chi2 - log_norm


def _log_posterior(
    theta,
    param_names,
    priors,
    bounds,
    b_params,
    lc_params,
    phases,
    obs_phase,
    obs_mag,
    obs_mag_err,
    w_params,
    wO_params,
):
    """Log-posterior = log-prior + log-likelihood."""
    logp = _log_prior(theta, param_names, priors, bounds)
    if not np.isfinite(logp):
        return -np.inf
    try:
        logl = _log_likelihood(
            theta,
            param_names,
            b_params,
            lc_params,
            phases,
            obs_phase,
            obs_mag,
            obs_mag_err,
            w_params,
            wO_params,
        )
    except (
        ValueError,
        RuntimeError,
        ZeroDivisionError,
        FloatingPointError,
        np.linalg.LinAlgError,
    ):
        return -np.inf
    if not np.isfinite(logl):
        return -np.inf
    return logp + logl


# ── Helpers ──────────────────────────────────────────────────────────────────


def _get_flat_samples(result, burnin=None, thin=1, quiet=False):
    """
    Extrae muestras aplanadas con burn-in automático u opcional.

    Parameters
    ----------
    result : dict
        Resultado de ``run_mcmc`` (ya cargado).
    burnin : int or None
        Pasos a descartar. Si None, se estima automáticamente
        usando el tiempo de autocorrelación (3τ).
    thin : int
        Adelgazamiento.
    quiet : bool
        Suprimir mensajes de burn-in (default: False).

    Returns
    -------
    flat_samples : ndarray
    flat_log_prob : ndarray
    burnin_used : int
    """
    chain = result["chain"]
    log_prob = result["log_prob"]
    nsteps = chain.shape[0]

    if burnin is None:
        try:
            tau = _estimate_tau(chain)
            burnin = int(3 * np.max(tau))
            burnin = min(burnin, nsteps - 1)
            if not quiet:
                print(
                    f"Burn-in automático: {burnin} pasos (3τ, τ_max={np.max(tau):.1f})"
                )
        except (ValueError, FloatingPointError, IndexError):
            burnin = max(1, int(0.2 * nsteps))
            if not quiet:
                print(
                    f"Burn-in automático (fallback): {burnin} pasos (20% de la cadena)"
                )

    flat_samples = chain[burnin::thin].reshape(-1, chain.shape[2])
    flat_log_prob = log_prob[burnin::thin].flatten()
    return flat_samples, flat_log_prob, burnin


def _estimate_tau(chain):
    """
    Estima el tiempo de autocorrelación integrado por parámetro.

    Usa ``emcee.autocorr.integrated_time`` (método de Sokal con ventana
    automática) sobre la cadena completa ``(nsteps, nwalkers, ndim)``.
    Devuelve un array de τ por parámetro.
    """
    tau = emcee.autocorr.integrated_time(chain, quiet=True)
    return np.maximum(tau, 1.0)


def _sample_priors(priors, nsamples=5000):
    """
    Muestra vectores de parámetros de los priors.

    Parameters
    ----------
    priors : dict
        ``{nombre: (media, sigma)}``.
    nsamples : int
        Cantidad de muestras.

    Returns
    -------
    samples : ndarray, shape (nsamples, ndim)
    """
    param_names = list(priors.keys())
    ndim = len(param_names)
    samples = np.empty((nsamples, ndim))
    for i, name in enumerate(param_names):
        mu, sigma = priors[name]
        samples[:, i] = np.random.normal(mu, sigma, nsamples)
    return samples


def _sigma_percentiles(sigma):
    """
    Convierte un nivel de confianza ``nσ`` a percentiles (lo, hi) en %.

    Asume una distribución gaussiana: nσ ↔ percentiles
    ``50 ∓ 50·erf(n/√2)``. Ej: 1σ → (15.87, 84.13), 2σ → (2.28, 97.72).

    Parameters
    ----------
    sigma : float
        Nivel en desviaciones estándar (default típico: 1.0).

    Returns
    -------
    tuple of float
        ``(lo, hi)`` en porcentaje (0-100).
    """
    from scipy.special import erf

    p = 50.0 * (1.0 + erf(sigma / np.sqrt(2.0)))
    return 100.0 - p, p


def _save_intermediate(
    sampler,
    prev_result,
    param_names,
    priors,
    bounds,
    phases,
    obs_phase,
    obs_mag,
    obs_mag_err,
    b_params,
    lc_params,
    w_params,
    wO_params,
    nwalkers,
    nsteps_done,
    thin,
    outfile,
):
    chain = sampler.get_chain()
    log_prob = sampler.get_log_prob()
    last_state = sampler.get_last_sample()
    last_coords = last_state.coords
    last_lp = last_state.log_prob

    nsteps_total = nsteps_done
    if prev_result is not None:
        chain = np.concatenate([prev_result["chain"], chain], axis=0)
        log_prob = np.concatenate([prev_result["log_prob"], log_prob], axis=0)
        nsteps_total = prev_result["nsteps"] + nsteps_done

    np.savez_compressed(
        outfile,
        chain=chain,
        log_prob=log_prob,
        param_names=np.array(param_names),
        priors=np.array(priors, dtype=object),
        bounds=np.array(bounds, dtype=object) if bounds else np.array({}),
        phases=phases,
        phase=obs_phase,
        mag=obs_mag,
        mag_err=obs_mag_err,
        b_params=np.array(b_params, dtype=object),
        lc_params=np.array(lc_params, dtype=object),
        w_params=np.array(w_params, dtype=object) if w_params else np.array({}),
        wO_params=np.array(wO_params, dtype=object) if wO_params else np.array({}),
        nwalkers=nwalkers,
        nsteps=nsteps_total,
        thin=thin,
        last_sample_coords=last_coords,
        last_sample_log_prob=last_lp,
    )


# ── Función principal ────────────────────────────────────────────────────────


def make_phase_grid(
    n=300,
    primary=0.12,
    secondary=0.44,
    frac_primary=0.40,
    frac_secondary=0.15,
):
    """
    Construye una grilla de fases no uniforme para evaluar el modelo.

    La curva de luz tiene dos rasgos angostos (eclipse primario en fase 0 y
    secundario en fase ±0.5) y zonas fuera de eclipse suaves. Una grilla
    uniforme desperdicia puntos afuera y no resuelve los eclipses; esto
    introduce error de interpolación en el likelihood (ver ``verify_phase_grid``).

    La grilla resultante incluye exactamente ``-0.5`` y ``0.5``, y reparte:

    - ``frac_primary`` de los puntos en ``[-primary, primary]`` (eclipse
      primario, extremos incluidos),
    - ``frac_secondary`` en cada uno de ``[-0.5, -secondary]`` y
      ``[secondary, 0.5]`` (eclipse secundario),
    - el resto, en partes iguales, en las dos zonas fuera de eclipse.

    Parameters
    ----------
    n : int
        Número aproximado de puntos (el total exacto puede variar en ±2 por
        los redondeos). Para el modelo de WR62a, ~260–520 puntos alcanzan
        convergencia (``|ΔlogL| < 1`` entre 260 y 520).
    primary : float
        Semi-ancho de la región densa del eclipse primario (default: 0.12).
    secondary : float
        Fase donde empieza la región densa del eclipse secundario
        (default: 0.44).
    frac_primary : float
        Fracción de puntos para el eclipse primario (default: 0.40).
    frac_secondary : float
        Fracción de puntos para cada lado del eclipse secundario
        (default: 0.15; el secundario total recibe 0.30).

    Returns
    -------
    ndarray
        Fases ordenadas, estrictamente crecientes, en ``[-0.5, 0.5]``.
    """
    if n < 20:
        raise ValueError(f"n debe ser >= 20; se dio {n}")
    if not (0.0 < primary < secondary < 0.5):
        raise ValueError(
            "Se requiere 0 < primary < secondary < 0.5; "
            f"se dio primary={primary}, secondary={secondary}"
        )
    if frac_primary <= 0 or frac_secondary <= 0:
        raise ValueError("frac_primary y frac_secondary deben ser > 0")
    if frac_primary + 2.0 * frac_secondary >= 1.0:
        raise ValueError(
            "frac_primary + 2*frac_secondary debe ser < 1 "
            f"(se dio {frac_primary + 2.0 * frac_secondary})"
        )

    n_prim = max(3, int(round(frac_primary * n)))
    n_sec = max(2, int(round(frac_secondary * n)))
    frac_out = 1.0 - frac_primary - 2.0 * frac_secondary
    n_out = max(2, int(round(0.5 * frac_out * n)))

    # Partición sin duplicados: cada segmento incluye su extremo izquierdo y
    # excluye el derecho, salvo el primario que incluye ambos.
    left_sec = np.linspace(-0.5, -secondary, n_sec, endpoint=False)
    left_out = np.linspace(-secondary, -primary, n_out, endpoint=False)
    prim = np.linspace(-primary, primary, n_prim)
    right_out = np.linspace(primary, secondary, n_out + 1)[1:]
    right_sec = np.linspace(secondary, 0.5, n_sec + 1)[1:]

    grid = np.unique(np.concatenate((left_sec, left_out, prim, right_out, right_sec)))
    if grid[0] != -0.5 or grid[-1] != 0.5:
        raise RuntimeError("la grilla no cubre exactamente [-0.5, 0.5]")
    return grid


def run_mcmc(
    b_params,
    lc_params,
    priors,
    phases,
    obs_data,
    w_params=None,
    wO_params=None,
    bounds=None,
    nwalkers=None,
    nsteps=2000,
    thin=1,
    p0=None,
    nthreads=1,
    progress=True,
    outfile=None,
    resume=None,
    save_interval=None,
    moves=None,
):
    """
    Ejecuta un ajuste MCMC de la curva de luz de un sistema binario.

    Parameters
    ----------
    b_params : dict
        Parámetros fijos del sistema binario.
    lc_params : dict
        Parámetros fotométricos fijos.
    priors : dict
        ``{nombre: (media, sigma)}`` para cada parámetro libre.
        Los parámetros del binario se nombran directamente (``"mu2"``, ``"incl"``).
        Los del viento WR llevan prefijo ``"w:"`` (p.ej. ``"w:logMp"``).
        Los del viento O llevan prefijo ``"wO:"``.
    phases : ndarray
        Fases en las que se evalúa el modelo.
    obs_data : dict
        Datos observacionales con claves ``'phase'``, ``'mag'``, ``'mag_err'``.
    w_params : dict, optional
        Parámetros base del viento WR.
    wO_params : dict, optional
        Parámetros base del viento O.
    bounds : dict, optional
        ``{nombre: (lo, hi)}`` hard limits. Default: sin límites.
    nwalkers : int, optional
        Número de walkers. Default: ``2*ndim + 10``.
    nsteps : int
        Número de pasos (default: 2000).
    thin : int
        Adelgazamiento de la cadena (default: 1).
    p0 : array_like or None
        Posiciones iniciales ``(nwalkers, ndim)``.
        Si None, se muestrean de los priors.
    nthreads : int
        Hilos para multiprocessing (default: 1).
    progress : bool
        Mostrar barra de progreso (default: True).
    outfile : str, optional
        Ruta del archivo ``.npz`` de salida.
    resume : dict or str, optional
        Resultado previo de ``run_mcmc`` o ruta a su ``.npz``.
        Si se provee, se reanuda desde las posiciones finales de
        la corrida anterior y se concatenan las cadenas.
    save_interval : int, optional
        Si está definido, guarda el estado intermedio cada ``save_interval``
        pasos en ``outfile``. Permite monitorear el progreso y recuperar
        la corrida si se interrumpe. Default: None (sin guardado intermedio).
    moves : list, optional
        Lista de objetos ``emcee.moves.Move`` (o lista de ``(move, weight)``).
        Si es None, se usa un ``MoveSuite`` de ``DEMove`` + ``StretchMove``,
        que maneja mejor degeneraciones fuertes entre parámetros.

    Returns
    -------
    dict
        Resultado del MCMC con cadenas, datos, metadatos.
    """
    obs_phase = obs_data["phase"]
    obs_mag = obs_data["mag"]
    obs_mag_err = obs_data["mag_err"]

    param_names = list(priors.keys())
    ndim = len(param_names)

    if nwalkers is None:
        nwalkers = 2 * ndim + 10

    if bounds is None:
        bounds = {}

    # Si se reanuda sin outfile explícito, sobrescribir el mismo archivo
    if outfile is None and resume is not None:
        outfile = resume

    prev_result = None
    if resume is not None:
        prev_result = load_result(resume)
        prev_nwalkers = prev_result["nwalkers"]
        if nwalkers is not None and nwalkers != prev_nwalkers:
            raise ValueError(
                f"nwalkers={nwalkers} no coincide con la corrida previa "
                f"({prev_nwalkers}). Omití nwalkers o usá el mismo valor."
            )
        nwalkers = prev_nwalkers
        if p0 is None:
            p0 = prev_result["last_sample_coords"]
            print(
                f"Reanudando desde paso {prev_result['nsteps']} "
                f"({prev_nwalkers} walkers, ndim={ndim})"
            )

    # Posiciones iniciales
    if p0 is None:
        p0 = np.empty((nwalkers, ndim))
        for i, name in enumerate(param_names):
            mu, sigma = priors[name]
            lo, hi = _get_bound(bounds, name)
            for j in range(nwalkers):
                while True:
                    val = mu + sigma * 0.1 * np.random.randn()
                    if lo <= val <= hi:
                        break
                p0[j, i] = val

    # Preparar args
    args = (
        param_names,
        priors,
        bounds,
        b_params,
        lc_params,
        phases,
        obs_phase,
        obs_mag,
        obs_mag_err,
        w_params,
        wO_params,
    )

    # Pool para paralelización
    pool = None
    if nthreads > 1:
        from multiprocessing import Pool

        pool = Pool(nthreads)

    try:
        if moves is None:
            moves = [
                emcee.moves.DEMove(sigma=1e-5),
                emcee.moves.StretchMove(),
            ]
        sampler = emcee.EnsembleSampler(
            nwalkers, ndim, _log_posterior, args=args, pool=pool, moves=moves
        )

        t0 = time.perf_counter()
        total_chunks = (
            (nsteps + save_interval - 1) // save_interval if save_interval else 1
        )

        if save_interval is None:
            sampler.run_mcmc(p0, nsteps, progress=progress)
            elapsed = time.perf_counter() - t0
            print(
                f"MCMC completado en {elapsed:.1f}s "
                f"({elapsed / (nwalkers * nsteps) * 1000:.2f} ms/eval)"
            )
        else:
            done = 0
            for chunk_i in range(total_chunks):
                chunk_steps = min(save_interval, nsteps - done)
                sampler.run_mcmc(
                    p0 if chunk_i == 0 else sampler.get_last_sample().coords,
                    chunk_steps,
                    progress=progress,
                )
                done += chunk_steps
                elapsed = time.perf_counter() - t0
                ms_per = elapsed / (nwalkers * done) * 1000
                print(
                    f"  chunk {chunk_i + 1}/{total_chunks}: "
                    f"{done}/{nsteps} pasos ({ms_per:.2f} ms/eval)"
                )

                if outfile is not None and done < nsteps:
                    _save_intermediate(
                        sampler,
                        prev_result,
                        param_names,
                        priors,
                        bounds,
                        phases,
                        obs_phase,
                        obs_mag,
                        obs_mag_err,
                        b_params,
                        lc_params,
                        w_params,
                        wO_params,
                        nwalkers,
                        done,
                        thin,
                        outfile,
                    )
                    print(f"    → guardado intermedio en {outfile}")

            elapsed = time.perf_counter() - t0
            print(
                f"MCMC completado en {elapsed:.1f}s "
                f"({elapsed / (nwalkers * nsteps) * 1000:.2f} ms/eval)"
            )
    finally:
        if pool is not None:
            pool.close()

    # Extraer cadenas completas (sin burn-in)
    chain = np.asarray(sampler.get_chain())  # (nsteps, nwalkers, ndim)
    log_prob = np.asarray(sampler.get_log_prob())  # (nsteps, nwalkers)

    # Estado final de los walkers (para reanudar)
    last_state = sampler.get_last_sample()
    last_coords = np.asarray(last_state.coords)
    last_lp = np.asarray(last_state.log_prob)

    # Concatenar con la corrida previa si se reanuda
    nsteps_total = nsteps
    if prev_result is not None:
        prev_chain = prev_result.get("chain")
        prev_log_prob = prev_result.get("log_prob")
        if prev_chain is None or prev_log_prob is None:
            raise ValueError("resultado previo sin cadenas")
        chain = np.concatenate([prev_chain, chain], axis=0)
        log_prob = np.concatenate([prev_log_prob, log_prob], axis=0)
        nsteps_total = prev_result["nsteps"] + nsteps
        print(
            f"Cadenas combinadas: {prev_result['nsteps']} + {nsteps} = {nsteps_total} pasos"
        )

    result = {
        "chain": chain,
        "log_prob": log_prob,
        "param_names": param_names,
        "priors": priors,
        "bounds": bounds,
        "phases": phases,
        "phase": obs_phase,
        "mag": obs_mag,
        "mag_err": obs_mag_err,
        "b_params": b_params,
        "lc_params": lc_params,
        "w_params": w_params,
        "wO_params": wO_params,
        "nwalkers": nwalkers,
        "nsteps": nsteps_total,
        "thin": thin,
        "last_sample_coords": last_coords,
        "last_sample_log_prob": last_lp,
    }

    if outfile is not None:
        np.savez_compressed(
            outfile,
            chain=chain,
            log_prob=log_prob,
            param_names=np.array(param_names),
            priors=np.array(priors, dtype=object),
            bounds=np.array(bounds, dtype=object) if bounds else np.array({}),
            phases=phases,
            phase=obs_phase,
            mag=obs_mag,
            mag_err=obs_mag_err,
            b_params=np.array(b_params, dtype=object),
            lc_params=np.array(lc_params, dtype=object),
            w_params=np.array(w_params, dtype=object) if w_params else np.array({}),
            wO_params=np.array(wO_params, dtype=object) if wO_params else np.array({}),
            nwalkers=nwalkers,
            nsteps=nsteps_total,
            thin=thin,
            last_sample_coords=last_coords,
            last_sample_log_prob=last_lp,
        )
        print(f"Guardado en {outfile}")

    return result


# ── Análisis de resultados ───────────────────────────────────────────────────


def load_result(result):
    """Carga resultado desde dict o archivo .npz."""
    if isinstance(result, (str, bytes)):
        data = np.load(result, allow_pickle=True)
        r = {
            "chain": data["chain"],
            "log_prob": data["log_prob"],
            "param_names": list(data["param_names"]),
            "phases": data["phases"],
            "phase": data["phase"],
            "mag": data["mag"],
            "mag_err": data["mag_err"],
            "b_params": data["b_params"].item(),
            "lc_params": data["lc_params"].item(),
            "nwalkers": int(data["nwalkers"]),
            "nsteps": int(data["nsteps"]),
            "thin": int(data["thin"]),
        }
        priors_raw = (
            data["priors"].item() if data["priors"].ndim == 0 else data["priors"]
        )
        r["priors"] = priors_raw if isinstance(priors_raw, dict) else {}
        bounds_raw = data.get("bounds")
        if bounds_raw is not None:
            r["bounds"] = bounds_raw.item() if bounds_raw.ndim == 0 else {}
        else:
            r["bounds"] = {}
        for key in ("w_params", "wO_params"):
            raw = data.get(key)
            if raw is not None and raw.ndim == 0:
                val = raw.item()
                r[key] = val if val else None
            else:
                r[key] = None
        r["last_sample_coords"] = data.get("last_sample_coords", None)
        r["last_sample_log_prob"] = data.get("last_sample_log_prob", None)
        return r
    return result


def best_fit(result, burnin=None, sigma=1.0):
    """
    Encuentra el mejor modelo a partir de las cadenas MCMC.

    Además de los parámetros muestreados, reporta los derivados: los
    factores de llenado ``mu1`` y ``mu2`` y los radios polares de Roche
    ``Rp1`` y ``Rp2``, y devuelve el juego completo de parámetros del
    modelo en ``model``.

    Si en la cadena se muestrearon ``musum`` y ``muratio`` en lugar de
    ``mu1`` y ``mu2``, los factores de llenado se derivan con
    ``mu1 = musum/(1 + muratio)`` y ``mu2 = musum*muratio/(1 + muratio)``.
    Si sólo se muestreó uno de los dos factores, el otro se toma fijo de
    ``b_params``.

    Parameters
    ----------
    result : dict or str
        Salida de ``run_mcmc`` o ruta a un archivo ``.npz``.
    burnin : int or None
        Pasos a descartar. Si None, se estima automáticamente.
    sigma : float
        Nivel de confianza de las incertezas impresas (default: 1.0).

    Returns
    -------
    dict
        ``best`` (percentil 50 de los parámetros muestreados),
        ``derived`` (percentil 50, error inferior y superior de ``mu1``,
        ``mu2``, ``Rp1`` y ``Rp2``), ``model`` (el juego completo de
        parámetros, con los muestreados reemplazando a los fijos),
        ``params_unc`` (percentil 50 y errores de cada parámetro
        muestreado), ``chi2_best``, ``chi2_red``, ``chi2_best_raw``,
        ``chi2_red_raw``, ``N_data``, ``N_params``, ``burnin_used``.
        ``chi2_red`` usa el jitter de la mediana (error efectivo);
        ``chi2_red_raw`` usa solo ``mag_err``.
    """
    r = load_result(result)
    param_names = r["param_names"]
    N_data = len(r["phase"])
    N_params = len(param_names)

    flat, flat_lp, burnin_used = _get_flat_samples(r, burnin, r.get("thin", 1))

    if len(flat) == 0:
        raise ValueError(
            "La cadena no tiene muestras después de burn-in. Aumentá nsteps."
        )

    # Percentil 50 (mediana)
    best_vals = np.median(flat, axis=0)
    best = dict(zip(param_names, best_vals))

    # Chi² del mejor modelo (mediana)
    names_clean, best_clean = _strip_jitter(param_names, best_vals)
    bp, wp, wOp = _expand_params(
        names_clean, best_clean, r["b_params"], r["w_params"], r["wO_params"]
    )
    b = Binary(bp)
    model_flux = LC(b, r["lc_params"], phases=r["phases"], w_params=wp, wO_params=wOp)
    model_mag = -2.5 * np.log10(model_flux)
    model_interp = np.interp(r["phase"], r["phases"], model_mag)
    jitter_med = float(best.get("jitter", 0.0))
    sigma_eff = np.sqrt(r["mag_err"] ** 2 + jitter_med**2)
    chi2_best = np.sum(((r["mag"] - model_interp) / sigma_eff) ** 2)
    chi2_best_raw = np.sum(((r["mag"] - model_interp) / r["mag_err"]) ** 2)
    chi2_red = chi2_best / (N_data - N_params)
    chi2_red_raw = chi2_best_raw / (N_data - N_params)

    if chi2_red > 1.5:
        print(f"WARNING: chi2_red = {chi2_red:.2f} >> 1")
        if "jitter" in best:
            print(
                f"  el modelo no ajusta ni inflando errores (jitter={jitter_med:.4f})"
            )
        else:
            print(
                f"  Factor de inflación: sqrt({chi2_red:.2f}) = {np.sqrt(chi2_red):.2f}"
            )
    elif chi2_red < 0.5:
        print(f"WARNING: chi2_red = {chi2_red:.2f} << 1")
    else:
        print(f"chi2_red = {chi2_red:.3f}  (ajuste aceptable)")

    if "jitter" in best:
        print(
            f"  jitter = {jitter_med:.4f}  →  chi2_red_raw (sin jitter) = {chi2_red_raw:.2f}"
        )

    print("\nMejor modelo:")
    import corner

    lo, hi = _sigma_percentiles(sigma)
    for i, name in enumerate(param_names):
        q_lo, q_mid, q_hi = corner.quantile(flat[:, i], [lo / 100, 0.5, hi / 100])
        q_m, q_p = q_mid - q_lo, q_hi - q_mid
        print(f"  {name} = {q_mid:.4f}  -{q_m:.4f} / +{q_p:.4f}")

    # Parámetros derivados: factores de llenado y radios polares
    derived_arrays = _derived_samples(r, flat, r["b_params"])
    derived = {}
    print("\nDerivados:")
    for name, arr in derived_arrays.items():
        q_lo, q_mid, q_hi = np.percentile(arr, [lo, 50, hi])
        derived[name] = (q_mid, q_mid - q_lo, q_hi - q_mid)
        print(f"  {name} = {q_mid:.4f}  -{q_mid - q_lo:.4f} / +{q_hi - q_mid:.4f}")
    print("  (Rp1, Rp2 en unidades de a)")

    # Incertezas de los parámetros muestreados, al mismo nivel de confianza
    params_unc = {}
    for i, name in enumerate(param_names):
        q_lo, q_mid, q_hi = np.percentile(flat[:, i], [lo, 50, hi])
        params_unc[name] = (q_mid, q_mid - q_lo, q_hi - q_mid)

    # Modelo completo: los parámetros fijos con los valores muestreados encima.
    # ``bp``/``wp``/``wOp`` ya vienen resueltos por ``_expand_params``, que
    # además traduce la reparametrización (musum, muratio) a (mu1, mu2).
    model = {
        "b_params": dict(bp),
        "lc_params": dict(r["lc_params"]),
        "w_params": dict(wp) if wp else None,
        "wO_params": dict(wOp) if wOp else None,
    }

    return {
        "best": best,
        "derived": derived,
        "model": model,
        "params_unc": params_unc,
        "chi2_best": chi2_best,
        "chi2_red": chi2_red,
        "chi2_best_raw": chi2_best_raw,
        "chi2_red_raw": chi2_red_raw,
        "N_data": N_data,
        "N_params": N_params,
        "burnin_used": burnin_used,
        "flat_samples": flat,
        "flat_log_prob": flat_lp,
    }


def diagnostics(result, fit=None, burnin=None):
    """
    Evalúa la convergencia y la bondad del ajuste del MCMC.

    Calcula métricas por parámetro y un veredicto global de convergencia.

    Parameters
    ----------
    result : dict or str
        Salida de ``run_mcmc`` o ruta a un archivo ``.npz``.
    fit : dict, optional
        Salida de ``best_fit``. Si se provee, reutiliza las muestras
        y el chi² reducido.
    burnin : int or None
        Pasos a descartar. Si None, se estima automáticamente.

    Returns
    -------
    dict
        ``param_names``, ``tau`` (por parámetro), ``ess`` (por parámetro),
        ``tau_max``, ``ess_min``, ``ratio`` (nsteps/τ_max),
        ``chi2_red``, ``converged`` (bool), ``acceptable`` (bool).
        ``converged`` requiere ratio > 100; ``acceptable`` ratio > 50.
    """
    r = load_result(result)
    param_names = r["param_names"]
    chain = r["chain"]
    nsteps = chain.shape[0]

    tau = _estimate_tau(chain)
    ess = nsteps / tau
    tau_max = float(np.max(tau))
    ess_min = float(np.min(ess))
    ratio = nsteps / tau_max

    if fit is None:
        fit = best_fit(r, burnin=burnin)
    chi2_red = fit["chi2_red"]

    converged = ratio > 100
    acceptable = ratio > 50

    print("── Diagnóstico MCMC ───────────────────────────────")
    for name, t, e in zip(param_names, tau, ess):
        print(f"  {name:12s}  τ={t:6.2f}  ESS={e:7.0f}")
    print(f"  τ_max    = {tau_max:.2f}")
    print(f"  ESS_min  = {ess_min:.0f}")
    print(f"  ratio    = nsteps/τ_max = {nsteps}/{tau_max:.1f} = {ratio:.1f}")
    print(f"  chi2_red = {chi2_red:.3f}")
    if converged:
        print("  convergencia: BUENA (ratio > 100)")
    elif acceptable:
        print("  convergencia: ACEPTABLE (50 < ratio ≤ 100)")
        need = int(100 * tau_max)
        print(
            f"  → para convergencia buena: apuntá a ratio > 100 "
            f"(sugerencia: nsteps ≥ {need})"
        )
    else:
        print("  convergencia: NO CONVERGIDA (ratio ≤ 50)")
        need = int(50 * tau_max)
        print(f"  → apuntá a ratio > 50 (sugerencia: nsteps ≥ {need})")
    print("──────────────────────────────────────────────────")

    return {
        "param_names": param_names,
        "tau": tau,
        "ess": ess,
        "tau_max": tau_max,
        "ess_min": ess_min,
        "nsteps": nsteps,
        "ratio": ratio,
        "chi2_red": chi2_red,
        "converged": converged,
        "acceptable": acceptable,
    }


def _walker_mahalanobis(result, burnin_used):
    """
    Distancia de Mahalanobis de cada walker al centro del ensemble.

    Cada walker se resume por su vector de parámetros medio post-burn-in.
    La distancia mide cuán lejos está ese vector del centro del conjunto,
    en unidades de la dispersión entre walkers y teniendo en cuenta las
    correlaciones entre parámetros.

    Returns
    -------
    maha : ndarray
        Distancia de Mahalanobis por walker (shape ``(nwalkers,)``).
    means : ndarray
        Vector de parámetros medio por walker (shape ``(nwalkers, ndim)``).
    center : ndarray
        Mediana de ``means`` sobre los walkers.
    """
    chain = result["chain"]
    post = chain[burnin_used:]

    means = post.mean(axis=0)  # (nwalkers, ndim)
    center = np.median(means, axis=0)

    ndim = means.shape[1]
    if len(means) <= ndim:
        # No hay suficientes walkers para estimar la covarianza.
        return np.zeros(len(means)), means, center

    cov = np.cov(means.T)
    inv = np.linalg.pinv(cov)

    delta = means - center
    maha = np.sqrt(np.einsum("ij,jk,ik->i", delta, inv, delta))

    return maha, means, center


def identify_bad_walkers(result, burnin=None, n_sigma=2.0, method="both", alpha=0.01):
    """
    Detecta walkers atascados (no convergentes).

    Se aplican dos criterios independientes:

    - ``logprob``: el ``log_prob`` medio post-burn-in de cada walker se
      compara contra la mediana del conjunto. Detecta walkers en zonas de
      baja probabilidad.
    - ``distance``: se compara el vector de parámetros medio de cada
      walker contra el centro del ensemble mediante la distancia de
      Mahalanobis. Detecta walkers atascados en una región *distinta* de
      parámetros, incluso si su ``log_prob`` es igual o mayor al del resto.

    El criterio ``distance`` es necesario cuando la posterior está
    degenerada: en ese caso un walker atascado en otra parte de la
    cresta tiene prácticamente la misma ``log_prob`` que el conjunto y
    resulta invisible para el criterio ``logprob``.

    Parameters
    ----------
    result : dict or str
        Salida de ``run_mcmc`` o ruta a un archivo ``.npz``.
    burnin : int or None
        Pasos a descartar. Si None, se estima automáticamente.
    n_sigma : float
        Umbral en desviaciones estándar robustas (MAD) por debajo de la
        mediana para el criterio ``logprob`` (default: 2.0).
    method : {"both", "logprob", "distance"}
        Criterio(s) a aplicar. ``"both"`` devuelve la unión de los dos
        (default).
    alpha : float
        Falsa alarma del criterio ``distance``. El umbral es
        ``sqrt(chi2.ppf(1 - alpha, ndim))``, que para ``ndim=6`` y
        ``alpha=0.01`` da ``4.10`` (default: 0.01).

    Returns
    -------
    list of int
        Índices de los walkers detectados como no convergentes.

    Notes
    -----
    El criterio ``distance`` asume que las regiones apartadas son
    no-convergencia. Si la posterior es genuinamente multimodal, puede
    marcar como "malo" un walker que explore un segundo modo real.
    """
    if method not in ("both", "logprob", "distance"):
        raise ValueError(
            f"method debe ser 'both', 'logprob' o 'distance'; se dio {method!r}"
        )
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha debe estar en (0, 1); se dio {alpha}")

    r = load_result(result)
    log_prob = r["log_prob"]

    _, _, burnin_used = _get_flat_samples(r, burnin, r.get("thin", 1), quiet=True)

    bad_lp = np.zeros(log_prob.shape[1], dtype=bool)
    bad_dist = np.zeros(log_prob.shape[1], dtype=bool)
    info = {}

    if method in ("both", "logprob"):
        means_lp = log_prob[burnin_used:].mean(axis=0)  # (nwalkers,)
        med = np.median(means_lp)
        mad = np.median(np.abs(means_lp - med))
        sigma = 1.4826 * mad if mad > 0 else means_lp.std()
        bad_lp = means_lp < med - n_sigma * sigma
        info["logprob"] = (means_lp, med, med - n_sigma * sigma)

    if method in ("both", "distance"):
        from scipy.stats import chi2

        maha, means_p, center = _walker_mahalanobis(r, burnin_used)
        ndim = means_p.shape[1]
        if len(means_p) > ndim:
            thresh = np.sqrt(chi2.ppf(1.0 - alpha, ndim))
            bad_dist = maha > thresh
        else:
            thresh = np.inf
            print(
                f"WARNING: hay {len(means_p)} walkers para {ndim} parámetros; "
                "no se puede aplicar el criterio de distancia."
            )
        info["distance"] = (maha, thresh, means_p, center)

    bad = np.where(bad_lp | bad_dist)[0]

    param_names = r.get("param_names")
    param_names = None if param_names is None else [str(n) for n in param_names]

    if len(bad) > 0:
        print(f"Walkers malos detectados: {list(bad)}")
    else:
        print("No se detectaron walkers malos.")

    if "logprob" in info:
        means_lp, med, cut = info["logprob"]
        for j in bad_lp.nonzero()[0]:
            print(
                f"  walker {j}: log_prob medio = {means_lp[j]:.2f} "
                f"(mediana = {med:.2f}, umbral = {cut:.2f})"
            )

    if "distance" in info:
        maha, thresh, means_p, center = info["distance"]
        for j in bad_dist.nonzero()[0]:
            extra = ""
            if param_names is not None:
                dev = means_p[j] - center
                i_max = int(np.argmax(np.abs(dev)))
                extra = (
                    f"  (desvío mayor: {param_names[i_max]} = "
                    f"{means_p[j, i_max]:.6g} vs {center[i_max]:.6g})"
                )
            print(
                f"  walker {j}: Mahalanobis = {maha[j]:.2f} "
                f"(umbral = {thresh:.2f}){extra}"
            )

    return list(bad)


def drop_walkers(result, idx):
    """
    Devuelve una copia del resultado sin los walkers en ``idx``.

    Filtra ``chain``, ``log_prob`` y el estado final (``last_sample_*``)
    a lo largo del eje de walkers. Las funciones de análisis y gráficos
    aceptan el dict resultante tal cual.

    Parameters
    ----------
    result : dict or str
        Salida de ``run_mcmc`` o ruta a un archivo ``.npz``.
    idx : int or iterable of int
        Índice(s) de walker(s) a descartar.

    Returns
    -------
    dict
        Copia del resultado con los walkers filtrados.
    """
    r = load_result(result)
    r = dict(r)

    if isinstance(idx, (int, np.integer)):
        idx = [idx]
    keep = [j for j in range(r["chain"].shape[1]) if j not in set(idx)]

    r["chain"] = r["chain"][:, keep, :]
    r["log_prob"] = r["log_prob"][:, keep]
    r["nwalkers"] = len(keep)
    if "last_sample_coords" in r and r["last_sample_coords"] is not None:
        r["last_sample_coords"] = r["last_sample_coords"][keep]
    if "last_sample_log_prob" in r and r["last_sample_log_prob"] is not None:
        r["last_sample_log_prob"] = r["last_sample_log_prob"][keep]

    return r


# ── Gráficos ─────────────────────────────────────────────────────────────────


def plot_chains(result, burnin=None, savefig=None):
    """
    Grafica las cadenas (trace plots) para cada parámetro.

    Parameters
    ----------
    result : dict or str
        Salida de ``run_mcmc`` o ruta a un archivo ``.npz``.
    burnin : int or None
        Pasos a descartar. Si None, se estima automáticamente.
    savefig : str, optional
        Si se provee, guarda la figura con ese nombre.
    """
    r = load_result(result)
    chain = r["chain"]
    param_names = r["param_names"]
    ndim = len(param_names)

    _, _, burnin_est = _get_flat_samples(r, burnin, r.get("thin", 1), quiet=True)

    if burnin is not None:
        burnin_used = burnin
    else:
        burnin_used = burnin_est

    chain_plot = chain[burnin_used:, :, :]

    fig, axes = plt.subplots(ndim, 1, figsize=(10, 2.5 * ndim), sharex=True)
    if ndim == 1:
        axes = [axes]

    for i, (ax, name) in enumerate(zip(axes, param_names)):
        for j in range(chain.shape[1]):
            ax.plot(chain_plot[:, j, i], alpha=0.5, lw=1)
        ax.set_ylabel(name)
        # ax.legend(fontsize=7, loc="upper right")
    axes[-1].set_xlabel(f"Paso (desde burn-in = {burnin_used})")
    fig.suptitle("Cadenas MCMC", y=1.01)
    plt.tight_layout()
    if savefig:
        fig.savefig(savefig, dpi=150, bbox_inches="tight")
    plt.show()


def plot_lnprob(result, burnin=None, lnprob_cutoff=None, savefig=None):
    """
    Grafica ln(probabilidad) vs paso para cada walker.

    Parameters
    ----------
    result : dict or str
        Salida de ``run_mcmc`` o ruta a un archivo ``.npz``.
    burnin : int or None
        Pasos a descartar. Si es int, recorta el gráfico desde ese paso.
        Si None, muestra todos los datos y marca el burn-in estimado.
    lnprob_cutoff : float, optional
        Valor mínimo en el eje y (zoom). Si None, se toma del dato.
    savefig : str, optional
        Si se provee, guarda la figura con ese nombre.
    """
    r = load_result(result)
    log_prob = r["log_prob"]

    tau_est = _estimate_tau(r["chain"])
    burnin_est = int(3 * np.max(tau_est))
    burnin_est = min(burnin_est, log_prob.shape[0] - 1)

    if burnin is not None:
        burnin_used = burnin
    else:
        burnin_used = burnin_est

    plot_data = log_prob[burnin_used:]
    x_vals = np.arange(burnin_used, log_prob.shape[0])

    fig, ax = plt.subplots(figsize=(10, 4))

    for j in range(log_prob.shape[1]):
        ax.plot(x_vals, plot_data[:, j], alpha=0.5, lw=1)

        ax.set_xlabel(f"Paso (desde burn-in = {burnin_used})")
        ax.set_title("Log-probabilidad por walker (post burn-in)")

    ax.set_ylabel("ln(prob)")

    if lnprob_cutoff is not None:
        data_max = np.nanmax(plot_data)
        margin = (data_max - lnprob_cutoff) * 0.05
        ax.set_ylim(bottom=lnprob_cutoff, top=data_max + margin)

    plt.tight_layout()
    if savefig:
        fig.savefig(savefig, dpi=150, bbox_inches="tight")
    plt.show()


def plot_corner(result, fit=None, burnin=None, savefig=None, sigma=1.0):
    """
    Grafica el corner plot (distribuciones marginales y correlaciones).

    Requiere el paquete ``corner``.

    Parameters
    ----------
    result : dict or str
        Salida de ``run_mcmc`` o ruta a un archivo ``.npz``.
    fit : dict, optional
        Salida de ``best_fit``. Sólo se usa para reutilizar sus muestras
        cuando no se pasa ``burnin``.
    burnin : int or None
        Pasos a descartar. Si se pasa, **tiene prioridad** sobre el burn-in
        implícito en ``fit``; si es None, se usa el de ``fit`` o se estima
        automáticamente.
    savefig : str, optional
        Si se provee, guarda la figura con ese nombre.
    sigma : float
        Nivel de confianza de las líneas del posterior (default: 1.0).
    """
    import corner

    r = load_result(result)
    param_names = r["param_names"]

    # El burn-in explícito manda sobre la caché de ``fit``; si no se pasa
    # burn-in y hay un ``fit`` con muestras, se reutilizan (caché).
    if fit is not None and "flat_samples" in fit and burnin is None:
        flat = fit["flat_samples"]
    else:
        flat, _, _ = _get_flat_samples(r, burnin, r.get("thin", 1), quiet=True)

    lo, hi = _sigma_percentiles(sigma)
    fig = corner.corner(
        flat,
        labels=param_names,
        quantiles=[lo / 100, 0.5, hi / 100],
        show_titles=True,
        title_kwargs={"fontsize": 9},
    )
    if savefig:
        fig.savefig(savefig, dpi=150, bbox_inches="tight")
    plt.show()


def plot_priors(priors, nsamples=5000, savefig=None, sigma=1.0):
    """
    Grafica las distribuciones de los priors como corner plot.

    Útil para visualizar los priors antes de correr el MCMC.

    Parameters
    ----------
    priors : dict
        ``{nombre: (media, sigma)}`` para cada parámetro.
    nsamples : int
        Cantidad de muestras para aproximar las distribuciones (default: 5000).
    savefig : str, optional
        Si se provee, guarda la figura con ese nombre.
    sigma : float
        Nivel de confianza de las líneas del posterior (default: 1.0).
    """
    import corner

    param_names = list(priors.keys())
    samples = _sample_priors(priors, nsamples)

    lo, hi = _sigma_percentiles(sigma)
    fig = corner.corner(
        samples,
        labels=param_names,
        quantiles=[lo / 100, 0.5, hi / 100],
        show_titles=True,
        title_kwargs={"fontsize": 9},
    )
    if savefig:
        fig.savefig(savefig, dpi=150, bbox_inches="tight")
    plt.show()


def plot_lc(result, fit=None, burnin=None, nsamples=200, savefig=None, sigma=1.0):
    """
    Grafica la curva del mejor modelo con banda de incertezas.

    Parameters
    ----------
    result : dict or str
        Salida de ``run_mcmc`` o ruta a un archivo ``.npz``.
    fit : dict, optional
        Salida de ``best_fit``. Provee el mejor modelo, ``chi2_red`` y las
        muestras. Si se pasa ``burnin`` explícito, se recalcula.
    burnin : int or None
        Pasos a descartar. Si se pasa, **tiene prioridad** sobre el burn-in
        implícito en ``fit`` y se recalcula el mejor modelo con él; si es
        None, se usa ``fit`` (o se estima automáticamente).
    nsamples : int
        Modelos del posterior para la banda de incertezas (default: 200).
    savefig : str, optional
        Si se provee, guarda la figura con ese nombre.
    sigma : float
        Nivel de confianza de la banda de incertezas (default: 1.0).
    """
    r = load_result(result)

    # El burn-in explícito manda sobre la caché de ``fit``.
    if fit is not None and "flat_samples" in fit and burnin is None:
        flat = fit["flat_samples"]
    else:
        flat, _, _ = _get_flat_samples(r, burnin, r.get("thin", 1), quiet=True)

    # ``fit`` aporta ``best`` y ``chi2_red``. Si falta, o si se pidió un
    # burn-in explícito (que puede diferir del de ``fit``), se recalcula.
    if fit is None or burnin is not None:
        fit = best_fit(r, burnin=burnin, sigma=sigma)

    phases = r["phases"]
    phases2 = np.concatenate([phases, phases + 1])
    obs_phase = r["phase"]
    obs_mag = r["mag"]
    obs_mag_err = r["mag_err"]
    if not (obs_phase.shape == obs_mag.shape == obs_mag_err.shape):
        raise ValueError(
            f"Dimensiones de datos inconsistentes: "
            f"phase={obs_phase.shape}, mag={obs_mag.shape}, mag_err={obs_mag_err.shape}"
        )
    obs_phase2 = np.concatenate([obs_phase, obs_phase + 1])
    obs_mag2 = np.concatenate([obs_mag, obs_mag])
    obs_mag_err2 = np.concatenate([obs_mag_err, obs_mag_err])
    param_names = r["param_names"]
    b_params = r["b_params"]
    lc_params = r["lc_params"]
    w_params = r.get("w_params")
    wO_params = r.get("wO_params")
    best = fit["best"]
    chi2_red = fit["chi2_red"]

    # Mejor modelo (mediana)
    best_vals = [best[name] for name in param_names]
    names_clean, best_clean = _strip_jitter(param_names, np.asarray(best_vals))
    bp, wp, wOp = _expand_params(names_clean, best_clean, b_params, w_params, wO_params)
    b = Binary(bp)
    best_flux = LC(b, lc_params, phases=phases, w_params=wp, wO_params=wOp)
    best_mag = -2.5 * np.log10(best_flux)

    # Banda de incertezas
    idx_samples = np.random.choice(
        len(flat), size=min(nsamples, len(flat)), replace=False
    )
    jitter_mask = [i for i, n in enumerate(param_names) if n != "jitter"]
    mag_samples = np.empty((len(idx_samples), len(phases)))
    for k, idx in enumerate(idx_samples):
        try:
            bp_s, wp_s, wOp_s = _expand_params(
                names_clean, flat[idx][jitter_mask], b_params, w_params, wO_params
            )
            b_s = Binary(bp_s)
            flux_s = LC(b_s, lc_params, phases=phases, w_params=wp_s, wO_params=wOp_s)
            mag_samples[k] = -2.5 * np.log10(flux_s)
        except (
            ValueError,
            ZeroDivisionError,
            FloatingPointError,
            np.linalg.LinAlgError,
        ):
            mag_samples[k] = np.nan

    lo, hi = _sigma_percentiles(sigma)
    mag_lo = np.nanpercentile(mag_samples, lo, axis=0)
    mag_hi = np.nanpercentile(mag_samples, hi, axis=0)

    # Replicar para -0.5 a 1.5
    best_mag2 = np.concatenate([best_mag, best_mag])
    mag_lo2 = np.concatenate([mag_lo, mag_lo])
    mag_hi2 = np.concatenate([mag_hi, mag_hi])

    # Gráfico
    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(8, 6),
        gridspec_kw={"height_ratios": [3, 1]},
        sharex=True,
    )
    # Datos primero (semi-transparentes)
    ax1.errorbar(
        obs_phase2,
        obs_mag2,
        yerr=obs_mag_err2,
        fmt=".k",
        alpha=0.6,
        zorder=1,
        ms=2,
        label="datos",
    )
    # Sombra encima de los datos
    ax1.fill_between(
        phases2, mag_lo2, mag_hi2, color="C0", alpha=0.4, zorder=2, label="incertezas"
    )
    ax1.plot(phases2, best_mag2, "r-", lw=1.5, zorder=3, label="mejor modelo")
    ax1.invert_yaxis()
    ax1.set_ylabel("magnitud")
    ax1.legend()

    # Residuos: banda suave centrada en 0 (evaluada en grilla del modelo)
    dev_lo = best_mag2 - mag_hi2
    dev_hi = best_mag2 - mag_lo2
    resid_med = obs_mag2 - np.interp(obs_phase2, phases2, best_mag2)
    # Datos primero (semi-transparentes)
    ax2.errorbar(
        obs_phase2, resid_med, yerr=obs_mag_err2, ms=2, fmt=".k", alpha=0.6, zorder=1
    )
    # Sombra encima de los datos
    ax2.fill_between(phases2, dev_lo, dev_hi, color="C0", alpha=0.4, zorder=2)
    ax2.axhline(0, color="r", lw=1)
    ax2.set_ylabel("residuos")
    ax2.set_xlabel("fase")
    fig.suptitle(f"$\\chi^2_{{\\mathrm{{red}}}} = {chi2_red:.3f}$", y=1.01)
    plt.tight_layout()
    if savefig:
        fig.savefig(savefig, dpi=150, bbox_inches="tight")
    plt.show()


def plot_prior_predictive(
    b_params,
    lc_params,
    priors,
    phases,
    obs_data,
    w_params=None,
    wO_params=None,
    bounds=None,
    nsamples=200,
    ax=None,
    savefig=None,
):
    """
    Grafica el prior predictivo: banda sombreada de modelos sampleados
    de los priors sobre los datos.

    Útil como chequeo previo: muestra qué rango de curvas esperan los
    priors antes de ver los datos.

    Parameters
    ----------
    b_params : dict
        Parámetros fijos del sistema binario.
    lc_params : dict
        Parámetros fotométricos fijos.
    priors : dict
        ``{nombre: (media, sigma)}`` para cada parámetro libre.
    phases : ndarray
        Fases en las que se evalúa el modelo.
    obs_data : dict
        Datos observacionales con claves ``'phase'``, ``'mag'``, ``'mag_err'``.
    w_params : dict, optional
        Parámetros base del viento WR.
    wO_params : dict, optional
        Parámetros base del viento O.
    bounds : dict, optional
        ``{nombre: (lo, hi)}`` hard limits.
    nsamples : int
        Cantidad de curvas a muestrear (default: 200).
    ax : matplotlib.axes.Axes, optional
        Eje donde graficar. Si None, se crea uno nuevo.
    savefig : str, optional
        Si se provee, guarda la figura con ese nombre.
    """
    if bounds is None:
        bounds = {}

    obs_phase = obs_data["phase"]
    obs_mag = obs_data["mag"]
    obs_mag_err = obs_data["mag_err"]
    if not (obs_phase.shape == obs_mag.shape == obs_mag_err.shape):
        raise ValueError(
            f"Dimensiones de datos inconsistentes: "
            f"phase={obs_phase.shape}, mag={obs_mag.shape}, mag_err={obs_mag_err.shape}"
        )
    obs_phase2 = np.concatenate([obs_phase, obs_phase + 1])
    obs_mag2 = np.concatenate([obs_mag, obs_mag])
    obs_mag_err2 = np.concatenate([obs_mag_err, obs_mag_err])
    param_names = list(priors.keys())

    phases2 = np.concatenate([phases, phases + 1])

    if ax is None:
        fig, (ax, ax2) = plt.subplots(
            2,
            1,
            figsize=(8, 6),
            gridspec_kw={"height_ratios": [3, 1]},
            sharex=True,
        )
    else:
        fig = ax.get_figure()
        ax2 = None

    ok = 0
    fail = 0
    mag_samples = []
    for _ in range(nsamples):
        # Muestrear parámetros de los priors
        theta = np.empty(len(param_names))
        skip = False
        for i, name in enumerate(param_names):
            mu_p, sig_p = priors[name]
            val = np.random.normal(mu_p, sig_p)
            lo, hi = _get_bound(bounds, name)
            if val < lo or val > hi:
                skip = True
                break
            theta[i] = val
        if skip:
            continue

        try:
            names_clean, theta_clean = _strip_jitter(param_names, theta)
            bp, wp, wOp = _expand_params(
                names_clean, theta_clean, b_params, w_params, wO_params
            )
            b = Binary(bp)
            flux = LC(b, lc_params, phases=phases, w_params=wp, wO_params=wOp)
            mag = -2.5 * np.log10(flux)
            mag_samples.append(mag)
            ok += 1
        except (
            ValueError,
            ZeroDivisionError,
            FloatingPointError,
            np.linalg.LinAlgError,
        ):
            fail += 1
            continue

    mag_lo2 = mag_med2 = mag_hi2 = None
    if len(mag_samples) >= 2:
        mag_samples = np.array(mag_samples)
        mag_lo, mag_med, mag_hi = np.percentile(mag_samples, [16, 50, 84], axis=0)
        mag_lo2 = np.concatenate([mag_lo, mag_lo])
        mag_med2 = np.concatenate([mag_med, mag_med])
        mag_hi2 = np.concatenate([mag_hi, mag_hi])
        # Datos primero (semi-transparentes)
        ax.errorbar(
            obs_phase2,
            obs_mag2,
            yerr=obs_mag_err2,
            fmt=".k",
            alpha=0.6,
            zorder=1,
            ms=2,
            lw=0.8,
            label="datos",
        )
        # Sombra encima de los datos
        ax.fill_between(
            phases2,
            mag_lo2,
            mag_hi2,
            color="C0",
            alpha=0.4,
            zorder=2,
            label="prior (16-84)",
        )
        ax.plot(phases2, mag_med2, color="C0", lw=1, zorder=3, label="mediana prior")
    else:
        ax.errorbar(
            obs_phase2,
            obs_mag2,
            yerr=obs_mag_err2,
            fmt=".k",
            alpha=0.6,
            ms=2,
            lw=0.8,
            label="datos",
        )

    ax.invert_yaxis()
    ax.set_ylabel("magnitud")
    ax.set_title(f"Prior predictivo ({ok} modelos, {fail} fallidos)", fontsize=9)

    if ax2 is not None and len(mag_samples) >= 2:
        assert mag_lo2 is not None and mag_med2 is not None and mag_hi2 is not None
        # Banda de incertidumbre del modelo (suave, centrada en 0): cuánto
        # puede desviarse el modelo de su mediana. Evaluada en la grilla
        # del modelo, no punto por punto.
        dev_lo = mag_med2 - mag_hi2
        dev_hi = mag_med2 - mag_lo2
        # Residuos de los datos respecto a la mediana del modelo
        resid = obs_mag2 - np.interp(obs_phase2, phases2, mag_med2)
        # Datos primero (semi-transparentes)
        ax2.errorbar(
            obs_phase2,
            resid,
            yerr=obs_mag_err2,
            fmt=".k",
            alpha=0.6,
            zorder=1,
            ms=2,
            lw=0.8,
        )
        # Sombra encima de los datos
        ax2.fill_between(phases2, dev_lo, dev_hi, color="C0", alpha=0.4, zorder=2)
        ax2.axhline(0, color="C0", lw=1)
        ax2.set_ylabel("residuos")
        ax2.set_xlabel("fase")

    plt.tight_layout()
    if savefig:
        fig.savefig(savefig, dpi=150, bbox_inches="tight")
    plt.show()


# ── Generación de scripts ────────────────────────────────────────────────────


class _NumpyEncoder(json.JSONEncoder):
    def default(self, o):
        if hasattr(o, "item"):
            return o.item()
        return super().default(o)


def _write_mcmc_script(kwargs, script_path):
    """Serializa kwargs de run_mcmc sin pickle (npz + json)."""
    script_path = Path(script_path).resolve()
    npz_path = script_path.with_suffix(".npz")
    json_path = script_path.with_suffix(".json")
    pkg_parent = str(Path(__file__).resolve().parent.parent)
    python_bin = sys.executable

    # Guardar arrays en npz
    arrays = {
        "phases": kwargs["phases"],
        "obs_phase": kwargs["obs_data"]["phase"],
        "obs_mag": kwargs["obs_data"]["mag"],
        "obs_mag_err": kwargs["obs_data"]["mag_err"],
    }
    # Guardar priores como arrays
    priors = kwargs["priors"]
    for name, (mu, sigma) in priors.items():
        safe = name.replace(":", "_")
        arrays[f"prior_{safe}"] = np.array([mu, sigma])

    np.savez_compressed(npz_path, **arrays)

    resume_raw = kwargs.get("resume")
    if resume_raw is not None:
        if isinstance(resume_raw, dict):
            raise ValueError(
                "resume debe ser la ruta al archivo .npz, no el dict de resultado. "
                "Usá resume='mcmc_result.npz' en vez de resume=result."
            )
        resume_val = str(Path(resume_raw).resolve())
    else:
        resume_val = None

    meta = {
        "b_params": kwargs["b_params"],
        "lc_params": kwargs["lc_params"],
        "w_params": kwargs.get("w_params"),
        "wO_params": kwargs.get("wO_params"),
        "priors": priors,
        "bounds": kwargs.get("bounds", {}),
        "nwalkers": kwargs.get("nwalkers"),
        "nsteps": kwargs.get("nsteps", 2000),
        "thin": kwargs.get("thin", 1),
        "nthreads": kwargs.get("nthreads", 1),
        "outfile": kwargs.get("outfile"),
        "resume": resume_val,
        "save_interval": kwargs.get("save_interval"),
    }
    with open(json_path, "w") as f:
        json.dump(meta, f, cls=_NumpyEncoder, indent=2)

    script = (
        f"#!{python_bin}\n"
        f"import sys, json\n"
        f"import matplotlib; matplotlib.use('Agg')\n"
        f"import numpy as np\n"
        f"import multiprocessing\n"
        f"sys.path.insert(0, {pkg_parent!r})\n"
        f"from eclipwind.mcmc import run_mcmc\n"
        f"\n"
        f"if __name__ == '__main__':\n"
        f"    multiprocessing.freeze_support()\n"
        f"\n"
        f"    with open({str(json_path)!r}) as _f:\n"
        f"        _m = json.load(_f)\n"
        f"    _d = np.load({str(npz_path)!r})\n"
        f"\n"
        f"    _priors = {{n: tuple(_m['priors'][n]) for n in (_m.get('priors') or {{}})}}\n"
        f"    _bounds = {{n: tuple(v) for n, v in (_m.get('bounds') or {{}}).items()}}\n"
        f"    _obs = {{'phase': _d['obs_phase'], 'mag': _d['obs_mag'], 'mag_err': _d['obs_mag_err']}}\n"
        f"\n"
        f"    print('Priors:')\n"
        f"    for _n, (_mu, _sig) in _priors.items():\n"
        f"        print(f'  {{_n:12s}}  mu={{_mu:.4g}}  sigma={{_sig:.4g}}')\n"
        f"\n"
        f"    run_mcmc(\n"
        f"        _m['b_params'], _m['lc_params'], _priors, _d['phases'], _obs,\n"
        f"        w_params=_m['w_params'], wO_params=_m['wO_params'],\n"
        f"        bounds=_bounds,\n"
        f"        nwalkers=_m['nwalkers'], nsteps=_m['nsteps'],\n"
        f"        thin=_m['thin'],\n"
        f"        nthreads=_m['nthreads'], outfile=_m['outfile'],\n"
        f"        resume=_m['resume'],\n"
        f"        save_interval=_m['save_interval'],\n"
        f"    )\n"
    )
    with open(script_path, "w") as f:
        f.write(script)
    os.chmod(script_path, 0o755)
    return script_path


def run_script(script_path):
    """
    Lanza un script generado como proceso desconectado.

    Parameters
    ----------
    script_path : str or Path

    Returns
    -------
    subprocess.Popen
    """
    script_path = Path(script_path).resolve()
    log_path = script_path.with_suffix(".log")

    with open(log_path, "w") as log_f:
        proc = subprocess.Popen(
            [sys.executable, str(script_path)],
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    print(f"Lanzado PID {proc.pid}  →  log: {log_path}")
    return proc


# ── Control de corridas en segundo plano ────────────────────────────────────


def _proc_cmdline(pid):
    """``/proc/<pid>/cmdline`` como lista de strings (vacía si no se puede leer)."""
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            raw = f.read()
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return []
    return [a.decode("utf-8", "replace") for a in raw.split(b"\0") if a]


def _proc_stat(pid):
    """``/proc/<pid>/stat`` -> dict con ``state``, ``ppid``, ``pgrp``, ``session``."""
    try:
        with open(f"/proc/{pid}/stat", "r") as f:
            raw = f.read()
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None
    k = raw.rfind(")")
    if k < 0:
        return None
    fields = raw[k + 2:].split()
    if len(fields) < 4:
        return None
    return {
        "state": fields[0],
        "ppid": int(fields[1]),
        "pgrp": int(fields[2]),
        "session": int(fields[3]),
    }


def _proc_cwd(pid):
    """Working directory del proceso (o None si no se puede leer)."""
    try:
        return Path(os.readlink(f"/proc/{pid}/cwd")).resolve()
    except (FileNotFoundError, ProcessLookupError, PermissionError, OSError):
        return None


def _is_alive(pid):
    st = _proc_stat(pid)
    return st is not None and st["state"] != "Z"


def _ancestors(pid):
    """PIDs de los ancestros de ``pid`` (incluye el padre, abuelo, ...)."""
    out = set()
    seen = set()
    while pid > 1 and pid not in seen:
        seen.add(pid)
        st = _proc_stat(pid)
        if st is None:
            break
        pid = st["ppid"]
        out.add(pid)
    return out


def _descendants(pid, all_procs):
    """PIDs de todos los descendientes de ``pid`` según ``all_procs``."""
    children = {}
    for child, st in all_procs.items():
        children.setdefault(st["ppid"], []).append(child)
    out, stack = set(), [pid]
    while stack:
        for child in children.get(stack.pop(), []):
            if child not in out:
                out.add(child)
                stack.append(child)
    return out


def _is_python(cmdline):
    if not cmdline:
        return False
    exe = Path(cmdline[0]).name.lower()
    return exe.startswith("python") or exe.startswith("pypy")


def _script_paths(cmdline, cwd):
    """Rutas absolutas de los argumentos ``*.py`` de un proceso."""
    out = []
    for arg in cmdline[1:]:
        if not arg.endswith(".py"):
            continue
        p = Path(arg)
        if not p.is_absolute():
            if cwd is None:
                continue
            p = cwd / p
        try:
            out.append(p.resolve())
        except OSError:
            continue
    return out


def _collect_runs(script=None, directory=None):
    """Escanea ``/proc`` y devuelve (corridas, todos_los_procesos)."""
    if script is not None:
        p = Path(script)
        if not p.is_absolute() and directory is not None:
            p = Path(directory) / p
        target_script = p.resolve()
        target_dir = None
    else:
        target_script = None
        target_dir = (
            Path(directory).resolve() if directory is not None else Path.cwd().resolve()
        )

    excluded = {os.getpid()} | _ancestors(os.getpid())
    all_procs, matched = {}, []

    try:
        pids = [int(n) for n in os.listdir("/proc") if n.isdigit()]
    except OSError:
        pids = []

    for pid in pids:
        st = _proc_stat(pid)
        if st is None:
            continue
        all_procs[pid] = st
        if pid in excluded or st["state"] == "Z":
            continue
        cmd = _proc_cmdline(pid)
        if not _is_python(cmd):
            continue
        cwd = _proc_cwd(pid)
        paths = []
        for path in _script_paths(cmd, cwd):
            if target_script is not None:
                ok = path == target_script
            else:
                ok = (
                    path.parent == target_dir
                    and path.name.startswith("run_mcmc")
                    and path.suffix == ".py"
                )
            if ok:
                paths.append(path)
        if not paths:
            continue
        matched.append({
            "pid": pid,
            "script": str(paths[0]),
            "cmdline": " ".join(cmd),
            "pgrp": st["pgrp"],
            "session": st["session"],
            # El proceso principal es "python script.py"; el forkserver y los
            # workers usan "python -c ...", y se matan con el grupo.
            "main": "-c" not in cmd[1:],
            "ppid": st["ppid"],
        })
    matched.sort(key=lambda r: r["pid"])
    return matched, all_procs


def find_runs(script=None, directory=None, quiet=False):
    """
    Lista las corridas MCMC activas lanzadas con :func:`run_script`.

    Parameters
    ----------
    script : str or Path, optional
        Script puntual a buscar (p. ej. ``"run_mcmc.py"``). Si es relativo y
        se da ``directory``, se resuelve contra ese directorio.
    directory : str or Path, optional
        Directorio donde buscar scripts ``run_mcmc*.py`` (default: cwd).
    quiet : bool
        No imprimir el resumen (default: False).

    Returns
    -------
    list of dict
        Un dict por proceso con ``pid``, ``script``, ``cmdline``, ``pgrp``,
        ``session``, ``main`` y ``ppid``. Los ``worker`` son procesos del
        pool; se matan junto con el grupo del ``main``.
    """
    runs, _ = _collect_runs(script=script, directory=directory)
    if not quiet:
        if not runs:
            print("No hay corridas MCMC activas.")
        else:
            print(f"Corridas MCMC activas: {len(runs)} proceso(s)")
            for r in runs:
                kind = "script" if r["main"] else "worker"
                print(f"  PID {r['pid']:7d}  {kind:6s}  {r['script']}")
    return runs


def kill_runs(
    script=None,
    directory=None,
    sig=signal.SIGTERM,
    timeout=10.0,
    dry_run=False,
    quiet=False,
):
    """
    Mata corridas MCMC lanzadas con :func:`run_script`.

    Busca los procesos por su línea de comandos y mata el grupo de procesos
    completo (script + forkserver + workers), que es lo que evita dejar
    workers huérfanos. Nunca toca el proceso actual ni sus ancestros.

    Parameters
    ----------
    script : str or Path, optional
        Script puntual a matar. Si es ``None``, se matan los ``run_mcmc*.py``
        del directorio.
    directory : str or Path, optional
        Directorio a revisar (default: cwd).
    sig : signal.Signals
        Señal inicial (default: ``SIGTERM``). Si no terminan en ``timeout``
        segundos, se escala a ``SIGKILL``.
    timeout : float
        Segundos de espera antes de escalar a ``SIGKILL`` (default: 10).
    dry_run : bool
        Solo listar lo que se mataría, sin enviar señales.
    quiet : bool
        No imprimir el resumen.

    Returns
    -------
    list of int
        PIDs de los procesos a los que se les envió la señal (o que se
        habrían matado con ``dry_run``).
    """
    runs, all_procs = _collect_runs(script=script, directory=directory)
    if not runs:
        if not quiet:
            print("No hay corridas MCMC para matar.")
        return []

    matched_pids = {r["pid"] for r in runs}
    groups = {}
    for r in runs:
        groups.setdefault(r["pgrp"], []).append(r)

    own_pgrp = os.getpgrp()
    group_targets, pid_targets = set(), set()

    for pgid, members in groups.items():
        # Nunca matar nuestro propio grupo (shell / kernel de Jupyter).
        if pgid <= 1 or pgid == own_pgrp:
            pid_targets.update(r["pid"] for r in members)
            continue
        live_members = {
            pid for pid, st in all_procs.items()
            if st["pgrp"] == pgid and st["state"] != "Z"
        }
        if live_members and live_members <= matched_pids:
            group_targets.add(pgid)
        else:
            # Grupo compartido con procesos ajenos: matar solo lo identificado.
            for r in members:
                pid_targets.add(r["pid"])
                if r["main"]:
                    pid_targets.update(_descendants(r["pid"], all_procs) & matched_pids)

    pids = sorted(matched_pids | pid_targets)

    if dry_run:
        if not quiet:
            print(f"[dry-run] mataría {len(pids)} proceso(s): {pids}")
        return pids

    for pgid in sorted(group_targets):
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            pass
        except PermissionError as exc:
            if not quiet:
                print(f"  sin permiso para el grupo {pgid}: {exc}")
    for pid in sorted(pid_targets):
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            pass
        except PermissionError as exc:
            if not quiet:
                print(f"  sin permiso para PID {pid}: {exc}")

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not any(_is_alive(p) for p in pids):
            break
        time.sleep(0.1)

    alive = [p for p in pids if _is_alive(p)]
    if alive and sig != signal.SIGKILL:
        for pgid in sorted(group_targets):
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for pid in alive:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        time.sleep(0.2)
        alive = [p for p in pids if _is_alive(p)]

    if not quiet:
        print(f"Maté {len(pids)} proceso(s): {pids}")
        if alive:
            print(f"  ATENCIÓN: siguen vivos {alive}")
    return pids


def make_mcmc_script(
    b_params,
    lc_params,
    priors,
    phases,
    obs_data,
    w_params=None,
    wO_params=None,
    bounds=None,
    nwalkers=None,
    nsteps=2000,
    thin=1,
    nthreads=1,
    outfile=None,
    script_path="run_mcmc.py",
    run=False,
    resume=None,
    save_interval=None,
):
    """
    Genera un script Python listo para lanzar ``run_mcmc`` con nohup.

    Parameters
    ----------
    script_path : str
        Ruta del ``.py`` generado.
    run : bool
        Si True, lanza el script inmediatamente.

    Returns
    -------
    subprocess.Popen or None
    """
    # Si se reanuda sin outfile explícito, sobrescribir el mismo archivo
    if outfile is None and resume is not None:
        outfile = resume
    if outfile is None:
        outfile = "mcmc_result.npz"

    kwargs = {
        "b_params": b_params,
        "lc_params": lc_params,
        "priors": priors,
        "phases": phases,
        "obs_data": obs_data,
        "w_params": w_params,
        "wO_params": wO_params,
        "bounds": bounds,
        "nwalkers": nwalkers,
        "nsteps": nsteps,
        "thin": thin,
        "nthreads": nthreads,
        "outfile": outfile,
        "resume": resume,
        "save_interval": save_interval,
    }
    path = _write_mcmc_script(kwargs, script_path)
    log = path.with_suffix(".log")
    print(f"Script generado: {path}")
    print(f"Correr con:  nohup {sys.executable} {path} > {log} 2>&1 &")
    if run:
        return run_script(path)
