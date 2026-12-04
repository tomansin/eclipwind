"""
lc.py
-----
Cálculo de la curva de luz de un sistema binario.

Referencias
-----------
Antokhina (1988)          Síntesis de la curva de luz en el modelo de Roche:
                          integración del flujo sobre los elementos de
                          superficie visibles, oscurecimiento al limbo y
                          gravitacional, efecto de reflexión y luz de tercera
                          componente.
Antokhina et al. (2013)   Contribución de la absorción en el viento estelar
                          al flujo de cada elemento de superficie.
"""

import numpy as np

from .passbands import resolve_lc_params
from .utils import (
    Dsqrt,
    Rsun,
    cosgamma,
    eclip,
    kepler,
    pi,
    r2rA,
    tau,
)


def LC(binary, lc_params,
       phases=None,
       w_params=None,
       wO_params=None):
    """
    Calcula la curva de luz normalizada de un sistema binario.

    El flujo en cada fase se normaliza al flujo en cuadratura (fase 0.25)
    y se corrige por la luz de tercera componente ``l3``.

    Parameters
    ----------
    binary : Binary
        Sistema binario ya inicializado.
    lc_params : dict
        Parámetros fotométricos:

        - ``A1``, ``A2``    : albedos de reflexión de primaria y secundaria
        - ``passband``      : banda fotométrica: ``"TESS"``, ``"GaiaG"``,
          ``"GaiaBP"`` o ``"GaiaRP"``
        - ``beta1``, ``beta2`` : exponentes de oscurecimiento gravitacional
        - ``c1``, ``d1``    : coeficientes de oscurecimiento al limbo (primaria)
        - ``c2``, ``d2``    : coeficientes de oscurecimiento al limbo (secundaria)
        - ``l3``            : fracción de luz de tercera componente respecto del
          flujo total (equivale a ``l3_frac`` de PHOEBE; 0 ≤ l3 < 1)

    phases : array_like, optional
        Fases orbitales a calcular (default: 65 puntos en [-0.5, 0.5]).
    w_params : dict, optional
        Parámetros del viento de la secundaria (WR). Default: ``{"wind": False}``.
    wO_params : dict, optional
        Parámetros del viento de la primaria (O). Default: ``{"wind": False}``.

    Returns
    -------
    fluxes : ndarray
        Flujo normalizado en cada fase.
    """
    if phases is None:
        phases = np.linspace(-0.5, 0.5, 65)
    if w_params is None:
        w_params = {"wind": False}
    if wO_params is None:
        wO_params = {"wind": False}

    roche1 = binary.roche1
    roche2 = binary.roche2

    A1    = lc_params["A1"]
    A2    = lc_params["A2"]
    bp    = resolve_lc_params(lc_params)
    beta1 = lc_params["beta1"]
    beta2 = lc_params["beta2"]
    c1, d1 = lc_params["c1"], lc_params["d1"]
    c2, d2 = lc_params["c2"], lc_params["d2"]
    l3    = lc_params["l3"]

    # Luminosidades y distribuciones de temperatura
    L1 = roche1.calc_L0(binary.Teff1, beta1)
    L2 = roche2.calc_L0(binary.Teff2, beta2)
    T1 = roche1.calc_T(binary.Teff1, beta1, A1, L2)
    T2 = roche2.calc_T(binary.Teff2, beta2, A2, L1)

    # Flujo de referencia en cuadratura
    f25 = binary.flux25(T1, T2, bp, c1, d1, c2, d2, w_params, wO_params)

    fluxes = []

    for phase in phases:
        # Ángulos orbitales (secundaria y primaria como observadores)
        theta,  _ = kepler(phase - 0.0, binary.e, binary.omega)
        theta1, _ = kepler(phase - 0.5, binary.e, binary.omega)

        # Elementos visibles
        cogam1 = cosgamma(theta1, binary.irad, roche1.l, roche1.m, roche1.n)
        cogam2 = cosgamma(theta,  binary.irad, roche2.l, roche2.m, roche2.n)

        vis1 = cogam1 > 0
        vis2 = cogam2 > 0

        xv1, yv1, zv1 = roche1.x[vis1], roche1.y[vis1], roche1.z[vis1]
        dSv1, Tv1, cogamv1 = roche1.dS[vis1], T1[vis1], cogam1[vis1]

        xv2, yv2, zv2 = roche2.x[vis2], roche2.y[vis2], roche2.z[vis2]
        dSv2, Tv2, cogamv2 = roche2.dS[vis2], T2[vis2], cogam2[vis2]

        # Eclipse fotosférico de la primaria (secundaria la tapa)
        if -pi / 2 <= theta <= pi / 2:
            # Transformar puntos visibles de roche2 al frame de roche1: (D-x2, -y2, z2)
            xB = roche2.D - xv2
            yB = -yv2
            zB = zv2
            mask1 = eclip(theta1, binary.irad, xv1, yv1, zv1, xB, yB, zB) == 1
            xv1, yv1, zv1 = xv1[mask1], yv1[mask1], zv1[mask1]
            dSv1, Tv1, cogamv1 = dSv1[mask1], Tv1[mask1], cogamv1[mask1]

        # Eclipse fotosférico de la secundaria (primaria la tapa)
        if theta < -pi / 2 or theta > pi / 2:
            # Transformar puntos visibles de roche1 al frame de roche2: (D-x1, -y1, z1)
            xB = roche1.D - xv1
            yB = -yv1
            zB = zv1
            mask2 = eclip(theta, binary.irad, xv2, yv2, zv2, xB, yB, zB) == 1
            xv2, yv2, zv2 = xv2[mask2], yv2[mask2], zv2[mask2]
            dSv2, Tv2, cogamv2 = dSv2[mask2], Tv2[mask2], cogamv2[mask2]

        dI1 = bp.intensity(Tv1) * Dsqrt(cogamv1, c1, d1) * cogamv1 * dSv1
        dI2 = bp.intensity(Tv2) * Dsqrt(cogamv2, c2, d2) * cogamv2 * dSv2

        # Atenuación por viento estelar
        if w_params["wind"]:
            dI1, dI2 = _apply_wind(
                dI1, dI2,
                xv1, yv1, zv1,
                xv2, yv2, zv2,
                theta, theta1,
                binary, roche1, roche2,
                w_params, wO_params,
            )

        fluxes.append(dI1.sum() + dI2.sum())

    # Normalización: flujo relativo + tercera luz (l3 = l3_frac de PHOEBE)
    fluxes = np.array(fluxes)
    fluxes /= f25
    fluxes = (1.0 - l3) * fluxes + l3

    return fluxes


# ----------------------------------------------------------------------
# Función auxiliar privada: atenuación por viento en la LC
# ----------------------------------------------------------------------

def _apply_wind(dI1, dI2,
                xv1, yv1, zv1,
                xv2, yv2, zv2,
                theta, theta1,
                binary, roche1, roche2,
                w_params, wO_params):
    """
    Aplica atenuación por scattering Thomson del viento estelar
    a los elementos de flujo de ambas componentes.
 
    Modifica ``dI1`` y ``dI2`` in-place y los retorna.
    """
    vinf = w_params.get("vinf", 1000.0)
    Mp   = (10 ** w_params["logQ"] * vinf
            if "logQ" in w_params else 10 ** w_params["logMp"])
    beta = w_params.get("beta", 1)
    ze   = w_params.get("ze", 0.5)
    rWR  = roche2.Rp * binary.a * Rsun

    use_wO = wO_params["wind"]
    vinfO = 1000.0
    MpO = 0.0
    betaO = 1
    zeO = 1.0
    rO = 0.0
    if use_wO:
        vinfO = wO_params.get("vinf", 1000.0)
        MpO   = (10 ** wO_params["logQ"] * vinfO
                 if "logQ" in wO_params else 10 ** wO_params["logMp"])
        betaO = wO_params.get("beta", 1)
        zeO   = wO_params.get("ze", 1)
        rO    = roche1.Rp * binary.a * Rsun
 
    # --- Primaria (batch) ---
    pts1 = np.array([xv1, yv1, zv1])                                    # (3, N1)
    ptA1 = r2rA(pts1, theta1, binary.irad, comp=1) * binary.a * Rsun
    if use_wO:
        ptAO1 = r2rA(pts1, theta, binary.irad, comp=2) * binary.a * Rsun
        ptAO1[2] = np.maximum(ptAO1[2], 0)
        t1 = (tau(ptA1, rWR, vinf, Mp, beta, ze)
              + tau(ptAO1, rO, vinfO, MpO, betaO, zeO))
    else:
        t1 = tau(ptA1, rWR, vinf, Mp, beta, ze)
    dI1 *= np.exp(-t1)

    # --- Secundaria (batch) ---
    pts2 = np.array([xv2, yv2, zv2])                                    # (3, N2)
    ptA2 = r2rA(pts2, theta1, binary.irad, comp=2) * binary.a * Rsun
    ptA2[2] = np.maximum(ptA2[2], 0)
    if use_wO:
        ptAO2 = r2rA(pts2, theta, binary.irad, comp=1) * binary.a * Rsun
        t2 = (tau(ptA2, rWR, vinf, Mp, beta, ze)
              + tau(ptAO2, rO, vinfO, MpO, betaO, zeO))
    else:
        t2 = tau(ptA2, rWR, vinf, Mp, beta, ze, sec=True)
    dI2 *= np.exp(-t2)

    return dI1, dI2