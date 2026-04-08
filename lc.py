"""
lc.py
-----
Cálculo de la curva de luz de un sistema binario.

Referencia: Antokhina (1988)
"""

import numpy as np

from .utils import (
    pi, sqrt,
    B, Dsqrt, cosgamma, eclip,
    kepler, tau, r2rA,
    Rsun,
)


def LC(binary, lc_params,
       phases=np.linspace(-0.5, 0.5, 65),
       w_params={"wind": False},
       wO_params={"wind": False}):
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
        - ``lmda``          : longitud de onda [µm * 10000]
        - ``beta1``, ``beta2`` : exponentes de oscurecimiento gravitacional
        - ``c1``, ``d1``    : coeficientes de oscurecimiento al limbo (primaria)
        - ``c2``, ``d2``    : coeficientes de oscurecimiento al limbo (secundaria)
        - ``l3``            : fracción de luz de tercera componente

    phases : array_like, optional
        Fases orbitales a calcular (default: 65 puntos en [-0.5, 0.5]).
    w_params : dict, optional
        Parámetros del viento de la secundaria (WR).
        ``{"wind": False}`` desactiva la absorción por viento.
    wO_params : dict, optional
        Parámetros del viento de la primaria (O).
        ``{"wind": False}`` desactiva la absorción por viento.

    Returns
    -------
    fluxes : ndarray
        Flujo normalizado en cada fase.
    """
    roche1 = binary.roche1
    roche2 = binary.roche2

    A1    = lc_params["A1"]
    A2    = lc_params["A2"]
    lmda  = lc_params["lmda"]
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
    f25 = binary.flux25(T1, T2, lmda, c1, d1, c2, d2, w_params, wO_params)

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

        dI1 = B(lmda, Tv1) * Dsqrt(cogamv1, c1, d1) * cogamv1 * dSv1
        dI2 = B(lmda, Tv2) * Dsqrt(cogamv2, c2, d2) * cogamv2 * dSv2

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

    # Normalización: flujo relativo + tercera luz
    fluxes = np.array(fluxes)
    fluxes /= f25
    fluxes += l3
    fluxes /= 1 + l3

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
    vinf = w_params["vinf"]
    Mp   = w_params["Mp"]
    beta = w_params.get("beta", 1)
    ze   = w_params.get("ze", 0.5)
    rWR  = roche2.Rp * binary.a * Rsun
 
    use_wO = wO_params["wind"]
    if use_wO:
        vinfO = wO_params["vinf"]
        MpO   = wO_params["Mp"]
        betaO = wO_params.get("beta", 1)
        zeO   = wO_params.get("ze", 1)
        rO    = roche1.Rp * binary.a * Rsun
 
    # --- Primaria ---
    for i in range(len(dI1)):
        pt  = np.array([xv1[i], yv1[i], zv1[i]])
        ptA = r2rA(pt, theta1, binary.irad, comp=1) * binary.a * Rsun
        if use_wO:
            ptAO = r2rA(pt, theta, binary.irad, comp=2) * binary.a * Rsun
            if ptAO[2] < 0:
                ptAO[2] = 0
            t = (tau(ptA, rWR, vinf, Mp, beta, ze)
                 + tau(ptAO, rO, vinfO, MpO, betaO, zeO))
        else:
            t = tau(ptA, rWR, vinf, Mp, beta, ze)
        dI1[i] *= np.exp(-t)
 
    # --- Secundaria ---
    for i in range(len(dI2)):
        pt  = np.array([xv2[i], yv2[i], zv2[i]])
        ptA = r2rA(pt, theta1, binary.irad, comp=2) * binary.a * Rsun
        if ptA[2] < 0:
            ptA[2] = 0
        if use_wO:
            ptAO = r2rA(pt, theta, binary.irad, comp=1) * binary.a * Rsun
            t = (tau(ptA, rWR, vinf, Mp, beta, ze)
                 + tau(ptAO, rO, vinfO, MpO, betaO, zeO))
        else:
            t = tau(ptA, rWR, vinf, Mp, beta, ze, sec=True)
        dI2[i] *= np.exp(-t)
 
    return dI1, dI2

# def _apply_wind(dI1, dI2,
#                 xv1, yv1, zv1,
#                 xv2, yv2, zv2,
#                 theta, theta1,
#                 binary, roche1, roche2,
#                 w_params, wO_params):
#     """
#     Aplica atenuación por scattering Thomson del viento estelar
#     a los elementos de flujo de ambas componentes.

#     Modifica ``dI1`` y ``dI2`` in-place y los retorna.
#     """
#     vinf = w_params["vinf"]
#     Mp   = w_params["Mp"]
#     beta = w_params.get("beta", 1)
#     ze   = w_params.get("ze", 0.5)
#     rWR  = roche2.Rp * binary.a * Rsun

#     use_wO = wO_params["wind"]
#     if use_wO:
#         vinfO = wO_params["vinf"]
#         MpO   = wO_params["Mp"]
#         betaO = wO_params.get("beta", 1)
#         zeO   = wO_params.get("ze", 1)
#         rO    = roche1.Rp * binary.a * Rsun

#     # --- Primaria ---
#     for i in range(len(dI1)):
#         pt  = np.array([xv1[i], yv1[i], zv1[i]])
#         ptA = r2rA(pt, theta1, binary.irad, comp=1) * binary.a * Rsun
#         rinf = 5 * binary.a * Rsun
#         if use_wO:
#             ptAO = r2rA(pt, theta, binary.irad, comp=2) * binary.a * Rsun
#             if ptAO[2] < 0:
#                 ptAO[2] = 0
#             t = (tau(ptA, rWR, rinf, vinf, Mp, beta, ze)
#                  + tau(ptAO, rO, rinf, vinfO, MpO, betaO, zeO))
#         else:
#             t = tau(ptA, rWR, rinf, vinf, Mp, beta, ze)
#         dI1[i] *= np.exp(-t)

#     # --- Secundaria ---
#     for i in range(len(dI2)):
#         pt  = np.array([xv2[i], yv2[i], zv2[i]])
#         ptA = r2rA(pt, theta1, binary.irad, comp=2) * binary.a * Rsun
#         rinf = 4 * binary.a * Rsun
#         if ptA[2] < 0:
#             ptA[2] = 0
#         if use_wO:
#             ptAO = r2rA(pt, theta, binary.irad, comp=1) * binary.a * Rsun
#             t = (tau(ptA, rWR, rinf, vinf, Mp, beta, ze)
#                  + tau(ptAO, rO, rinf, vinfO, MpO, betaO, zeO))
#         else:
#             t = tau(ptA, rWR, rinf, vinf, Mp, beta, ze, sec=True)
#         dI2[i] *= np.exp(-t)

#     return dI1, dI2
