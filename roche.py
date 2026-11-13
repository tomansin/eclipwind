"""
roche.py
--------
Modelo de lóbulo de Roche para una componente de un sistema binario.

Referencias
-----------
Kopal (1959)              Potencial de Roche en el sistema co-rotante.
Antokhina (1988)          Discretización de la superficie de Roche en
                          elementos de área, cálculo de la gravedad
                          superficial y del flujo por elemento.
Antokhina (1996)          Lóbulo crítico, radio polar y factor de llenado μ.
von Zeipel (1924)         Oscurecimiento gravitacional (ley de von Zeipel).
"""

import numpy as np
from scipy.optimize import newton

from .utils import (
    DomgDx,
    DomgDy,
    DomgDz,
    cos,
    omg,
    omgcuad,
    pi,
    sigmaB,
    sin,
    sqrt,
)


class Roche:
    """
    Superficie equipotencial de Roche para una componente binaria.

    La superficie se discretiza en una grilla de elementos de área (dS),
    sobre cada uno de los cuales se calculan: posición, normal exterior,
    gravedad superficial y temperatura efectiva (con y sin reflexión).

    Parameters
    ----------
    q : float
        Razón de masas M2/M1.
    mu : float
        Factor de llenado del lóbulo de Roche (0 < mu <= 1).
        mu=1 corresponde al lóbulo crítico.
    D : float, optional
        Separación orbital normalizada (default: 1 para órbita circular).
    N : int, optional
        Resolución angular de la grilla (default: 20).

    Attributes
    ----------
    Rl1_cr : float
        Radio al punto de Lagrange L1.
    Rp_cr : float
        Radio polar del lóbulo crítico.
    Rp : float
        Radio polar de esta superficie (= Rp_cr * mu).
    omg : float
        Valor del potencial de Roche en la superficie.
    x, y, z : ndarray
        Coordenadas cartesianas de cada elemento de superficie.
    l, m, n : ndarray
        Componentes de la normal exterior en cada elemento.
    g : ndarray
        Módulo de la gravedad superficial en cada elemento.
    dS : ndarray
        Área de cada elemento de superficie.
    """

    def __init__(self, q, mu, D=1, N=20):
        self.q = q
        self.mu = mu
        self.D = D
        self.N = N

        self._compute_critical_roche()
        self._discretize_surface()

    # ------------------------------------------------------------------
    # Construcción de la superficie
    # ------------------------------------------------------------------

    def _compute_critical_roche(self):
        """Calcula el lóbulo crítico y el potencial de la superficie."""
        Rl1_cr = newton(DomgDx, 0.01, args=(0, 0, self.q, self.D))
        omg_cr = omgcuad(Rl1_cr, 0, 0, self.q, self.D)
        Rp_cr = newton(omg, Rl1_cr, args=(self.q, 0, 1, self.D, omg_cr))

        self.Rl1_cr = Rl1_cr
        self.Rp_cr = Rp_cr
        self.Rp = Rp_cr * self.mu
        self.omg = omg(self.Rp, self.q, 0, 1, D=self.D)

    def _discretize_surface(self):
        """Genera la grilla de elementos de superficie sobre el lóbulo de Roche.

        El bucle externo recorre los N anillos de latitud (etas). Para cada anillo
        se calculan todos los Mk elementos azimutalles en paralelo con NumPy:
        newton acepta arrays, y las derivadas del potencial ya son vectorizadas.
        """
        N = self.N
        q = self.q
        D = self.D
        omg0 = self.omg
        Rp = self.Rp

        ks = np.arange(1, N + 1)
        etas = pi * (ks - 0.5) / N
        deta = pi / N

        chunks = []  # cada elemento es un dict con arrays del anillo

        for eta in etas:
            Mk = 1 + int(1.3 * N * sin(eta))
            js = np.arange(1, Mk + 1)
            phis = 2 * pi * (js - 0.5) / Mk
            dphi = 2 * pi / Mk

            ldar = cos(eta)                    # escalar, igual para todo el anillo
            mur = sin(eta) * cos(phis)         # (Mk,)
            nur = sin(eta) * sin(phis)         # (Mk,)

            # Resolver omg(r) = 0 para todos los phis del anillo a la vez
            r = newton(omg, np.full(Mk, Rp), args=(q, ldar, nur, D, omg0))

            x = r * ldar
            y = r * mur
            z = r * nur

            gx = DomgDx(x, y, z, q, D)
            gy = DomgDy(x, y, z, q, D)
            gz = DomgDz(x, y, z, q, D)
            g  = np.sqrt(gx**2 + gy**2 + gz**2)

            gl = -gx / g
            gm = -gy / g
            gn = -gz / g

            dS = r**2 * sin(eta) * deta * dphi / (ldar * gl + mur * gm + nur * gn)

            chunks.append({
                "ldar": np.full(Mk, ldar),
                "mur": mur, "nur": nur, "r": r,
                "x": x, "y": y, "z": z,
                "l": gl, "m": gm, "n": gn,
                "g": g, "dS": dS,
            })

        self.ldar = np.concatenate([c["ldar"] for c in chunks])
        self.mur  = np.concatenate([c["mur"]  for c in chunks])
        self.nur  = np.concatenate([c["nur"]  for c in chunks])
        self.r    = np.concatenate([c["r"]    for c in chunks])
        self.x    = np.concatenate([c["x"]    for c in chunks])
        self.y    = np.concatenate([c["y"]    for c in chunks])
        self.z    = np.concatenate([c["z"]    for c in chunks])
        self.l    = np.concatenate([c["l"]    for c in chunks])
        self.m    = np.concatenate([c["m"]    for c in chunks])
        self.n    = np.concatenate([c["n"]    for c in chunks])
        self.g    = np.concatenate([c["g"]    for c in chunks])
        self.dS   = np.concatenate([c["dS"]   for c in chunks])

    # ------------------------------------------------------------------
    # Temperatura
    # ------------------------------------------------------------------

    def calc_T0(self, Teff, beta):
        """
        Temperatura gravitacional (ley de von Zeipel), sin reflexión.

        T0_i = Teff * (g_i / <g>)^beta

        Referencia: von Zeipel (1924).

        Parameters
        ----------
        Teff : float
            Temperatura efectiva media [K].
        beta : float
            Exponente de oscurecimiento gravitacional (0.08–0.25).

        Returns
        -------
        T0 : ndarray
            Temperatura en cada elemento de superficie [K].
        """
        return Teff * (self.g / self.g.mean()) ** beta

    def calc_L0(self, Teff, beta):
        """
        Luminosidad bolométrica total sin reflexión.

        Parameters
        ----------
        Teff : float
            Temperatura efectiva media [K].
        beta : float
            Exponente de oscurecimiento gravitacional.

        Returns
        -------
        L0 : float
            Luminosidad total [unidades internas].
        """
        T0 = self.calc_T0(Teff, beta)
        return (sigmaB * T0**4 * self.dS).sum()

    def calc_T(self, Teff, beta, A, L2):
        """
        Temperatura con efecto de reflexión/irradiación por la compañera.

        T_i = [ T0_i^4 + A * cos(alpha_i) * L2 / (4*pi*rho_i^2*sigma) ]^(1/4)

        Solo se aplica la corrección en elementos con cos(alpha) > 0
        (cara iluminada por la compañera ubicada en x = D).

        Parameters
        ----------
        Teff : float
            Temperatura efectiva media [K].
        beta : float
            Exponente de oscurecimiento gravitacional.
        A : float
            Albedo de reflexión (0–1).
        L2 : float
            Luminosidad de la compañera [unidades internas].

        Returns
        -------
        T : ndarray
            Temperatura corregida en cada elemento [K].
        """
        T = self.calc_T0(Teff, beta)

        rho = sqrt(self.D**2 + self.r**2 - 2 * self.r * self.ldar * self.D)
        coalfa = (1 / rho) * (
            self.l * (self.D - self.ldar * self.r)
            - self.r * (self.mur * self.m + self.nur * self.n)
        )

        illuminated = coalfa > 0
        T[illuminated] = sqrt(sqrt(
            T[illuminated]**4
            + A * coalfa[illuminated] * L2 / (4 * pi * rho[illuminated]**2 * sigmaB)
        ))

        return T
