"""
binary.py
---------
Sistema binario de dos estrellas con lóbulos de Roche.

Referencias
-----------
Antokhina (1988)          Geometría de Roche, construcción de las superficies
                          de las componentes y flujo de referencia en
                          cuadratura (fase 0.25).
Antokhina (1996)          Definición del factor de llenado del lóbulo crítico
                          (μ) y de la separación orbital normalizada D.
Antokhina et al. (2013)   Atenuación del flujo por absorción en el viento
                          estelar (profundidad óptica y geometría del viento).
"""

import numpy as np

from .roche import Roche
from .utils import (
    Dsqrt,
    Rsun,
    cosgamma,
    pi,
    r2rA,
    tau,
)


class Binary:
    """
    Sistema binario de dos componentes con lóbulos de Roche.

    Construye ambas superficies de Roche y expone el método ``flux25``
    para calcular el flujo en la fase 0.25 (cuadratura).

    Parameters
    ----------
    params : dict
        Diccionario con los parámetros del sistema:

        - ``p``      : período orbital [días]
        - ``q``      : razón de masas M2/M1
        - ``a``      : semieje mayor [Rsun]  (usar ``asini`` como alternativa)
        - ``asini``  : proyección a·sin(i) [Rsun]; si se provee, ``a`` se deriva
                       automáticamente de ``asini`` e ``incl``. Útil para
                       mantener ``a·sin(i)`` fijo al variar ``incl`` en una grilla.
        - ``incl``   : inclinación orbital [grados]
        - ``e``      : excentricidad
        - ``omega``  : argumento del periastro [rad]
        - ``mu1``    : factor de llenado de la primaria
        - ``mu2``    : factor de llenado de la secundaria
        - ``Teff1``  : temperatura efectiva de la primaria [K]
        - ``Teff2``  : temperatura efectiva de la secundaria [K]
        - ``N1``     : resolución de la grilla de la primaria
        - ``N2``     : resolución de la grilla de la secundaria

    Attributes
    ----------
    roche1 : Roche
        Lóbulo de Roche de la primaria.
    roche2 : Roche
        Lóbulo de Roche de la secundaria.
    """

    def __init__(self, params):
        self.p    = params["p"]
        self.q    = params["q"]
        self.irad = params["incl"] * pi / 180

        if "asini" in params:
            self.a = params["asini"] / np.sin(self.irad)
        else:
            self.a = params["a"]
        self.e     = params["e"]
        self.omega = params["omega"]
        self.mu1   = params["mu1"]
        self.mu2   = params["mu2"]
        self.Teff1 = params["Teff1"]
        self.Teff2 = params["Teff2"]
        self.N1    = params["N1"]
        self.N2    = params["N2"]

        if self.e != 0:
            raise NotImplementedError(
                f"Órbitas excéntricas (e={self.e}) no están implementadas. "
                "Solo se admite e=0."
            )

        D = 1
        self.roche1 = Roche(self.q,     self.mu1, D, self.N1)
        self.roche2 = Roche(1 / self.q, self.mu2, D, self.N2)

    # ------------------------------------------------------------------
    # Flujo en cuadratura (fase 0.25)
    # ------------------------------------------------------------------

    def flux25(self, T1, T2, bandpass, c1, d1, c2, d2,
               w_params, wO_params):
        """
        Flujo total en la fase 0.25 (cuadratura), usado como referencia
        de normalización en la curva de luz.

        Parameters
        ----------
        T1, T2 : ndarray
            Distribución de temperaturas sobre roche1 y roche2.
        bandpass : Bandpass
            Banda fotométrica; se usa ``bandpass.intensity(T)`` para obtener
            la intensidad integrada sobre el filtro.
        c1, d1 : float
            Coeficientes de oscurecimiento al limbo de la primaria.
        c2, d2 : float
            Coeficientes de oscurecimiento al limbo de la secundaria.
        w_params : dict
            Parámetros del viento de la secundaria (WR).
            Clave ``"wind": bool`` activa/desactiva la absorción.
        wO_params : dict
            Parámetros del viento de la primaria (O).
            Clave ``"wind": bool`` activa/desactiva la absorción.

        Returns
        -------
        float
            Flujo total en cuadratura [unidades internas].
        """
        cogam1 = cosgamma(-pi / 2, self.irad,
                          self.roche1.l, self.roche1.m, self.roche1.n)
        cogam2 = cosgamma( pi / 2, self.irad,
                          self.roche2.l, self.roche2.m, self.roche2.n)

        # Elementos visibles de cada componente
        vis1 = cogam1 > 0
        vis2 = cogam2 > 0

        dSv1    = self.roche1.dS[vis1]
        Tv1     = T1[vis1]
        cogamv1 = cogam1[vis1]
        xv1, yv1, zv1 = self.roche1.x[vis1], self.roche1.y[vis1], self.roche1.z[vis1]

        dSv2    = self.roche2.dS[vis2]
        Tv2     = T2[vis2]
        cogamv2 = cogam2[vis2]
        xv2, yv2, zv2 = self.roche2.x[vis2], self.roche2.y[vis2], self.roche2.z[vis2]

        dI1 = bandpass.intensity(Tv1) * Dsqrt(cogamv1, c1, d1) * cogamv1 * dSv1
        dI2 = bandpass.intensity(Tv2) * Dsqrt(cogamv2, c2, d2) * cogamv2 * dSv2

        if w_params["wind"]:
            dI1, dI2 = self._apply_wind_attenuation_q25(
                dI1, dI2,
                xv1, yv1, zv1,
                xv2, yv2, zv2,
                w_params, wO_params,
            )

        return dI1.sum() + dI2.sum()

    # ------------------------------------------------------------------
    # Atenuación por viento (cuadratura)
    # ------------------------------------------------------------------
    
    def _apply_wind_attenuation_q25(self, dI1, dI2,
                                xv1, yv1, zv1,
                                xv2, yv2, zv2,
                                w_params, wO_params):
        """Aplica atenuación por viento estelar en la fase de cuadratura."""
        vinf = w_params.get("vinf", 1000.0)
        Mp   = (10 ** w_params["logQ"] * vinf
                if "logQ" in w_params else 10 ** w_params["logMp"])
        beta = w_params.get("beta", 1)
        ze   = w_params.get("ze", 0.5)
        rWR  = self.roche2.Rp * self.a * Rsun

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
            rO    = self.roche1.Rp * self.a * Rsun
 
        # --- Primaria (batch) ---
        pts1 = np.array([xv1, yv1, zv1])                                    # (3, N1)
        ptA1 = r2rA(pts1, -pi / 2, self.irad, comp=1) * self.a * Rsun
        if use_wO:
            ptAO1 = r2rA(pts1, pi / 2, self.irad, comp=2) * self.a * Rsun
            ptAO1[2] = np.maximum(ptAO1[2], 0)
            t1 = (tau(ptA1, rWR, vinf, Mp, beta, ze)
                  + tau(ptAO1, rO, vinfO, MpO, betaO, zeO))
        else:
            t1 = tau(ptA1, rWR, vinf, Mp, beta, ze)
        dI1 *= np.exp(-t1)

        # --- Secundaria (batch) ---
        pts2 = np.array([xv2, yv2, zv2])                                    # (3, N2)
        ptA2 = r2rA(pts2, -pi / 2, self.irad, comp=2) * self.a * Rsun
        ptA2[2] = np.maximum(ptA2[2], 0)
        if use_wO:
            ptAO2 = r2rA(pts2, pi / 2, self.irad, comp=1) * self.a * Rsun
            t2 = (tau(ptA2, rWR, vinf, Mp, beta, ze)
                  + tau(ptAO2, rO, vinfO, MpO, betaO, zeO))
        else:
            t2 = tau(ptA2, rWR, vinf, Mp, beta, ze, sec=True)
        dI2 *= np.exp(-t2)

        return dI1, dI2