"""
binary.py
---------
Sistema binario de dos estrellas con lóbulos de Roche.

Referencia: Antokhina (1988)
"""

import numpy as np

from .utils import (
    pi, sqrt,
    B, Dsqrt, cosgamma,
    tau, r2rA,
    Rsun,
)
from .roche import Roche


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
        - ``a``      : semieje mayor [Rsun]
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
        self.p     = params["p"]
        self.q     = params["q"]
        self.a     = params["a"]
        self.irad  = params["incl"] * pi / 180
        self.e     = params["e"]
        self.omega = params["omega"]
        self.mu1   = params["mu1"]
        self.mu2   = params["mu2"]
        self.Teff1 = params["Teff1"]
        self.Teff2 = params["Teff2"]
        self.N1    = params["N1"]
        self.N2    = params["N2"]

        if self.e == 0:
            D = 1
            self.roche1 = Roche(self.q,       self.mu1, D, self.N1)
            self.roche2 = Roche(1 / self.q,   self.mu2, D, self.N2)

    # ------------------------------------------------------------------
    # Flujo en cuadratura (fase 0.25)
    # ------------------------------------------------------------------

    def flux25(self, T1, T2, lmda, c1, d1, c2, d2,
               w_params, wO_params):
        """
        Flujo total en la fase 0.25 (cuadratura), usado como referencia
        de normalización en la curva de luz.

        Parameters
        ----------
        T1, T2 : ndarray
            Distribución de temperaturas sobre roche1 y roche2.
        lmda : float
            Longitud de onda [µm * 10000].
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

        dI1 = B(lmda, Tv1) * Dsqrt(cogamv1, c1, d1) * cogamv1 * dSv1
        dI2 = B(lmda, Tv2) * Dsqrt(cogamv2, c2, d2) * cogamv2 * dSv2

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
        vinf = w_params["vinf"]
        Mp   = w_params["Mp"]
        beta = w_params.get("beta", 1)
        ze   = w_params.get("ze", 0.5)
        rWR  = self.roche2.Rp * self.a * Rsun
 
        use_wO = wO_params["wind"]
        if use_wO:
            vinfO = wO_params["vinf"]
            MpO   = wO_params["Mp"]
            betaO = wO_params.get("beta", 1)
            zeO   = wO_params.get("ze", 1)
            rO    = self.roche1.Rp * self.a * Rsun
 
        # --- Primaria ---
        for i in range(len(dI1)):
            pt  = np.array([xv1[i], yv1[i], zv1[i]])
            ptA = r2rA(pt, -pi / 2, self.irad, comp=1) * self.a * Rsun
            if use_wO:
                ptAO = r2rA(pt, pi / 2, self.irad, comp=2) * self.a * Rsun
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
            ptA = r2rA(pt, -pi / 2, self.irad, comp=2) * self.a * Rsun
            if ptA[2] < 0:
                ptA[2] = 0
            if use_wO:
                ptAO = r2rA(pt, pi / 2, self.irad, comp=1) * self.a * Rsun
                t = (tau(ptA, rWR, vinf, Mp, beta, ze)
                     + tau(ptAO, rO, vinfO, MpO, betaO, zeO))
            else:
                t = tau(ptA, rWR, vinf, Mp, beta, ze, sec=True)
            dI2[i] *= np.exp(-t)
 
        return dI1, dI2

    # def _apply_wind_attenuation_q25(self, dI1, dI2,
    #                                 xv1, yv1, zv1,
    #                                 xv2, yv2, zv2,
    #                                 w_params, wO_params):
    #     """Aplica atenuación por viento estelar en la fase de cuadratura."""
    #     vinf = w_params["vinf"]
    #     Mp   = w_params["Mp"]
    #     beta = w_params.get("beta", 1)
    #     ze   = w_params.get("ze", 0.5)
    #     rWR  = self.roche2.Rp * self.a * Rsun

    #     use_wO = wO_params["wind"]
    #     if use_wO:
    #         vinfO = wO_params["vinf"]
    #         MpO   = wO_params["Mp"]
    #         betaO = wO_params.get("beta", 1)
    #         zeO   = wO_params.get("ze", 1)
    #         rO    = self.roche1.Rp * self.a * Rsun
    #         rinf  = 4 * self.a * Rsun

    #     # --- Primaria ---
    #     for i in range(len(dI1)):
    #         pt  = np.array([xv1[i], yv1[i], zv1[i]])
    #         ptA = r2rA(pt, -pi / 2, self.irad, comp=1) * self.a * Rsun
    #         rinf = 4 * self.a * Rsun
    #         if use_wO:
    #             ptAO = r2rA(pt, pi / 2, self.irad, comp=2) * self.a * Rsun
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
    #         ptA = r2rA(pt, -pi / 2, self.irad, comp=2) * self.a * Rsun
    #         rinf = 4 * self.a * Rsun
    #         if ptA[2] < 0:
    #             ptA[2] = 0
    #         if use_wO:
    #             ptAO = r2rA(pt, pi / 2, self.irad, comp=1) * self.a * Rsun
    #             t = (tau(ptA, rWR, rinf, vinf, Mp, beta, ze)
    #                  + tau(ptAO, rO, rinf, vinfO, MpO, betaO, zeO))
    #         else:
    #             t = tau(ptA, rWR, rinf, vinf, Mp, beta, ze, sec=True)
    #         dI2[i] *= np.exp(-t)

    #     return dI1, dI2
