"""
passbands.py
------------
Integración de la curva de luz sobre un bandpass fotométrico.

El modelo antes evaluaba la intensidad específica monocromática en una
longitud de onda central (``lc_params["lmda"]``). Con este módulo se integra
el factor de Planck sobre la curva de respuesta real del filtro, de modo que
el flujo modelado corresponde a una magnitud de banda y no a una monocromática.

El flujo integrado usa **conteo de fotones** (CCD, como TESS y Gaia):

    I(T) = ∫ R(λ) · λ⁻⁴ / (exp(hc/λkT) - 1) dλ

El factor λ⁻⁴ combina el λ⁻⁵ de Planck con el factor λ de la energía de cada
fotón. Los cero-puntos del sistema no se usan: las curvas de luz del modelo
están normalizadas, así que sólo importan los coeficientes relativos.

Los coeficientes de oscurecimiento al limbo ``(c, d)`` siguen siendo constantes
con la longitud de onda (no se integran sobre el filtro); ver la documentación
de ``lc.py``.

Referencias
-----------
Riello et al. (2021)   Curvas de respuesta y puntos cero de los bandpass de
                       Gaia EDR3 (G, BP, RP), en ``passbands/``. El ``ReadMe``
                       del directorio trae el bibcode y el DOI.
Ricker et al. (2015)   Respuesta espectral de TESS (600-1000 nm), en
                       ``passbands/``. El archivo es la versión 2.0 de la
                       función de respuesta del POC de TESS (R. Vanderspek,
                       Kavli/MIT), 2020/07/30.
Ricker et al. (2016)   Descripción de la misión y del pipeline de TESS, para
                       citar cuando se usan los datos y no sólo el filtro.

Las curvas de respuesta son relativas (sin cero punto). El flujo del modelo
se normaliza a la cuadratura, así que no hace falta calibración de banda.
"""

from functools import cache
from pathlib import Path

import numpy as np

# Constantes de SI (las de utils.py vienen "escaladas", sin potencias de 10,
# y están ajustadas para la monocromática; acá necesitamos SI directo).
_H = 6.62607015e-34  # J s   (Constante de Planck)
_C = 2.99792458e8  # m/s   (Velocidad de la luz)
_KB = 1.380649e-23  # J/K   (Constante de Boltzmann)
_HC = _H * _C

# Raíz del directorio que contiene la carpeta passbands/
_BANDS_DIR = Path(__file__).resolve().parent / "passbands"

# Bandas disponibles -> (archivo relativo, columna de respuesta)
BANDS = {
    "TESS": ("TESS/tess-response-function-v2.0.csv", 1),
    "GaiaG": ("GaiaEDR3_passbands_zeropoints_version2/passband.dat", 1),
    "GaiaBP": ("GaiaEDR3_passbands_zeropoints_version2/passband.dat", 3),
    "GaiaRP": ("GaiaEDR3_passbands_zeropoints_version2/passband.dat", 5),
}

# Rango de la grilla de temperaturas usada para la tabla precalculada [K].
# Cubre con holgura las temperaturas fotosféricas (40-70 kK) y los puntos
# calientes por reflexión.
_T_MIN = 300.0
_T_MAX = 300000.0
_N_T = 1000

# Centinela de Gaia para "passband no definida en esta longitud de onda".
_GAIA_UNDEFINED = 99.99


def _read_tess(path):
    """Lee la respuesta de TESS (CSV de 2 columnas: lambda[nm], transmittance)."""
    lam = []
    resp = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(",")
            if len(parts) < 2:
                continue
            lam.append(float(parts[0]))
            resp.append(float(parts[1]))
    return np.array(lam), np.array(resp)


def _read_gaia(path, column):
    """Lee una columna de respuesta de passband.dat de Gaia EDR3.

    El archivo tiene columnas de ancho fijo:
    lambda[nm]  GPb e_GPb  BPPb e_BPPb  RPPb e_RPPb
    donde 99.99 marca los puntos donde la banda no está definida.
    """
    data = np.loadtxt(path)
    lam = data[:, 0]
    resp = data[:, column]
    valid = resp < _GAIA_UNDEFINED
    return lam[valid], resp[valid]


def _read_mono(path, lmda):
    """Construye una banda delta a partir de una longitud de onda [Å].

    Se usa sólo para recuperar resultados antiguos que guardaban
    ``lc_params["lmda"]`` en lugar de un bandpass.
    """
    lam = np.array([lmda / 10.0])  # Å -> nm
    resp = np.array([1.0])
    return lam, resp


def load_passband(name, lmda=None):
    """
    Carga la curva de respuesta de un bandpass.

    Parameters
    ----------
    name : str
        Una de ``"TESS"``, ``"GaiaG"``, ``"GaiaBP"``, ``"GaiaRP"``, o
        ``"mono"`` para una banda delta monocromática.
    lmda : float, optional
        Longitud de onda central [Å]. Sólo se usa con ``name="mono"``
        (recuperación de resultados antiguos).

    Returns
    -------
    (lam_nm, resp) : tuple of ndarray
        Longitudes de onda [nm] y transmitancia relativa, ordenadas.
    """
    if name == "mono":
        if lmda is None:
            raise ValueError("name='mono' requiere el argumento lmda [Å]")
        return _read_mono(name, lmda)

    if name not in BANDS:
        raise ValueError(
            f"Bandpass desconocido: {name!r}. Opciones: {sorted(BANDS)} o 'mono'"
        )

    rel, column = BANDS[name]
    path = _BANDS_DIR / rel
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo de bandpass: {path}")

    if name == "TESS":
        return _read_tess(path)

    return _read_gaia(path, column)


class Bandpass:
    """
    Intensidad de banda integrada en función de la temperatura.

    Precalcula una tabla de ``intensity`` sobre una grilla de temperaturas y
    luego interpola, de modo que evaluar el modelo es tan barato como la
    monocromática.

    Parameters
    ----------
    lam_nm : ndarray
        Longitudes de onda [nm] de la curva de respuesta.
    resp : ndarray
        Transmitancia relativa en esas longitudes de onda.
    """

    def __init__(self, lam_nm, resp):
        lam_nm = np.asarray(lam_nm, dtype=float)
        resp = np.asarray(resp, dtype=float)

        orden = np.argsort(lam_nm)
        self.lam_m = lam_nm[orden] * 1e-9  # nm -> m (SI)
        self.resp = resp[orden]

        # Grilla logarítmica de temperaturas
        self._log_t = np.linspace(np.log(_T_MIN), np.log(_T_MAX), _N_T)
        self._t_grid = np.exp(self._log_t)
        self._i_grid = self._compute_table()

    def _compute_table(self):
        """Integra R(λ)·λ⁻⁴·Bose(λ,T) sobre λ para cada T de la grilla."""
        # x = hc / (λ k T) -> matriz (n_lambda, n_T)
        x = _HC / (self.lam_m[:, None] * _KB * self._t_grid[None, :])
        # expm1 es estable para x chico; para x grande el término tiende a 0.
        denom = np.expm1(np.clip(x, 1e-12, 700.0))
        integrando = self.resp[:, None] * self.lam_m[:, None] ** (-4.0) / denom
        if self.lam_m.size == 1:
            # Banda delta: no hay intervalo que integrar. El ancho dλ es una
            # constante global que se cancela al normalizar el flujo, así que
            # basta con el valor del integrando.
            return integrando[0, :]
        return np.trapezoid(integrando, self.lam_m, axis=0)

    def intensity(self, T):
        """
        Intensidad de banda para la(s) temperatura(s) dada(s).

        Se interpola en log(T) sobre la tabla precalculada y se extrapola
        de forma plana (constante) fuera del rango de la grilla.

        Parameters
        ----------
        T : float or ndarray
            Temperatura(s) [K].

        Returns
        -------
        float or ndarray
            Intensidad integrada en la banda, con las mismas unidades de forma
            que ``T``.
        """
        valores = np.interp(
            np.log(np.asarray(T, dtype=float)), self._log_t, self._i_grid
        )
        if np.isscalar(T) or np.asarray(T).ndim == 0:
            return float(valores)
        return valores

    def __repr__(self):
        return (
            f"Bandpass(n_lambda={self.lam_m.size}, "
            f"lambda=[{self.lam_m[0] * 1e9:.1f}, {self.lam_m[-1] * 1e9:.1f}] nm)"
        )


@cache
def _make(name, lmda):
    lam_nm, resp = load_passband(name, lmda=lmda)
    return Bandpass(lam_nm, resp)


def get_bandpass(name, lmda=None):
    """
    Devuelve el :class:`Bandpass` correspondiente, construyéndolo una sola vez.

    El resultado se cachea, así que la tabla de temperaturas se calcula una
    única vez por proceso (los procesos del pool de MCMC construyen la suya).

    Parameters
    ----------
    name : str
        ``"TESS"``, ``"GaiaG"``, ``"GaiaBP"``, ``"GaiaRP"`` o ``"mono"``.
    lmda : float, optional
        Longitud de onda central [Å], sólo para ``name="mono"``.

    Returns
    -------
    Bandpass
    """
    return _make(name, lmda)


def resolve_lc_params(lc_params):
    """
    Obtiene el bandpass a partir de un diccionario ``lc_params``.

    Acepta el formato nuevo (``passband``) y, para resultados antiguos que
    guardaban ``lmda``, cae en una banda delta a esa longitud de onda.

    Parameters
    ----------
    lc_params : dict
        Parámetros fotométricos. Debe tener ``"passband"``; si en cambio
        tiene ``"lmda"``, se usa una banda delta monocromática.

    Returns
    -------
    Bandpass
    """
    if "passband" in lc_params:
        return get_bandpass(lc_params["passband"])
    if "lmda" in lc_params:
        return get_bandpass("mono", lmda=float(lc_params["lmda"]))
    raise KeyError(
        "lc_params necesita 'passband' (TESS, GaiaG, GaiaBP, GaiaRP). "
        "Los resultados antiguos con 'lmda' se recuperan como banda delta."
    )
