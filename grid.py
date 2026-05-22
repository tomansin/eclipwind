"""
grid.py
-------
Cálculo de grillas de chi² sobre el espacio de parámetros.
"""

from itertools import product as iproduct
import os
import sys
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from .binary import Binary
from .lc import LC


def _route_params(param_names, combo, b_params, w_params, wO_params):
    """Distribuye los valores de una combinación a b_params, w_params y wO_params."""
    b_over  = {}
    w_over  = {}
    wO_over = {}
    for name, val in zip(param_names, combo):
        if name.startswith("wO:"):
            wO_over[name[3:]] = val
        elif name.startswith("w:"):
            w_over[name[2:]] = val
        else:
            b_over[name] = val
    bp  = {**b_params,  **b_over}
    wp  = ({**w_params,  **w_over}  if w_params  is not None else None)
    wOp = ({**wO_params, **wO_over} if wO_params is not None else None)
    return bp, wp, wOp


def _load_result(result):
    if isinstance(result, (str, bytes)):
        data = np.load(result, allow_pickle=True)
        out = {
            "params":      data["params"],
            "chi2":        data["chi2"],
            "param_names": list(data["param_names"]),
            "phases":      data["phases"],
            "phase":       data["phase"],
            "mag":         data["mag"],
            "mag_err":     data["mag_err"],
            "w_params":    data["w_params"].item(),
            "wO_params":   data["wO_params"].item(),
            "b_params":    data["b_params"].item(),
            "lc_params":   data["lc_params"].item(),
        }
        for key in ("param_lo", "param_hi", "param_n"):
            if key in data:
                out[key] = data[key]
        return out
    return result


# ── Clase para trabajos en segundo plano ──────────────────────────────────────

class GridJob:
    """
    Handle de un cómputo de grilla lanzado en segundo plano con ``compute_grid_bg``
    o ``refine_grid_bg``.

    Attributes
    ----------
    pid : int
        PID del proceso Python que corre la grilla.
    outfile : str
        Ruta al archivo ``.npz`` donde se guardará el resultado.
    logfile : str
        Ruta al archivo de log con los prints de progreso.
    """

    def __init__(self, pid, outfile, logfile, _tmpfiles=()):
        self.pid       = pid
        self.outfile   = outfile
        self.logfile   = logfile
        self._tmpfiles = _tmpfiles

    def done(self):
        """Devuelve True si el proceso ya terminó."""
        try:
            os.kill(self.pid, 0)
            return False
        except ProcessLookupError:
            return True
        except PermissionError:
            return False

    def cancel(self):
        """Envía SIGTERM al proceso para detenerlo."""
        try:
            os.kill(self.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

    def result(self):
        """
        Bloquea hasta que el proceso termine y devuelve la ruta al ``.npz``.
        Equivalente a pasar ese path a cualquier función de ``fit``.
        """
        import time
        while not self.done():
            time.sleep(2)
        for f in self._tmpfiles:
            try:
                os.unlink(f)
            except OSError:
                pass
        return self.outfile

    def __repr__(self):
        status = "terminado" if self.done() else "corriendo"
        return (f"GridJob(pid={self.pid}, {status}, "
                f"outfile={self.outfile!r}, log={self.logfile!r})")


def _launch_bg(func_name, kwargs, outfile, logfile):
    """Serializa kwargs, escribe un runner y lanza el proceso desconectado."""
    pkg_parent = str(Path(__file__).resolve().parent.parent)

    fd, pkl_path = tempfile.mkstemp(suffix=".pkl")
    os.close(fd)
    with open(pkl_path, "wb") as f:
        pickle.dump(kwargs, f)

    fd, py_path = tempfile.mkstemp(suffix=".py")
    os.close(fd)
    script = (
        f"import sys, pickle\n"
        f"sys.path.insert(0, {pkg_parent!r})\n"
        f"from eclipwind.grid import {func_name}\n"
        f"with open({pkl_path!r}, 'rb') as _f:\n"
        f"    _kw = pickle.load(_f)\n"
        f"{func_name}(**_kw)\n"
    )
    with open(py_path, "w") as f:
        f.write(script)

    with open(logfile, "w") as log_f:
        proc = subprocess.Popen(
            [sys.executable, py_path],
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,   # equivalente a nohup ... &
        )

    return GridJob(proc.pid, outfile, logfile, _tmpfiles=(pkl_path, py_path))


# ── Funciones principales ─────────────────────────────────────────────────────

def compute_grid(b_params, lc_params, param_grids, phases, obs_data,
                 w_params=None, wO_params=None, outfile=None, n_report=10):
    """
    Calcula una grilla de modelos y sus chi² sobre el espacio de parámetros.

    Parameters
    ----------
    b_params : dict
        Parámetros fijos del sistema binario; los parámetros en ``param_grids``
        los sobreescriben en cada punto.
    lc_params : dict
        Parámetros fijos de la curva de luz.
    param_grids : dict
        ``{nombre: array_de_valores}`` para cada parámetro libre.
        Los parámetros del binario se nombran directamente (``"mu2"``, ``"incl"``…).
        Los parámetros del viento WR llevan prefijo ``"w:"`` (p. ej. ``"w:vinf"``).
        Los parámetros del viento O llevan prefijo ``"wO:"`` (p. ej. ``"wO:Mp"``).
        El orden del diccionario determina el orden de columnas en ``params``.
    phases : ndarray
        Fases en las que se evalúa el modelo.
    obs_data : dict
        Datos observacionales con claves ``'phase'``, ``'mag'``, ``'mag_err'``.
    w_params : dict, optional
        Valores base del viento WR; las claves en ``param_grids`` con prefijo
        ``"w:"`` sobreescriben estos valores en cada punto de la grilla.
    wO_params : dict, optional
        Valores base del viento O; ídem con prefijo ``"wO:"``.
    outfile : str, optional
        Si se provee, guarda el resultado en un archivo ``.npz``.
    n_report : int
        Número de reportes de progreso durante el cálculo.

    Returns
    -------
    dict
        ``params`` (N, P), ``chi2`` (N,), ``param_names``, ``phases``,
        ``phase``, ``mag``, ``mag_err``, ``w_params``, ``wO_params``.
    """
    Sphase   = obs_data["phase"]
    Smag     = obs_data["mag"]
    Smag_err = obs_data["mag_err"]

    param_names = list(param_grids.keys())
    grid_arrays = [param_grids[name] for name in param_names]

    total = 1
    for g in grid_arrays:
        total *= len(g)
    print(f"Modelos a calcular: {total}")

    params_list = []
    chi2_list   = []
    step        = max(1, total // n_report)
    t_per_model = None

    for k, combo in enumerate(iproduct(*grid_arrays)):
        if k % step == 0:
            if t_per_model is not None:
                remaining = t_per_model * (total - k) / 60
                print(f"  {100 * k // total}%  (~{remaining:.1f} min restantes)",
                      end="  ", flush=True)
            else:
                print(f"  {100 * k // total}%", end="  ", flush=True)
        try:
            t0  = time.perf_counter()
            bp, wp, wOp = _route_params(param_names, combo, b_params, w_params, wO_params)
            b   = Binary(bp)
            mag = -2.5 * np.log10(
                LC(b, lc_params, phases=phases, w_params=wp, wO_params=wOp)
            )
            chi2 = np.sum(((Smag - np.interp(Sphase, phases, mag)) / Smag_err) ** 2)
            if t_per_model is None:
                t_per_model = time.perf_counter() - t0
                print(f"  ({t_per_model:.2f} s/modelo  →  ~{t_per_model * total / 60:.1f} min total)",
                      flush=True)
            params_list.append(list(combo))
            chi2_list.append(chi2)
        except Exception as e:
            if k == 0:
                raise RuntimeError(
                    f"El primer modelo ya falló: {e}\n"
                    "Revisá b_params, lc_params y param_grids."
                ) from e

    print("\nListo.")
    if not chi2_list:
        raise RuntimeError(
            "Ningún modelo se calculó con éxito (chi2_list vacía). "
            "Revisá los parámetros o el log del script."
        )

    param_lo = np.array([g[0]  for g in grid_arrays])
    param_hi = np.array([g[-1] for g in grid_arrays])
    param_n  = np.array([len(g) for g in grid_arrays])

    result = {
        "params":      np.array(params_list),
        "chi2":        np.array(chi2_list),
        "param_names": param_names,
        "phases":      phases,
        "phase":       Sphase,
        "mag":         Smag,
        "mag_err":     Smag_err,
        "b_params":    b_params,
        "lc_params":   lc_params,
        "w_params":    w_params,
        "wO_params":   wO_params,
        "param_lo":    param_lo,
        "param_hi":    param_hi,
        "param_n":     param_n,
    }

    if outfile is not None:
        np.savez_compressed(outfile,
            params=result["params"],
            chi2=result["chi2"],
            param_names=np.array(param_names),
            phases=phases,
            phase=Sphase,
            mag=Smag,
            mag_err=Smag_err,
            b_params=np.array(b_params, dtype=object),
            lc_params=np.array(lc_params, dtype=object),
            w_params=np.array(w_params, dtype=object),
            wO_params=np.array(wO_params, dtype=object),
            param_lo=param_lo,
            param_hi=param_hi,
            param_n=param_n,
        )
        print(f"Guardado en {outfile}")

    return result


def refine_grid(prev_result, n=25, shrink=0.5, outfile=None, n_report=10):
    """
    Genera una grilla refinada alrededor del mejor modelo de un resultado previo.

    El nuevo rango es ``shrink`` veces el rango anterior, centrado en el mejor
    modelo. Esto garantiza que el paso entre puntos siempre mejore respecto a
    la grilla previa siempre que ``shrink * (n_prev-1) < (n-1)``.

    Si el mejor modelo está cerca de un borde (dentro de un paso), el centro
    se desplaza hacia ese borde para no perder el mínimo real.

    ``b_params``, ``lc_params`` y los parámetros de viento se leen
    automáticamente desde ``prev_result``.

    Parameters
    ----------
    prev_result : dict or str
        Salida de ``compute_grid`` o ruta a un archivo ``.npz``.
    n : int
        Número de puntos por parámetro en la nueva grilla.
    shrink : float
        Fracción del rango anterior que cubre la nueva grilla (default 0.5).
    outfile : str, optional
        Ruta del archivo ``.npz`` de salida.
    n_report : int
        Número de reportes de progreso.

    Returns
    -------
    dict
        Igual que ``compute_grid``.
    """
    prev = _load_result(prev_result)

    params_arr  = prev["params"]
    chi2_arr    = prev["chi2"]
    param_names = prev["param_names"]
    obs_data    = {k: prev[k] for k in ("phase", "mag", "mag_err")}
    phases      = prev["phases"]
    b_params    = prev["b_params"]
    lc_params   = prev["lc_params"]
    w_params    = prev.get("w_params")
    wO_params   = prev.get("wO_params")

    idx_best = np.argmin(chi2_arr)
    best     = dict(zip(param_names, params_arr[idx_best]))

    has_ranges = ("param_lo" in prev and "param_hi" in prev and "param_n" in prev)

    new_grids = {}
    for i, name in enumerate(param_names):
        if has_ranges:
            lo_prev  = prev["param_lo"][i]
            hi_prev  = prev["param_hi"][i]
            n_prev   = int(prev["param_n"][i])
            R        = hi_prev - lo_prev
            step_old = R / (n_prev - 1)
        else:
            unique_vals = np.unique(params_arr[:, i])
            R        = unique_vals[-1] - unique_vals[0]
            step_old = R / (len(unique_vals) - 1)
        new_range = shrink * R
        b_val    = best[name]

        near_lo = (b_val - unique_vals[0]) < step_old
        near_hi = (unique_vals[-1] - b_val) < step_old

        if near_lo:
            lo = b_val - 0.8 * new_range
            hi = b_val + 0.2 * new_range
            tag = "borde_lo"
        elif near_hi:
            lo = b_val - 0.2 * new_range
            hi = b_val + 0.8 * new_range
            tag = "borde_hi"
        else:
            lo = b_val - 0.5 * new_range
            hi = b_val + 0.5 * new_range
            tag = "interior"

        step_new = new_range / (n - 1)
        mejora   = step_old / step_new
        new_grids[name] = np.linspace(lo, hi, n)
        print(f"{name:10s}  [{lo:.4f}, {hi:.4f}]  paso {step_new:.4f} ({mejora:.1f}x mejor)  [{tag}]")

    total = n ** len(param_names)
    print(f"\nGrilla refinada: {total} modelos  (~{total * 0.02 / 60:.1f} min)")

    return compute_grid(b_params, lc_params, new_grids, phases, obs_data,
                        w_params=w_params, wO_params=wO_params,
                        outfile=outfile, n_report=n_report)


def preview_grid(b_params, lc_params, param_grids, phases, obs_data,
                 w_params=None, wO_params=None, n=30, seed=None, ax=None):
    """
    Previsualiza el espacio de parámetros muestreando n modelos al azar
    antes de calcular la grilla completa.

    Parameters
    ----------
    b_params : dict
        Parámetros fijos del sistema binario.
    lc_params : dict
        Parámetros de la curva de luz.
    param_grids : dict
        ``{nombre: array_de_valores}`` igual que en ``compute_grid``.
    phases : ndarray
        Fases en las que se evalúa el modelo.
    obs_data : dict
        Datos observacionales con claves ``'phase'``, ``'mag'``, ``'mag_err'``.
    w_params : dict, optional
        Parámetros del viento de la secundaria (WR). Ver ``LC``.
    wO_params : dict, optional
        Parámetros del viento de la primaria (O). Ver ``LC``.
    n : int
        Cantidad de modelos a muestrear.
    seed : int, optional
        Semilla para reproducibilidad.
    ax : matplotlib.axes.Axes, optional
        Eje donde graficar. Si no se provee, se crea uno nuevo.

    Returns
    -------
    matplotlib.figure.Figure
    """
    Sphase   = obs_data["phase"]
    Smag     = obs_data["mag"]
    Smag_err = obs_data["mag_err"]

    param_names = list(param_grids.keys())
    grid_arrays = [param_grids[name] for name in param_names]

    rng     = np.random.default_rng(seed)
    combos  = [rng.choice(g, size=n) for g in grid_arrays]
    samples = np.column_stack(combos)   # (n, N_params)

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
    else:
        fig = ax.get_figure()

    for combo in samples:
        try:
            bp, wp, wOp = _route_params(param_names, combo, b_params, w_params, wO_params)
            b   = Binary(bp)
            mag = -2.5 * np.log10(
                LC(b, lc_params, phases=phases, w_params=wp, wO_params=wOp)
            )
        except Exception:
            continue
        ax.plot(phases, mag, color="C0", lw=0.8, alpha=0.3, zorder=2)

    ax.errorbar(Sphase, Smag, yerr=Smag_err, fmt=".k", zorder=1,
                ms=3, lw=0.8)
    ax.invert_yaxis()
    ax.set_xlabel("fase")
    ax.set_ylabel("magnitud")

    ranges = "  ".join(
        f"{name}=[{g[0]:.3g}, {g[-1]:.3g}]"
        for name, g in zip(param_names, grid_arrays)
    )
    ax.set_title(f"Previsualización ({n} modelos)\n{ranges}", fontsize=8)

    plt.tight_layout()
    return fig


# ── Generadores de scripts nohup ──────────────────────────────────────────────

class _NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if hasattr(obj, "item"):   # numpy scalar
            return obj.item()
        return super().default(obj)


def _write_compute_script(kwargs, script_path):
    """Serializa kwargs de compute_grid sin pickle (npz + json)."""
    script_path = Path(script_path).resolve()
    npz_path    = script_path.with_suffix(".npz")
    json_path   = script_path.with_suffix(".json")
    pkg_parent  = str(Path(__file__).resolve().parent.parent)
    python_bin  = sys.executable

    param_names = list(kwargs["param_grids"].keys())
    arrays = {
        "phases":      kwargs["phases"],
        "obs_phase":   kwargs["obs_data"]["phase"],
        "obs_mag":     kwargs["obs_data"]["mag"],
        "obs_mag_err": kwargs["obs_data"]["mag_err"],
        **{f"pg_{i}": kwargs["param_grids"][n] for i, n in enumerate(param_names)},
    }
    np.savez_compressed(npz_path, **arrays)

    meta = {
        "b_params":    kwargs["b_params"],
        "lc_params":   kwargs["lc_params"],
        "w_params":    kwargs.get("w_params"),
        "wO_params":   kwargs.get("wO_params"),
        "outfile":     kwargs["outfile"],
        "n_report":    kwargs["n_report"],
        "param_names": param_names,
    }
    with open(json_path, "w") as f:
        json.dump(meta, f, cls=_NumpyEncoder, indent=2)

    script = (
        f"#!{python_bin}\n"
        f"import sys, json\n"
        f"import matplotlib; matplotlib.use('Agg')\n"
        f"import numpy as np\n"
        f"sys.path.insert(0, {pkg_parent!r})\n"
        f"from eclipwind.grid import compute_grid\n"
        f"\n"
        f"with open({str(json_path)!r}) as _f:\n"
        f"    _m = json.load(_f)\n"
        f"_d = np.load({str(npz_path)!r})\n"
        f"_param_grids = {{n: _d[f'pg_{{i}}'] for i, n in enumerate(_m['param_names'])}}\n"
        f"_obs = {{'phase': _d['obs_phase'], 'mag': _d['obs_mag'], 'mag_err': _d['obs_mag_err']}}\n"
        f"\n"
        f"print('Rangos de la grilla:')\n"
        f"for _name, _arr in _param_grids.items():\n"
        f"    print(f'  {{_name:10s}}  [{{_arr[0]:.4g}}, {{_arr[-1]:.4g}}]  n={{len(_arr)}}')\n"
        f"\n"
        f"compute_grid(\n"
        f"    _m['b_params'], _m['lc_params'], _param_grids, _d['phases'], _obs,\n"
        f"    w_params=_m['w_params'], wO_params=_m['wO_params'],\n"
        f"    outfile=_m['outfile'], n_report=_m['n_report'],\n"
        f")\n"
    )
    with open(script_path, "w") as f:
        f.write(script)
    os.chmod(script_path, 0o755)
    return script_path


def _write_refine_script(kwargs, script_path):
    """Serializa kwargs de refine_grid sin pickle (json)."""
    script_path = Path(script_path).resolve()
    json_path   = script_path.with_suffix(".json")
    pkg_parent  = str(Path(__file__).resolve().parent.parent)
    python_bin  = sys.executable

    meta = {
        "prev_result": kwargs["prev_result"],
        "n":           kwargs["n"],
        "shrink":      kwargs["shrink"],
        "outfile":     kwargs["outfile"],
        "n_report":    kwargs["n_report"],
    }
    with open(json_path, "w") as f:
        json.dump(meta, f, cls=_NumpyEncoder, indent=2)

    script = (
        f"#!{python_bin}\n"
        f"import sys, json\n"
        f"import matplotlib; matplotlib.use('Agg')\n"
        f"sys.path.insert(0, {pkg_parent!r})\n"
        f"from eclipwind.grid import refine_grid\n"
        f"\n"
        f"with open({str(json_path)!r}) as _f:\n"
        f"    _m = json.load(_f)\n"
        f"\n"
        f"refine_grid(\n"
        f"    _m['prev_result'],\n"
        f"    n=_m['n'], shrink=_m['shrink'], outfile=_m['outfile'], n_report=_m['n_report'],\n"
        f")\n"
    )
    with open(script_path, "w") as f:
        f.write(script)
    os.chmod(script_path, 0o755)
    return script_path


def run_script(script_path):
    """
    Lanza un script generado por ``make_compute_script`` o ``make_refine_script``
    como proceso desconectado (equivalente a ``nohup python3 script.py &``).

    Funciona desde Jupyter, donde ``!nohup ... &`` no está soportado.

    Parameters
    ----------
    script_path : str or Path

    Returns
    -------
    subprocess.Popen
        El proceso lanzado. ``.pid`` da el PID; ``.poll()`` devuelve
        None si sigue corriendo o el código de retorno si terminó.
    """
    script_path = Path(script_path).resolve()
    log_path    = script_path.with_suffix(".log")

    log_f = open(log_path, "w")
    proc  = subprocess.Popen(
        [sys.executable, str(script_path)],
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    log_f.close()
    print(f"Lanzado PID {proc.pid}  →  log: {log_path}")
    return proc


def make_compute_script(b_params, lc_params, param_grids, phases, obs_data,
                        w_params=None, wO_params=None, outfile="grid.npz",
                        n_report=10, script_path="run_grid.py", run=False):
    """
    Genera un script Python listo para lanzar ``compute_grid`` con nohup.

    Parameters
    ----------
    script_path : str
        Ruta del ``.py`` generado. Se crea un ``.pkl`` con el mismo nombre
        base para almacenar los inputs.
    run : bool
        Si True, lanza el script inmediatamente con ``run_script()``.

    Returns
    -------
    subprocess.Popen or None
        El proceso si ``run=True``, None si ``run=False``.
    """
    kwargs = dict(
        b_params=b_params, lc_params=lc_params, param_grids=param_grids,
        phases=phases, obs_data=obs_data,
        w_params=w_params, wO_params=wO_params,
        outfile=outfile, n_report=n_report,
    )
    path = _write_compute_script(kwargs, script_path)
    log  = path.with_suffix(".log")
    print(f"Script generado: {path}")
    print(f"Correr con:  nohup {sys.executable} {path} > {log} 2>&1 &")
    if run:
        return run_script(path)


def make_refine_script(prev_result, n=25, shrink=0.5, outfile="grid_refined.npz",
                       n_report=10, script_path="run_refine.py", run=False):
    """
    Genera un script Python listo para lanzar ``refine_grid`` con nohup.

    ``b_params``, ``lc_params`` y parámetros de viento se leen automáticamente
    desde ``prev_result``.

    Parameters
    ----------
    prev_result : str
        Ruta al ``.npz`` generado por ``compute_grid``.
    script_path : str
        Ruta del ``.py`` generado.
    run : bool
        Si True, lanza el script inmediatamente con ``run_script()``.

    Returns
    -------
    subprocess.Popen or None
        El proceso si ``run=True``, None si ``run=False``.
    """
    if isinstance(prev_result, dict):
        raise ValueError(
            "prev_result debe ser una ruta a un .npz, no un dict en memoria. "
            "Guardá primero con outfile='grid.npz'."
        )
    kwargs = dict(prev_result=prev_result, n=n, shrink=shrink, outfile=outfile, n_report=n_report)
    path = _write_refine_script(kwargs, script_path)
    log  = path.with_suffix(".log")
    print(f"Script generado: {path}")
    print(f"Correr con:  nohup {sys.executable} {path} > {log} 2>&1 &")
    if run:
        return run_script(path)
