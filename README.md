# eclipwind

Modelo de curvas de luz para sistemas binarios eclipsantes con lóbulos de Roche y vientos estelares.

Basado en Antokhina (1988, 2013).

## Características

- Sistema binario con lóbulos de Roche (2 componentes)
- Cálculo de curvas de luz con:
  - Oscurecimiento al limbo (ley raíz cuadrada de van Hamme)
  - Reflexión
  - Oscurecimiento gravitacional
  - Luz de tercera componente (l3)
- Soporte para vientos estelares:
  - Viento WR (secundaria) con perfil β
  - Viento O (primaria)
  - Scattering Thomson
- Ajuste por **MCMC bayesiano** (`mcmc.py`): muestreo de la distribución posterior con `emcee`
  - Jitter aditivo para modelar el ruido intrínseco de los datos
  - Reanudación de corridas y guardado intermedio
  - Diagnóstico de convergencia (τ, ESS)
  - Detección y descarte de walkers no convergentes
  - Nivel de confianza (σ) configurable en análisis y gráficos
- Generación de scripts para ejecución en background (nohup)
- Visualización: corner plots, cadenas MCMC, log-probabilidad, curvas de luz y prior predictivo

## Instalación

```bash
git clone https://github.com/tomansin/eclipwind.git
cd eclipwind
pip install numpy scipy matplotlib emcee corner
```

## Uso básico

```python
import numpy as np
import eclipwind as ew

# Parámetros del sistema binario
b_params = {
    'p': 5.22, 'q': 0.5, 'asini': 50.0,
    'incl': 80.0, 'mu1': 0.6, 'mu2': 0.4,
    'Teff1': 39000, 'Teff2': 60000,
    'N1': 30, 'N2': 20,
}

# Parámetros fotométricos
lc_params = {
    'A1': 1, 'A2': 1, 'passband': 'TESS',
    'beta1': 0.25, 'beta2': 0.25,
    'c1': -0.26, 'd1': 0.68, 'c2': -0.25, 'd2': 0.67,
}

# Crear sistema binario
binary = ew.Binary(b_params)

# Calcular curva de luz
phases = np.linspace(-0.5, 0.5, 100)
flux = ew.LC(binary, lc_params, phases=phases)
```

## Ajuste MCMC

```python
import eclipwind.mcmc as mcmc

# Definir priors gaussianos {nombre: (media, sigma)}
priors = {
    'mu2': (0.4, 0.05),
    'incl': (80.0, 5.0),
    'Teff2': (60000, 10000),
}

# Correr MCMC
result = mcmc.run_mcmc(
    b_params, lc_params, priors, phases, obs_data,
    nwalkers=32, nsteps=5000,
    save_interval=500,
    outfile="mcmc_result.npz",
)

# Analizar resultados
mcmc.best_fit(result)
mcmc.diagnostics(result)
mcmc.plot_corner(result, sigma=2.0)
mcmc.plot_lc(result, savefig="lc.png")
```

### Reanudar una corrida

`nsteps` son los pasos **nuevos** a agregar; las cadenas se concatenan.

```python
result = mcmc.run_mcmc(
    b_params, lc_params, priors, phases, obs_data,
    nwalkers=32, nsteps=2500,   # pasos nuevos
    resume="mcmc_result.npz",   # outfile se infiere
)
```

### Ejecución en background

```python
mcmc.make_mcmc_script(
    b_params, lc_params, priors, phases, obs_data,
    nwalkers=32, nsteps=5000, nthreads=8,
    save_interval=500,
    outfile="mcmc_result.npz",
    script_path="run_mcmc.py",
)
```

```bash
nohup python run_mcmc.py > run_mcmc.log 2>&1 &
```

## API del módulo `mcmc`

### Ejecución

| Función | Descripción |
|---------|-------------|
| `run_mcmc(...)` | Ejecuta el muestreo MCMC (soporta `resume`, `save_interval`, paralelización) |
| `make_mcmc_script(...)` | Genera un script autónomo para lanzar con nohup |
| `run_script(path)` | Lanza un script generado como proceso desconectado |

### Análisis

| Función | Descripción |
|---------|-------------|
| `best_fit(result, burnin, sigma)` | Mejor modelo (mediana) con incertezas, derivados (`mu1`, `mu2`, `Rp1`, `Rp2`) e impresión del ajuste |
| `diagnostics(result, fit, burnin)` | Convergencia (τ, ESS, ratio) y bondad del ajuste |
| `identify_bad_walkers(result, burnin, n_sigma, method, alpha)` | Detecta walkers atascados por log-probabilidad y/o distancia en el espacio de parámetros |
| `drop_walkers(result, idx)` | Devuelve el resultado sin los walkers indicados |

`best_fit` reporta, además de los parámetros muestreados, los derivados: los factores de llenado `mu1`/`mu2` y los radios polares de Roche `Rp1`/`Rp2` (adimensionales, en unidades de `a`). Su incerteza sale de los percentiles del posterior, muestra a muestra.

### Reparametrización de los factores de llenado

En vez de muestrear `mu1` y `mu2`, se pueden muestrear `musum` y `muratio`:

```python
priors = {
    "musum":   (1.15, 0.05),   # mu1 + mu2
    "muratio": (1.03, 0.05),   # mu2 / mu1
    "incl":    (75, 1),
    "w:logQ":  (-8.60, 0.2),
    "jitter":  (0.01, 0.01),
}
bounds = {
    "jitter":  (0.0, None),
    "musum":   (1e-6, None),
    "muratio": (1e-6, None),
}
```

`mcmc.py` resuelve `mu1 = musum/(1 + muratio)` y `mu2 = musum*muratio/(1 + muratio)` antes de evaluar el modelo, y valida que ambos queden en el rango físico `0 < mu <= 1` (si no, la muestra se rechaza). Los priors son gaussianos directos sobre `musum`/`muratio`, **sin Jacobiano**. Es reparametrización geométrica (con `q` fijo, `muratio` es proporcional a la razón de radios `R2/R1`); no elimina la degeneración de la posterior, pero elimina la fuerte anticorrelación `mu1`–`mu2` y mejora la mezcla.

Se pueden muestrear los dos esquemas en la misma corrida, siempre que `musum`/`muratio` y `mu1`/`mu2` no se pisen.

`identify_bad_walkers` combina dos criterios con `method="both"` (default):

- `logprob`: el `log_prob` medio del walker está más de `n_sigma` MAD por debajo de la mediana. Detecta walkers en zonas de baja probabilidad.
- `distance`: el vector de parámetros medio del walker está a más de `sqrt(chi2.ppf(1-alpha, ndim))` Mahalanobis del centro del ensemble. **Detecta walkers atascados en otra región aunque su `log_prob` sea igual o mayor**, algo que el criterio `logprob` no ve cuando la posterior está degenerada.

Usá `method="distance"` si la cadena es degenerada, o subí `n_sigma` (por ejemplo `3.0`) si el criterio `logprob` marca falsos positivos por ruido. Sacar walkers atascados no siempre mejora τ: si la ensemble en bloque deriva lentamente a lo largo de una cresta, la lentitud es colectiva y no se corrige quitando walkers.

### Visualización

| Función | Descripción |
|---------|-------------|
| `plot_chains(result, burnin, savefig)` | Trace plots por parámetro |
| `plot_lnprob(result, burnin, lnprob_cutoff, savefig)` | Log-probabilidad por walker |
| `plot_corner(result, fit, burnin, savefig, sigma)` | Corner plot del posterior |
| `plot_priors(priors, nsamples, savefig, sigma)` | Corner plot de los priors |
| `plot_lc(result, fit, burnin, nsamples, savefig, sigma)` | Curva de luz con banda de incertezas y residuos |
| `plot_prior_predictive(...)` | Prior predictivo sobre los datos |

Todas las funciones de análisis y gráficos aceptan un `dict` de resultado o la ruta a un `.npz`. Las funciones de gráficos aceptan `savefig="archivo.png"` para guardar y `sigma` para el nivel de confianza.

## Módulos

| Módulo | Descripción |
|--------|-------------|
| `binary.py` | Sistema binario con lóbulos de Roche |
| `lc.py` | Cálculo de curvas de luz |
| `passbands.py` | Integración sobre el bandpass fotométrico |
| `roche.py` | Superficies de Roche |
| `utils.py` | Funciones auxiliares (Kepler, potencial de Roche, vientos) |
| `mcmc.py` | MCMC bayesiano con emcee |

## Bandpass fotométrico

`lc_params["passband"]` define el filtro y es **obligatorio**. Opciones: `"TESS"`, `"GaiaG"`, `"GaiaBP"`, `"GaiaRP"`. Las curvas de respuesta viven en `passbands/` y se resuelven por nombre.

El flujo se integra sobre la curva de respuesta en **conteo de fotones**:

```
I(T) = ∫ R(λ) · λ⁻⁴ / (exp(hc/λkT) - 1) dλ
```

El modelo anterior usaba una longitud de onda central (`lmda`) en lugar del filtro. Los resultados guardados con `lmda` siguen funcionando: se recuperan como una banda delta a esa longitud de onda.

Dos efectos no se modelan y quedan como caveat:

- **Oscurecimiento al limbo**: los coeficientes `c1,d1,c2,d2` se toman constantes en λ (evaluados a la λ efectiva de la banda), no se integran sobre el filtro. Para estrellas WR/O es una buena aproximación porque su atmósfera es casi gris.
- **Viento**: la atenuación sigue siendo gris (scattering Thomson, independiente de λ); no se incluye dependencia espectral tipo libre-libre.

## Dependencias

- numpy
- scipy
- matplotlib
- emcee (para MCMC)
- corner (para corner plots)

## Referencias

- Antokhina, E. I. (1988)
- Antokhina, E. I., & Cherepashchuk, A. M. (2013)
