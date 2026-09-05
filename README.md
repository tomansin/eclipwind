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
- Métodos de ajuste:
  - **Grillas de χ²** (`grid.py`): exploración sistemática del espacio de parámetros
  - **MCMC bayesiano** (`mcmc.py`): muestreo de la distribución posterior con emcee
- Generación de scripts para ejecución en background (nohup)
- Visualización: corner plots, cadenas MCMC, curvas de luz, prior predictivo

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
    'A1': 1, 'A2': 1, 'lmda': 8000,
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

# Definir priors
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
    outfile="mcmc_result.npz"
)

# Visualizar resultados
mcmc.plot_corner(result)
mcmc.plot_lc(result)
```

## Módulos

| Módulo | Descripción |
|--------|-------------|
| `binary.py` | Sistema binario con lóbulos de Roche |
| `lc.py` | Cálculo de curvas de luz |
| `utils.py` | Funciones auxiliares (Kepler, potencial de Roche, vientos) |
| `grid.py` | Grillas de χ² |
| `fit.py` | Ajuste de gaussianas a perfiles de χ² |
| `mcmc.py` | MCMC bayesiano con emcee |

## Dependencias

- numpy
- scipy
- matplotlib
- emcee (para MCMC)
- corner (para corner plots)

## Referencias

- Antokhina, E. I. (1988)
- Antokhina, E. I., & Cherepashchuk, A. M. (2013)