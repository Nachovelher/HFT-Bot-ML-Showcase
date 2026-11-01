# 🤖 HFT_BOT_ML — Pipeline de ML Python ⇄ C# para NinjaTrader 8 (Showcase)

[![CI](https://github.com/Nachovelher/HFT-Bot-ML-Showcase/actions/workflows/ci.yml/badge.svg)](https://github.com/Nachovelher/HFT-Bot-ML-Showcase/actions/workflows/ci.yml)
[![Platform](https://img.shields.io/badge/platform-NinjaTrader%208-orange.svg)](https://ninjatrader.com/)
[![Stack](https://img.shields.io/badge/stack-Python%20%2B%20C%23%20%2F%20.NET-3776AB.svg)](#)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Side Project](https://img.shields.io/badge/project-personal%20side--project-8a2be2.svg)](#)
[![Status](https://img.shields.io/badge/estado-investigaci%C3%B3n%20%C2%B7%20solo%20Sim%2FPlayback-orange.svg)](docs/AUDITORIA_2026-10.md)

> [!IMPORTANT]
> **Proyecto personal (*side-project*) desarrollado en mi tiempo libre como ejercicio de Ingeniería de Software**: un pipeline de entrenamiento y validación en Python, y un runtime de inferencia en C# dentro de NinjaTrader 8 que debe comportarse igual que el pipeline. El dominio (micro-futuros) es el banco de pruebas; no busco un perfil de finanzas cuantitativas.
>
> **⚠️ No es un sistema rentable ni lo presento como tal.** La propia auditoría del proyecto ([`docs/AUDITORIA_2026-10.md`](docs/AUDITORIA_2026-10.md)) descubrió que la validación inicial tenía un *leak* de selección y que, con evaluación honesta, **no hay edge demostrado en ninguna de las 4 patas probadas**. La estrategia está limitada a cuentas Sim/Playback. Lo que sí documenta este repositorio es la ingeniería para detectarlo, medirlo y evitar que se repita.
>
> 🔒 El repositorio completo (**11 ficheros C# · 8.667 líneas, y 46 módulos Python · 23.693 líneas**) es privado. Aquí publico la arquitectura, la auditoría y **muestras reales de código en [`samples/`](samples/)**. Disponible para revisión de código en directo durante procesos de selección.

---

## 🏗️ Arquitectura

```mermaid
flowchart LR
    subgraph PY["Python — entrenamiento y validación"]
        D["CSV continuo 1m (ajuste por ratio)"] --> R["resample (label=right, closed=right)"]
        R --> F["step1c: 173 features causales en TODAS las barras"]
        F --> S["126 detectores de señal (screener)"]
        S --> M["step8: meta-labeling XGBoost por detector x lado + calibración isotónica"]
        M --> K["Umbrales Kelly + manifest"]
        M --> V["Validación OOS: bootstrap · DSR · PBO · placebos"]
    end

    subgraph CS["C# — runtime dentro de NinjaTrader 8"]
        X["FullFeatureExtractor (173 features, hora UTC)"] --> T["Detectores Tier1 (23)"]
        T --> E["EnsembleDecisionEngine (gate · votos · Kelly)"]
        E --> H["HFT_ML_Strategy (Unmanaged, SL/TP en OCO)"]
        G["GlobalRiskCoordinator (riesgo a nivel cuenta)"] --> H
    end

    M -- "modelos JSON + _cal.json" --> E
    P["Parity harness (.NET): ejecuta el C# real sin NT8"] -. "features, señales y predicciones" .-> F
    P -.-> X
```

---

## 🧠 Historias de ingeniería (lo que realmente demuestra el proyecto)

### 1. Auditoría propia: detectar y corregir un *leak* de selección
* **Mecanismo:** el cache de features solo contenía las barras cuyas etiquetas *long y short* se resolvían en 5 barras: una condición sobre el **futuro** (~55 % de las barras). El resto se rellenaba con `NaN`, así que el meta-modelo aprendió «`NaN` = pérdida» y entre el 98 % y el 100 % de los trades «validados» caían en barras que ya se sabía que iban a resolverse.
* **Corrección:** cache con **todas** las barras, y guardas que **abortan** el entrenamiento y el backtest si la cobertura es inferior al 99 % (`--allow_partial_cache` existe solo para reproducir resultados antiguos).
* **Re-validación honesta:** misma lógica, mismos modelos, features en todas las barras: EV fuera de muestra ≈ 0 o negativa en las 8 mediciones (4 patas × 2 años). Tras reentrenar sin leak, ninguna pata se distingue del azar frente a placebos (DSR ≤ 0,25).
* 👉 Detalle completo, con tablas y commits: [`docs/AUDITORIA_2026-10.md`](docs/AUDITORIA_2026-10.md).

### 2. Paridad entre lenguajes: que el C# haga lo que valida el Python
* **Harness .NET** ([`samples/csharp/parity_harness/`](samples/csharp/parity_harness/)): compila el **código real del bot sin abrir NinjaTrader** y compara barra a barra probabilidades, features y señales contra Python.
* **Resultado medido (100 % en las tres capas):** predicciones idénticas en **54/54 modelos**; features idénticas en **173/173 features** (`tol=1e-6`, 0 divergencias en 17.904 barras OOS 2026 H1); y señales idénticas en **23/23 detectores Tier1** (`Jaccard = 1.0000`, 0 diferencias en las 124.794 barras de MNQ 10m y en las 83.443 barras de MGC 15m 2023–2026 H1).
* **Divergencias encontradas y corregidas** (entre otras): desacoplamiento completo de `Tier1StrategyDetectors` a C# puro (sin referencias a `NinjaTrader.*`) con *resamplers* HTF causales (`15m`/`60m`/`240m`, bins UTC alineados a medianoche + `shift(1)` idénticos a `pandas.DataFrame.resample`) y Pitchfork causal en memoria $O(1)$; `Time[0]` convertido a UTC desde la zona del equipo; desviación muestral (`ddof=1`) en Bollinger, z-score de volumen, VWAP diario y delta proxy; niveles de sesión intradía causales (`cummax`/`cummin` + `ffill`); TPO/Volume Profile por puntos medios de bucket e invalidez tras sesiones dominicales `< 10` barras; ATR/RSI/ADX por media móvil simple frente a Wilder; precios crudos (`*_raw`) en niveles redondos; bloqueo de repetición de señales por detector; y `ForceClose` con ventana de 15 min.

### 3. Evaluador XGBoost en C# puro, sin dependencias
NinjaTrader 8 corre sobre .NET Framework 4.8 y no conviene arrastrar Newtonsoft ni runtimes de ML dentro del proceso. Por eso el proyecto incluye:
* [`HFT_BOT_ML_Common.cs`](samples/csharp/HFT_BOT_ML_Common.cs): lector de modelos XGBoost en JSON, con `base_score` convertido a *logit*, rama por defecto de los `NaN` por nodo (`default_left`), comparación en `float32` como XGBoost, validación estricta del número de features y **calibración isotónica** equivalente a `np.interp`.
* [`MiniJson.cs`](samples/csharp/MiniJson.cs): parser JSON recursivo propio, solo con `System.*`, con soporte para literales `NaN`/`Infinity` de Python/XGBoost, comparación ordinal $O(1)$ (`MatchLiteral`) y fallo explícito (`FormatException`) ante JSON corrupto.
* [`csharp_tests/`](samples/csharp/csharp_tests/): suite de 31 tests unitarios en C# (sin NuGet ni NinjaTrader, ejecutada en GitHub Actions) que verifica `MiniJson`, `XGBoostEvaluator`, `KellyZoneLookup` (*fail-closed*), `EnsembleDecisionEngine` y `GlobalRiskCoordinator`.

### 4. Diseño *fail-closed*
* `AllowRealAccount = false` por defecto: la estrategia solo envía órdenes en cuentas Sim/Playback.
* `RequireModels`: si el gráfico no tiene carpeta de modelos, la estrategia queda inerte.
* `KellyZoneLookup` *fail-closed*: si `kelly_thresholds.json` falta o es ilegible, el *strategy gate* bloquea todos los votos (`BlockedThreshold = 1.0`).
* `deploy.sh` ejecuta antes de copiar nada la **paridad de predicciones** y una **compilación completa** del addon.
* [`GlobalRiskCoordinator.cs`](samples/csharp/GlobalRiskCoordinator.cs): estado de riesgo compartido entre instancias (posiciones por instancia, *halts* por drawdown y *profit lock*, bloqueo horario y cierre forzado).

### 5. Rigor estadístico y pre-registro
* [`stats_significance.py`](samples/python/stats_significance.py): bootstrap por bloques semanales, *Deflated Sharpe Ratio*, PBO e IC95 sobre los trades.
* **Placebos obligatorios** antes de creer una EV: entrar una barra tarde y sortear el lado.
* Paquete `research/` con [**hipótesis pre-registradas** (`docs/HIPOTESIS.md`)](docs/HIPOTESIS.md) antes de ver retornos y [tests unitarios](samples/python/tests/test_research.py) de la contabilidad, la causalidad (sin información futura) y el calendario.

---

## 🧩 Muestras de código

Ver [`samples/README.md`](samples/README.md). Son ficheros reales extraídos sin modificar del repositorio privado. Dejo fuera los detectores de señal, los modelos y los datos.

## ⚠️ Aviso legal

Software con fines educativos y de investigación. Nada de lo aquí publicado constituye asesoramiento financiero ni una recomendación de inversión.

## 📄 Licencia

**GNU General Public License v3.0 (GPLv3)**. Consulta el archivo [`LICENSE`](LICENSE).
