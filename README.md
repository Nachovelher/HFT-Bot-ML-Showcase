# 🤖 HFT_BOT_ML — Pipeline de ML Python ⇄ C# para NinjaTrader 8 (Showcase)

[![CI](https://github.com/Nachovelher/HFT-Bot-ML-Showcase/actions/workflows/ci.yml/badge.svg)](https://github.com/Nachovelher/HFT-Bot-ML-Showcase/actions/workflows/ci.yml)
[![Platform](https://img.shields.io/badge/platform-NinjaTrader%208-orange.svg)](https://ninjatrader.com/)
[![Stack](https://img.shields.io/badge/stack-Python%20%2B%20C%23%20%2F%20.NET-3776AB.svg)](#)
[![Tests](https://img.shields.io/badge/tests-86%20showcase%20%7C%2097%20full%20repo-brightgreen.svg)](samples/README.md)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Side Project](https://img.shields.io/badge/project-personal%20side--project-8a2be2.svg)](#)
[![Status](https://img.shields.io/badge/estado-investigaci%C3%B3n%20%C2%B7%20solo%20Sim%2FPlayback-orange.svg)](docs/AUDITORIA_2026-10.md)

> [!IMPORTANT]
> **Proyecto personal (*side-project*) desarrollado en mi tiempo libre como ejercicio de Ingeniería de Software**: un pipeline de entrenamiento y validación en Python, y un runtime de inferencia en C# dentro de NinjaTrader 8 que debe comportarse de forma bit-a-bit idéntica al pipeline. El dominio (micro-futuros CME) es el banco de pruebas; no busco un perfil de finanzas cuantitativas.
>
> **⚠️ Transparencia total sobre resultados (v1 vs. v2):**
> - **Arquitectura intradía v1 (`HFT_ML_Strategy`):** la auditoría ([`docs/AUDITORIA_2026-10.md`](docs/AUDITORIA_2026-10.md)) destapó un *leak* de selección en el cache de features; tras reentrenar sin fugas y demostrar paridad 100 % Python ⇄ C#, **no hay edge intradía demostrado**.
> - **Investigación pre-registrada y arquitectura v2 (`V2SessionEngine` + `HFT_V2_Strategy`):** con protocolo sellado en git antes de ver retornos ([`docs/HIPOTESIS.md`](docs/HIPOTESIS.md) y [`docs/HIPOTESIS_V2.md`](docs/HIPOTESIS_V2.md)), ni el meta-labeling ML con *Purged & Embargoed CV* (`H8a`/`H8b`) supera un placebo de permutación; sobreviven únicamente dos reglas estructurales sin sobreajuste (`H6a` overnight filtrado por `SMA200` y `H11` cartera multi-activo `50 % MNQ + 50 % MGC` con *vol-target* semanal), ambas limitadas a **Sim/Playback** (`AllowRealAccount = false` por defecto, *fail-closed*).
>
> 🔒 El repositorio completo (**13 ficheros C# runtime · 9.093 LOC + 13 ficheros C# tools/tests · 1.851 LOC, y 60 módulos Python · 21.451 LOC; 97 tests = 59 C# + 38 Python**) es privado. Aquí publico la arquitectura, la auditoría, los pre-registros de hipótesis y **muestras reales de código ejecutables en CI dentro de [`samples/`](samples/)** (**86 tests en CI: 50 C# + 36 Python**). Disponible para revisión de código en directo durante procesos de selección.

---

## 🏗️ Arquitectura

```mermaid
flowchart LR
    subgraph PY["Python — investigación, entrenamiento y validación"]
        D["CSV continuo 1m / Pure*BarsType"] --> R["resample + pure_bars_loader (fail-closed)"]
        R --> F["v1: 173 features · 126 detectores · XGBoost"]
        R --> V2P["v2: PurgedEmbargoSplit · v2_signals · 20 hipótesis"]
        F --> V["Validación OOS: bootstrap · DSR · PBO · placebos"]
        V2P --> V
    end

    subgraph CS["C# 7.3 puro — runtime NinjaTrader 8 (0 refs NT8 en motores)"]
        X["v1: FullFeatureExtractor (173) -> Tier1 (23) -> Ensemble"] --> H["HFT_ML_Strategy (Unmanaged)"]
        V2C["v2: V2SessionEngine + V2OrderGate"] --> H2["HFT_V2_Strategy (Managed, Sim/Playback)"]
        PB["PureBarsExportEngine (FIFO + timestamp estricto)"] --> EXP["PureBarsExporter -> CSV + .meta.json"]
        G["GlobalRiskCoordinator (riesgo cuenta)"] --> H
        G --> H2
    end

    EXP -. "puente de barras reales (910..913)" .-> R
    P["Parity harness (.NET): compila el C# real sin NT8"] -. "paridad 100 % v1 y v2" .-> V2P
    P -.-> V2C
```

---

## 🧠 Historias de ingeniería (lo que realmente demuestra el proyecto)

### 1. Auditoría propia: detectar y corregir un *leak* de selección (v1)
* **Mecanismo:** el cache de features solo contenía las barras cuyas etiquetas *long y short* se resolvían en 5 barras: una condición sobre el **futuro** (~55 % de las barras). El resto se rellenaba con `NaN`, así que el meta-modelo aprendió «`NaN` = pérdida» y entre el 98 % y el 100 % de los trades «validados» caían en barras que ya se sabía que iban a resolverse.
* **Corrección:** cache con **todas** las barras, y guardas que **abortan** el entrenamiento y el backtest si la cobertura es inferior al 99 %.
* **Re-validación honesta:** EV fuera de muestra ≈ 0 o negativa en las 8 mediciones (4 patas × 2 años). Tras reentrenar sin leak, ninguna pata se distingue del azar frente a placebos (DSR ≤ 0,25).
* 👉 Detalle completo, con tablas y commits: [`docs/AUDITORIA_2026-10.md`](docs/AUDITORIA_2026-10.md).

### 2. Fase 4: Pre-registro estricto, *Purged CV* y Navaja de Ockham (`docs/HIPOTESIS_V2.md`)
* **Pre-registro sellado antes de ver retornos:** 20 hipótesis acumuladas (`11` en [`docs/HIPOTESIS.md`](docs/HIPOTESIS.md) + `9` en [`docs/HIPOTESIS_V2.md`](docs/HIPOTESIS_V2.md)) con evaluación separada y **examen final virgen** ejecutado una única vez (`2025–2026`).
* **Validación cruzada sin fugas en NumPy puro ([`purged_cv.py`](samples/python/research/purged_cv.py)):** implementa `PurgedEmbargoSplit` (purga por solapamiento temporal + embargo de 5 sesiones), `sample_uniqueness_weights` ($O(N + T)$), `CausalZScoreScaler` y `L2LogisticClassifier` por IRLS/Newton amortiguado.
* **Resultado empírico (Navaja de Ockham):** eliminadas las fugas temporales, ni la regresión logística $L_2$ (`H8a`, Sharpe `0,661 < 0,817` placebo p95) ni XGBoost somero (`H8b`, Sharpe `0,423`) superan un placebo de permutación semanal. Solo aprueban evaluación y examen final virgen dos reglas estructurales sin hiperparámetros sobreajustados:
  * **`H6a` (`MNQ` Overnight `16:00 → 09:30` NY con filtro `close > SMA200`):** Sharpe `0,893` en evaluación (`DSR = 0,954`, `−58,6 %` MaxDD vs `H3`) y **`1,281`** en examen final virgen `2025–2026` (`−46,2 %` MaxDD).
  * **`H11` (cartera multi-activo `50 % MNQ + 50 % MGC` con *vol-target* semanal):** Sharpe `1,416` (`2023–2024`) y **`1,514`** OOS (`2025–2026 H1`), con nota explícita de cautela por el ciclo alcista del oro en ese periodo.
* **Motor minimalista C# 7.3 puro ([`V2SessionEngine.cs`](samples/csharp/V2SessionEngine.cs)):** 0 referencias a `NinjaTrader.*`, compatible con calendario CME (festivos/cierres cortos), gestión segura de posiciones adoptadas (`V2OrderGate`) y **paridad 100 % verificada** con [`parity_v2.py`](samples/python/parity_v2.py) sobre **3.815.577 minutos de NQ (`2015–2026`)** y **1.220.662 minutos de MGC (`2023–2026 H1`)**.

### 3. Paridad entre lenguajes al 100 % (v1 y v2)
* **Harness .NET** ([`samples/csharp/parity_harness/`](samples/csharp/parity_harness/)): compila el **código real del bot sin abrir NinjaTrader** y compara barra a barra contra Python:
  * **v1:** predicciones **54/54 modelos**, features **173/173** (`tol=1e-6`, 0 divergencias en 17.904 barras OOS) y señales **23/23 detectores Tier1** (`Jaccard = 1.0000`, 0 diferencias en 124.794 barras MNQ 10m y 83.443 barras MGC 15m).
  * **v2:** **100 % de paridad** sesión a sesión en fechas RTH, `SMA(200)`, `EWMA(com=60)`, decisiones `H3`/`H6a` y máscara semanal CME en **>5 millones de barras de 1 minuto** (`NQ` + `MGC`).

### 4. Puente NT8 → Python para barras alternativas `Pure*BarsType` (`PureBarsExportEngine.cs`)
* Para investigar sobre barras OHLC reales no temporales (`PureDeltaImbalance 910`, `PureDollar 911`, `PureReversal 912`, `PureAdaptiveRange 913` de [`Pure-NT8-OrderFlow-Showcase`](https://github.com/Nachovelher/Pure-NT8-OrderFlow-Showcase)) sin *Tick Replay*:
* **[`PureBarsExportEngine.cs`](samples/csharp/PureBarsExportEngine.cs)** (C# 7.3 puro, 0 refs NT8): sincronización exacta tick → barra por **drenaje FIFO de volumen** y cola `Queue<PendingBarData>` con **drenaje por timestamp estricto (`<`)** para resolver ráfagas de varias barras cerrando en el mismo milisegundo (donde NT8 entrega todos los `BarsInProgress == 0` antes de los ticks en `BarsInProgress == 1`), manteniendo auditoría `vol_diff == 0`, 23 columnas causales UTC y escritura atómica `.tmp → .csv` + `.meta.json`.
* **[`pure_bars_loader.py`](samples/python/research/pure_bars_loader.py)**: cargador *fail-closed* en Python que valida invariantes OHLC, orden cronológico UTC, tasa de desajuste `vol_diff` y ejecución causal `next_open_execution` bloqueando cruces de sesión.

### 5. Evaluador XGBoost en C# puro, diseño *fail-closed* y CI bilingüe
* [`HFT_BOT_ML_Common.cs`](samples/csharp/HFT_BOT_ML_Common.cs) + [`MiniJson.cs`](samples/csharp/MiniJson.cs): inferencia XGBoost y parser JSON propios en C# puro (.NET Framework 4.8 / LangVersion 7.3), con `base_score` en *logit*, `default_left` para `NaN`, comparación `float32` y calibración isotónica.
* [`GlobalRiskCoordinator.cs`](samples/csharp/GlobalRiskCoordinator.cs): riesgo compartido con `lock` entre instancias (drawdown diario, *profit lock* con trinquete, bloqueo horario, cierre forzado) y `AllowRealAccount = false` por defecto.
* **Suite CI ejecutable en este repo (GitHub Actions):** **50 tests unitarios C#** (`dotnet run --project samples/csharp/csharp_tests/CsharpTests.csproj -c Release`, sin NuGet ni NT8) + **36 tests `pytest`** (Python 3.11 / 3.12). En el repositorio privado completo: **97 tests (59 C# + 38 Python)**.

---

## 🧩 Muestras de código

Ver [`samples/README.md`](samples/README.md). Son ficheros reales extraídos sin modificar del repositorio privado. Se mantienen fuera los detectores propietarios de señal v1, el extractor completo de 173 features, los modelos entrenados y los datos de mercado.

## ⚠️ Aviso legal

Software con fines educativos y de investigación. Nada de lo aquí publicado constituye asesoramiento financiero ni una recomendación de inversión.

## 📄 Licencia

**GNU General Public License v3.0 (GPLv3)**. Consulta el archivo [`LICENSE`](LICENSE).
