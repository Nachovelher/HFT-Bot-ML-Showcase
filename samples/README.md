# 🧩 Muestras de código (`samples/`)

Ficheros reales extraídos sin modificar del repositorio privado (`Nachovelher/HFT_BOT_ML_Patched`). Se publican para que se pueda evaluar cómo diseño y programo; los detectores propietarios v1, el extractor de 173 features, los modelos entrenados y los datos de mercado no se incluyen.

> ✅ **Suites de tests autocontenidas y ejecutables directamente en este repositorio (y en GitHub Actions CI):**
> - **C# (.NET, `LangVersion 7.3`, sin NuGet ni NinjaTrader):** `dotnet run --project samples/csharp/csharp_tests/CsharpTests.csproj -c Release` (**50 tests** sobre `MiniJson`, `XGBoostEvaluator`, `KellyZoneLookup`, `EnsembleDecisionEngine`, `GlobalRiskCoordinator`, `V2SessionEngine` + `V2OrderGate` y `PureBarsExportEngine`).
> - **Python (`pytest`):** `pytest -v` (**36 tests** sobre continuo, sesiones, costes, causalidad, `PurgedEmbargoSplit`, meta-labeling v2, cargador `PureBars`, bootstrap semanal, DSR y PBO CSCV).

## C# / .NET (`samples/csharp/`)

| Archivo | Qué demuestra |
| :--- | :--- |
| [`V2SessionEngine.cs`](csharp/V2SessionEngine.cs) | **Motor v2 en C# 7.3 puro (0 refs NT8):** reglas pre-registradas `H6a`/`H3`/`H0b`/`H10a`/`H11`, calendario CME con festivos, `V2OrderGate` compatible con posiciones adoptadas y **paridad 100 % verificada** contra Python sobre >5 M de minutos (`NQ` + `MGC`). |
| [`PureBarsExportEngine.cs`](csharp/PureBarsExportEngine.cs) | **Exportador de barras `Pure*BarsType` en C# 7.3 puro:** drenaje FIFO de volumen y cola `Queue<PendingBarData>` por timestamp estricto (`<`) ante ráfagas en el mismo milisegundo, auditoría `vol_diff == 0`, 23 columnas causales UTC y escritura atómica `.tmp → .csv` + `.meta.json`. |
| [`HFT_BOT_ML_Common.cs`](csharp/HFT_BOT_ML_Common.cs) | Evaluador **XGBoost en C# puro**: `base_score` a *logit*, rama por defecto de los `NaN` por nodo, comparación en `float32`, validación estricta del número de features y **calibración isotónica** (`np.interp`). |
| [`MiniJson.cs`](csharp/MiniJson.cs) | **Parser JSON recursivo propio** sin dependencias (solo `System.*`), compatible con .NET Framework 4.8, con soporte de `NaN`/`Infinity`, comparación ordinal in-situ y validación estricta (`FormatException`). |
| [`EnsembleDecisionEngine.cs`](csharp/EnsembleDecisionEngine.cs) | **Motor de decisión v1** réplica del backtest de Python: votos con persistencia, empate como abstención, media de *log-odds*, *strategy gate* *fail-closed* (`KellyZoneLookup`), *cooldown* y log desacoplado (`EngineLog`). |
| [`GlobalRiskCoordinator.cs`](csharp/GlobalRiskCoordinator.cs) | **Estado compartido y concurrente** (`lock`) entre instancias: posiciones por instancia, *halt* por drawdown, *profit lock* con trinquete, bloqueo horario y cierre forzado. |
| [`csharp_tests/`](csharp/csharp_tests/) | **Runner de 50 tests unitarios en C#** sin dependencias externas que compila y verifica las fuentes reales de `samples/csharp/`. |
| [`parity_harness/`](csharp/parity_harness/) | **Harness .NET** de referencia que compila el código real del bot sin NinjaTrader y exporta features, señales, predicciones y sesiones v2 para contrastarlos contra Python. |

## Python (`samples/python/`)

| Archivo | Qué demuestra |
| :--- | :--- |
| [`research/purged_cv.py`](python/research/purged_cv.py) | **Purged & Embargoed CV en NumPy puro** (López de Prado): `PurgedEmbargoSplit`, `sample_uniqueness_weights` ($O(N+T)$), `CausalZScoreScaler` y `L2LogisticClassifier` por IRLS/Newton amortiguado. |
| [`research/v2_signals.py`](python/research/v2_signals.py) | Señales causales a las `16:00` NY, *vol-targeting* nocturno, *walk-forward* purgado y placebo de permutación semanal para [`docs/HIPOTESIS_V2.md`](../docs/HIPOTESIS_V2.md). |
| [`research/pure_bars_loader.py`](python/research/pure_bars_loader.py) | Cargador *fail-closed* de barras exportadas desde `Pure*BarsType` (invariantes OHLC, orden UTC, guarda `vol_diff` y `next_open_execution` sin cruces de sesión). |
| [`parity_v2.py`](python/parity_v2.py) | Script de validación de **paridad 100 % Python ⇄ C#** de `V2SessionEngine` sobre los datasets completos de `NQ` y `MGC`. |
| [`stats_significance.py`](python/stats_significance.py) | Significancia y robustez sobre los trades: bootstrap por bloques semanales, *Deflated Sharpe Ratio*, PBO e IC95. |
| [`validate_prediction_parity.py`](python/validate_prediction_parity.py) | Comprobación de paridad de probabilidades entre XGBoost en Python y el evaluador en C#. |
| [`research/`](python/research/) | Paquete base de investigación ([`docs/HIPOTESIS.md`](../docs/HIPOTESIS.md)): serie continua con *rolls* por volumen y ajuste por ratio, sesiones NY con DST, contabilidad de PnL y evaluación. |
| [`tests/`](python/tests/) | **36 tests `pytest`** (`test_research.py`, `test_research_v2.py`, `test_pure_bars_loader.py`, `test_stats_significance.py`) ejecutados automáticamente en GitHub Actions. |
