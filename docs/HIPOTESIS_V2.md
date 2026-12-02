# Pre-registro de hipótesis v2 — Filtrado de régimen, Meta-Labeling con Purged CV y Multi-activo

Fecha de registro: **2026-11-01**, escrita y confirmada en git **ANTES** de calcular ningún retorno sobre estas hipótesis. Cualquier modificación posterior de reglas, hiperparámetros, ventanas o criterios se añadirá únicamente como enmienda fechada al final, sin alterar el texto original, y contabilizará como prueba adicional en el DSR.

---

## 1. Motivación y punto de partida

1. **Evidencia previa de [`docs/HIPOTESIS.md`](HIPOTESIS.md) (2026-10-13):** sobre 11 años de NQ (`2015–2026`), aprobaron tanto la evaluación (`2016–2024`) como el examen final (`2025–2026`) únicamente **H0b** (largo NQ con objetivo de volatilidad semanal, Sharpe `0,83` / `0,68`) y **H3** (deriva *overnight* `16:00 → 09:30` NY, Sharpe `0,57` / `0,94`). Ambas capturan prima de renta variable gestionada (beta larga) y sufren pérdidas severas en mercados bajistas (`2022`: H0b `−25k $`, H3 `−6,6k $` por contrato).
2. **Evidencia previa de [`docs/AUDITORIA_2026-10.md`](AUDITORIA_2026-10.md):** la arquitectura v1 (23 detectores intradía × 54 modelos XGBoost × 173 features, horizonte de 5 barras) memorizaba el *in-sample* (`PF 8–80`) con esperanza matemática nula fuera de muestra.
3. **Objetivo de esta Fase 4 (v2):** contrastar con disciplina de pre-registro si:
   - **Bloque A (NQ `2016–2026`):** un filtro causal de régimen, el dimensionamiento por volatilidad nocturna, un meta-modelo parsimonioso (8 variables causales a las `16:00` NY entrenado con *Purged & Embargoed CV*) o la cartera combinada `H0b + H3` aportan valor real fuera de muestra frente a `H3` y `H0b` puros, especialmente en la mitad que contiene el mercado bajista de `2022`.
   - **Bloque B (Multi-activo `2023–2026 H1`, `MNQ` + `MGC`):** las mismas reglas sin re-optimizar parámetros (`vol-targeting` semanal y sesión *overnight* `16:00 → 09:30` NY) funcionan en una clase de activo distinta (Oro, `MGC`) y mejoran el perfil rentabilidad/riesgo al combinarse al 50/50 en presupuesto de volatilidad con `MNQ`.

---

## 2. Datos, ejecución y periodos

### Bloque A — NQ (`MNQ`, 2 $/punto)
- **Fuente:** `data/NQ_continuous_ohlcv1m_2015-2026.csv` (`2015-11-13 → 2026-10-12`), mismo continuo ajustado por ratio y mismos precios `*_raw` de [`docs/HIPOTESIS.md`](HIPOTESIS.md).
- **Horarios (`America/New_York`):**
  - `open_0930`: `open` de la barra `09:30`.
  - `close_1530`: `close` de la barra `15:29`.
  - `close_1600`: `close` de la barra `15:59`.
  - `rth_high`, `rth_low`, `rth_vol`: máximo, mínimo y suma de volumen de las barras `09:30..15:59` (conocidos íntegramente a las `16:00`).
  - `last30_vol`: suma de volumen de las barras `15:30..15:59` (conocida a las `16:00`).
- **Costes:** `1,25` puntos por ida y vuelta y contrato (`2,50 $` en MNQ). Escenario de estrés: `×2` (`2,50` puntos).
- **Ventanas temporales:**
  - **Calentamiento inicial:** `2015-11-13 → 2017-12-31` (garantiza ≥ 2 años de historia inicial para los modelos *walk-forward* `H8a`/`H8b` y ≥ 252 sesiones para `SMA200` y percentiles expansivos).
  - **Evaluación común del Bloque A:** `2018-01-01 → 2024-12-31`, dividida en dos mitades: **`2018-01-01 → 2021-12-31`** y **`2022-01-01 → 2024-12-31`** (la segunda mitad incluye completo el mercado bajista de 2022). Para las reglas sin entrenamiento ML se reporta adicionalmente `2016–2024` como referencia.
  - **Examen final (bloqueado, una sola ejecución):** `2025-01-01 → 2026-10-12`, reservado exclusivamente a las hipótesis primarias que aprueben la evaluación `2018–2024`.

### Bloque B — Multi-activo Oro (`MGC`, 10 $/punto) y Cartera `MNQ + MGC`
- **Fuentes:** `data/MGC_continuous_ohlcv1m_2023-2026H1.csv` y `data/MNQ_continuous_ohlcv1m_2023-2026H1.csv` (`2023-01-02 → 2026-07-10`).
- **Costes:**
  - `MGC`: `0,60` puntos por ida y vuelta y contrato (`6,00 $` = 6 ticks de MGC, cubriendo comisión + 4–5 ticks de horquilla/deslizamiento). Estrés `×2`: `1,20` puntos (`12,00 $`).
  - `MNQ`: `1,25` puntos por ida y vuelta (`2,50 $`). Estrés `×2`: `2,50` puntos.
- **Ventanas temporales:**
  - **Evaluación:** `2023-01-03 → 2024-12-31` (mitades `2023` y `2024`).
  - **Confirmación fuera de muestra (una sola ejecución):** `2025-01-01 → 2026-07-10`.

---

## 3. Hipótesis registradas (`N = 9` pruebas: 6 en Bloque A + 3 en Bloque B)

### Bloque A — Filtrado, dimensionamiento, Meta-Labeling y Cartera sobre NQ

- **Referencias (no contabilizan como nuevas candidatas):** `H0b` (largo semanal con objetivo de volatilidad `TARGET = 1.000 $/día`, `com = 60`) y `H3` (largo 1 contrato `16:00 → 09:30` NY) evaluadas en la misma ventana `2018–2024`.

- **`H6a` (`H3_trend` — Primaria): Overnight con filtro de tendencia estructural (`SMA200`)**
  - **Regla:** al cierre de las `16:00` NY del día `t`, abrir largo 1 contrato hasta las `09:30` NY de `t+1` si `daily_close[t] > SMA200(daily_close)[t]`; `0` contratos en caso contrario.
  - **Variante `H6b` (`H3_volfilter`):** abrir largo 1 contrato overnight si la volatilidad realizada de 21 sesiones `std21(r_close)[t]` es inferior al **percentil 80 expansivo causal** de `std21(r_close)` hasta `t` (mínimo 252 observaciones previas).

- **`H7` (`H3_vt` — Primaria): Overnight con objetivo de volatilidad nocturna**
  - **Regla:** en lugar de 1 contrato fijo, dimensionar la operación overnight `16:00` de `t` → `09:30` de `t+1` con `w[t] = TARGET / sigma_on[t]`, con tope en `3×` la media expansiva causal de `w` hasta `t` (para evitar apalancamiento extremo tras rachas muy tranquilas).
  - **Causalidad estricta:** `sigma_on[t]` es la desviación EWMA (`com = 60`, `min_periods = 20`) del cambio nocturno en dólares de 1 contrato **cerrado hasta las `09:30` de `t`** (es decir, `on_ret[s-1 -> s] * close_1600_raw[s-1] * PV` para `s <= t`), nunca el overnight `t → t+1`.

- **`H8a` (`H3_meta_l2` — Primaria): Meta-Labeling logístico regularizado ($L_2$) con *Purged & Embargoed Walk-Forward***
  - **Etiqueta binaria:** `y[t] = 1` si el retorno overnight `t → t+1` supera el coste base por contrato (`on_ret[t -> t+1] > COST / close_1600_raw[t]`), `0` en caso contrario.
  - **Conjunto cerrado de 8 features causales conocidas a las `16:00` NY de `t`:**
    1. `r_intra`: retorno intradía `close_1600[t] / open_0930[t] - 1`.
    2. `r_last30`: retorno última media hora `close_1600[t] / close_1530[t] - 1`.
    3. `ibs`: `(close_1600[t] - rth_low[t]) / (rth_high[t] - rth_low[t])` (`0,5` si el denominador es 0).
    4. `vol_ratio`: `std21(r_close)[t] / std63(r_close)[t]`.
    5. `dist_sma200`: `(daily_close[t] / SMA200(daily_close)[t] - 1) / std21(r_close)[t]`.
    6. `r_5d`: `daily_close[t] / daily_close[t-5] - 1`.
    7. `on_mean5_z`: media de los últimos 5 retornos overnight **ya cerrados hasta `09:30` de `t`** dividida por `std21` de los retornos overnight cerrados.
    8. `last30_vol_share`: `last30_vol[t] / rth_vol[t]`.
  - **Entrenamiento *walk-forward* anual expansivo sin fugas:**
    - Para cada año `Y ∈ {2018, ..., 2024}`, el conjunto de entrenamiento contiene únicamente sesiones `< Y-01-01` cuyo intervalo `[t_entry, t_exit]` finaliza antes del inicio del conjunto de test y respeta un embargo de `5` sesiones (`PurgedEmbargoSplit`), con pesos por unicidad temporal (`sample_uniqueness_weights`).
    - Escalado `z-score` ajustado solo en entrenamiento (recortado a `[-4, +4]`, `NaN -> 0` tras estandarizar).
    - Modelo `H8a`: Regresión Logística con penalización $L_2$ fuerte (`reg_lambda = 10.0`, sin penalizar el intercepto).
    - Selección interna del umbral de probabilidad sobre `K = 4` pliegues temporales purgados (`embargo = 5` sesiones) dentro del conjunto de entrenamiento, eligiendo en la rejilla fija `{0.45, 0.50, 0.55}` el umbral que maximiza el Sharpe neto en validación interna (en caso de empate o si ninguno da Sharpe > 0, umbral por defecto `0.50`). Decisión en test: `1` contrato si `p[t] >= umbral`, `0` si `p[t] < umbral`.
  - **Variante `H8b` (`H3_meta_xgb`):** mismo protocolo, features, purga y rejilla de umbrales, usando un XGBoost somero fuertemente regularizado (`max_depth = 2`, `n_estimators = 40`, `learning_rate = 0.05`, `min_child_weight = 30`, `subsample = 0.7`, `colsample_bytree = 0.7`, `reg_lambda = 5.0`, `random_state = 42`).

- **`H9` (`Portfolio_H0b_H3vt` — Primaria): Cartera 50/50 en presupuesto de riesgo `H0b + H7`**
  - **Regla:** asignación fija al 50 % del presupuesto de riesgo entre la posición continua semanal (`0,5 × H0b`) y la posición puramente nocturna con objetivo de volatilidad (`0,5 × H7`), contabilizando los costes de transacción de ambas patas por separado.

### Bloque B — Multi-activo (`MGC` y Cartera `MNQ + MGC`)

- **`H10a` (`MGC_vol_target` — Primaria):** largo `MGC` con objetivo de volatilidad EWMA (`com = 60`, `min_periods = 20`, `TARGET = 1.000 $/día`) y rebalanceo semanal (`16:05` NY), réplica exacta de `H0b` sin tocar parámetros.
- **`H10b` (`MGC_overnight` — Primaria):** largo 1 contrato `MGC` de `16:00` NY a `09:30` NY del día siguiente (sesiones de Asia y Londres), réplica exacta de `H3` (se reporta la pata intradía `09:30 → 16:00` como contraste informativo, no como prueba).
- **`H11` (`CrossAsset_MNQ_MGC` — Primaria):** cartera multi-activo sin parámetros libres `0,5 × MNQ_H0b(TARGET) + 0,5 × MGC_H10a(TARGET)` sobre el calendario común de sesiones.

---

## 4. Criterios de aprobado (*Go / No-Go*)

### Bloque A (`2018-01-01 → 2024-12-31`, especificación primaria, coste base)
Una hipótesis aprueba si cumple **todos** los puntos aplicables:
1. **Rentabilidad ajustada al riesgo:** Sharpe anualizado neto `≥ 0,40` (`× √252`, incluyendo días a `0`).
2. **Significancia estadística:** IC95 del PnL medio diario por bootstrap de bloques semanales (`2.000` réplicas) con límite inferior `> 0`.
3. **Estabilidad temporal (incluyendo mercado bajista):** PnL neto `> 0` en **ambas** mitades: `2018–2021` y `2022–2024`.
4. **Robustez a fricción:** Sharpe neto `> 0` bajo coste de estrés `×2` (`2,50` pts).
5. **Valor añadido frente al *baseline* simple (Navaja de Ockham):**
   - Para `H6a`, `H6b`, `H7`, `H8a`, `H8b` (frente a `H3` en `2018–2024`): `Sharpe(H) - Sharpe(H3) >= +0,10` **o** reducción del *Max Drawdown* en `≥ 25 %` (a igual volatilidad ex-post para `H7`) manteniendo `Sharpe(H) >= Sharpe(H3) - 0,05`.
   - Para `H8a` y `H8b` (modelos ML): además, **placebo de permutación** — el Sharpe real debe superar el percentil 95 de `200` simulaciones que permutan por semanas completas la máscara de días activos `{0, 1}` (preservando la frecuencia de operación).
   - Para `H9` (cartera `H0b + H7`): `Sharpe(H9) >= max(Sharpe(H0b), Sharpe(H7)) + 0,05` y mayor ratio `Calmar` (`PnL anualizado / |MaxDD|`) que `H0b`.

Se informa el **DSR** sobre las `N = 9` pruebas registradas en este documento (y también con `N_total = 20` sumando las 11 de `docs/HIPOTESIS.md`).

### Bloque B (`2023-01-03 → 2024-12-31`, coste base)
1. Sharpe anualizado neto `≥ 0,40`.
2. PnL neto `> 0` tanto en `2023` como en `2024`.
3. Sharpe neto `> 0` con coste `×2`.
4. Para `H11` (cartera `MNQ + MGC`): `Sharpe(H11) > max(Sharpe(MNQ_H0b), Sharpe(MGC_H10a))` o reducción del *Max Drawdown* reescalado a igual volatilidad frente a `MNQ_H0b` solo. *(Nota metodológica: al disponer solo de 2 años en evaluación para MGC, el IC95 semanal tiene baja potencia estadística; se exige confirmación obligatoria en el tramo virgen `2025-01 → 2026-07`.)*

### Examen final (`2025-01 → 2026-10` en Bloque A; `2025-01 → 2026-07` en Bloque B)
Se ejecuta **una sola vez** únicamente para las hipótesis primarias que aprueben la evaluación: aprueba si mantiene **Sharpe neto `> 0`**, **PnL `> 0`** y, para las mejoras sobre `H3`/`H0b`, no degrada el Sharpe del *baseline* en más de `0,10` o mantiene menor drawdown reescalado.

---

## 5. Enmiendas
*(ninguna)*

---

## 6. Resultados (2026-11-01)

Código reproducible: `python -m research.run_v2` (evaluación) y `python -m research.run_v2 --block A --final --only H6a` / `--block B --final --only H10a,H11` (examen final ejecutado una sola vez tras sellar el pre-registro en el commit `b7d76c8`). Tablas completas en `output/research_v2/`.

### 6.1 Bloque A — Evaluación NQ (`2018-01-01 → 2024-12-31`, MNQ 2 $/pt, coste `1,25` pts = `2,50 $`)

| Hipótesis | Primaria | Sharpe | IC95 $/día | `2018–21` ($) | `2022–24` ($) | Sharpe coste×2 | MaxDD ($) | Calmar | Placebo p95 | DSR (`N=9`) | Días act. | PnL total ($) | ¿Aprueba? |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `H0b` *(ref. vol-target semanal)* | — | 0,658 | `[−4,01, +91,82]` | +62.326 | +19.906 | 0,657 | 29.032 | 0,395 | — | — | 1.806 | +82.232 | — |
| `H3` *(ref. overnight 1 ct)* | — | 0,622 | `[+0,06, +15,83]` | +11.096 | +3.302 | 0,434 | 8.754 | 0,230 | — | — | 1.746 | +14.398 | — |
| **`H6a` (`H3_trend`, `close > SMA200`)** | **Sí** | **0,893** | **`[+2,18, +16,25]`** | **+9.998** | **+6.501** | **0,708** | **3.625** | **0,635** | — | **0,954** | **1.370** | **+16.499** | **Sí** |
| `H6b` (`H3_volfilter`, `std21 < p80`) | No | 0,592 | `[−0,58, +11,82]` | +3.624 | +6.674 | 0,415 | 3.624 | 0,396 | — | 0,823 | 1.229 | +10.298 | No |
| `H7` (`H3_vt`, vol-target nocturno) | Sí | 0,626 | `[−4,13, +86,51]` | +62.286 | +13.861 | 0,386 | 37.515 | 0,283 | — | 0,847 | 1.746 | +76.147 | No |
| `H8a` (`H3_meta_l2`, Logística $L_2$) | Sí | 0,661 | `[+0,22, +16,29]` | +10.648 | +4.411 | 0,485 | 8.604 | 0,244 | 0,817 | 0,867 | 1.603 | +15.059 | No |
| `H8b` (`H3_meta_xgb`, XGB `depth=2`) | No | 0,423 | `[−2,45, +12,96]` | +5.561 | +3.817 | 0,261 | 8.245 | 0,159 | 0,859 | 0,688 | 1.433 | +9.377 | No |
| `H9` (`0,5 × H0b + 0,5 × H7`) | Sí | 0,734 | `[+3,52, +84,15]` | +62.306 | +16.883 | 0,599 | 30.722 | 0,360 | — | 0,905 | 1.806 | +79.189 | No |

- **Desglose en el mercado bajista `2022`:** `H3` pura operó `250` noches con `−6.580 $` de pérdida; **`H6a`** operó solo `15` noches con `−1.151 $` (**`−82,5 %`** de pérdida en el año bajista y **`−58,6 %`** de *Max Drawdown* en todo `2018–2024`). En ventana completa `2016–2024`, `H6a` alcanza Sharpe `0,858` frente a `0,571` de `H3`.
- **Navaja de Ockham sobre Meta-Labeling ML (`H8a` / `H8b`):** una vez eliminada toda fuga por solapamiento mediante `PurgedEmbargoSplit` (`embargo = 5` sesiones) y `sample_uniqueness_weights`, ni la regresión logística $L_2$ (`Sharpe 0,661 < 0,817` del placebo p95 de permutación semanal) ni XGBoost somero (`Sharpe 0,423`) superan la barrera de valor añadido sobre `H3`, mientras que la regla estructural sin parámetros libres `daily_close > SMA200` (`H6a`) alcanza **`DSR = 0,954 > 0,95`**.

### 6.2 Bloque A — Examen final fuera de muestra (`2025-01-01 → 2026-10-12`, virgen, una sola ejecución)

| Hipótesis | Sharpe | Sharpe coste×2 | `2025` ($) | `2026` ($) | MaxDD ($) | Calmar | Días act. | PnL total ($) | ¿Confirma OOS? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `H0b` *(ref.)* | 0,680 | 0,679 | +6.681 | +14.448 | 19.889 | 0,585 | 458 | +21.129 | — |
| `H3` *(ref.)* | 0,936 | 0,846 | +5.816 | +5.717 | 8.316 | 0,763 | 442 | +11.533 | — |
| **`H6a` (`H3_trend`)** | **1,281** | **1,191** | **+9.451** | **+3.843** | **4.472** | **1,636** | **374** | **+13.294** | **Sí** |

En el tramo virgen `2025–2026`, `H6a` eleva el Sharpe fuera de muestra de `0,936` a **`1,281`** (`1,191` con doble coste) y recorta el *Max Drawdown* un **`46,2 %`** (`4.472 $` vs `8.316 $`, evitando la sacudida bajista de abril de 2025 tras perder la `SMA200`). En la muestra completa `2016–2026` (10,8 años): Sharpe **`0,911`**, PnL **`+31.367 $`**, MaxDD **`4.472 $`**.

### 6.3 Bloque B — Evaluación Multi-activo (`2023-01-03 → 2024-12-31`, MGC 10 $/pt coste `0,60` pts + MNQ)

| Hipótesis | Primaria | Sharpe | IC95 $/día | `2023` ($) | `2024` ($) | Sharpe coste×2 | MaxDD ($) | Calmar | Días act. | PnL total ($) | ¿Aprueba? |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `MGC_bh` *(ref. 1 ct MGC)* | — | 0,867 | `[−5,02, +27,85]` | +1.275 | +4.328 | 0,867 | 2.812 | 0,973 | 512 | +5.603 | — |
| `MNQ_H0b` *(ref. vol-target MNQ)* | — | 1,167 | `[−13,87, +173,62]` | +24.716 | +16.065 | 1,167 | 15.499 | 1,285 | 492 | +40.781 | — |
| **`H10a` (`MGC_vol_target`)** | **Sí** | **0,952** | `[−27,51, +155,61]` | **+6.819** | **+25.023** | **0,950** | **18.044** | **0,862** | **491** | **+31.842** | **Sí** |
| `H10b` (`MGC_overnight` 1 ct) | Sí | 0,258 | `[−9,46, +14,42]` | −800 | +1.973 | −0,387 | 1.933 | 0,296 | 488 | +1.173 | No |
| **`H11` (`0,5 MNQ_H0b + 0,5 MGC_H10a`)** | **Sí** | **1,416** | **`[+6,30, +139,45]`** | **+15.768** | **+20.544** | **1,414** | **11.251** | **1,576** | **492** | **+36.312** | **Sí** |
| `MGC_intradia` *(contraste RTH)* | — | −0,645 | `[−14,08, +4,10]` | −963 | −1.593 | −1,384 | 3.929 | −0,318 | 489 | −2.556 | — |

### 6.4 Bloque B — Confirmación fuera de muestra (`2025-01-01 → 2026-07-10`, virgen, una sola ejecución)

| Hipótesis | Sharpe | IC95 $/día | `2025` ($) | `2026 H1` ($) | Sharpe coste×2 | MaxDD ($) | Calmar | Días act. | PnL total ($) | ¿Confirma OOS? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `MGC_bh` *(ref. 1 ct)* | 0,706 | `[−27,11, +86,76]` | +15.172 | −3.102 | 0,706 | 14.725 | 0,534 | 387 | +12.070 | — |
| `MNQ_H0b` *(ref.)* | 0,724 | `[−52,94, +153,30]` | +6.720 | +12.853 | 0,724 | 19.915 | 0,642 | 386 | +19.573 | — |
| **`H10a` (`MGC_vol_target`)** | **1,581** | **`[+16,41, +227,77]`** | **+47.984** | **−370** | **1,580** | **18.781** | **1,651** | **387** | **+47.614** | **Sí** |
| **`H11` (`CrossAsset_MNQ_MGC`)** | **1,514** | **`[+3,70, +164,88]`** | **+27.352** | **+6.241** | **1,514** | **12.096** | **1,808** | **387** | **+33.594** | **Sí** |

### 6.5 Lectura honesta y paso a ejecución v2 (`V2SessionEngine.cs` + `HFT_V2_Strategy.cs`)

1. **Qué sobrevive a 20 hipótesis pre-registradas (`11` en v1 + `9` en v2):** únicamente exposición estructural gestionada con baja rotación y cero sobreajuste de hiperparámetros:
   - **`H6a` (`MNQ` Overnight `16:00 → 09:30` NY con filtro `close > SMA200`):** elimina exposición intradía RTH y corta el grueso de los mercados bajistas prolongados (`2022`, abril `2025`), logrando Sharpe `0,893` en evaluación (`DSR = 0,954`) y **`1,281`** en OOS `2025–2026`.
   - **`H11` (`50 % MNQ_H0b + 50 % MGC_H10a`):** la descorrelación diaria entre renta variable tecnológica y oro (`ρ ≈ 0,16`) con objetivo de volatilidad semanal produce Sharpe **`1,416`** en `2023–2024` y **`1,514`** en `2025–2026 H1` (IC95 `> 0` en ambos tramos y ganancia positiva en todos los años y semestres). *(Advertencia honesta: `2023–2026` ha sido un ciclo alcista extraordinario para el oro; el histórico largo de `GC` debe tenerse presente antes de asignar capital real.)*
2. **Qué queda descartado:** tanto el ensamblado intradía complejo v1 (54 XGBoost × 173 features) como el meta-labeling diario ML sobre `H3` (`H8a` logístico y `H8b` XGBoost) no superan un placebo de permutación ni una media móvil simple de 200 sesiones cuando se evalúan sin fugas temporales.
3. **Implementación minimalista en NinjaTrader 8:** solo las reglas aprobadas (`H6a`, `H3`, `H0b`/`H10a`/`H11`) pasan a C# puro en `V2SessionEngine.cs` (0 referencias a `NinjaTrader.*`, paridad 100 % verificada con `tools/parity_v2.py` sobre los `3.815.577` minutos de NQ `2015–2026` y `1.220.662` minutos de MGC `2023–2026 H1`) y su adaptador ligero `HFT_V2_Strategy.cs` (`AllowRealAccount = false` por defecto, listo para validación forward en cuenta `Sim101`).

