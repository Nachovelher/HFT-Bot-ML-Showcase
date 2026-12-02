// =====================================================================
// V2SessionEngine.cs
//
// Motor de decisión v2 en C# 7.3 PURO (0 referencias a NinjaTrader.*),
// réplica exacta de las estrategias que aprobaron la evaluación y el
// examen final fuera de muestra en docs/HIPOTESIS.md y docs/HIPOTESIS_V2.md:
//
//   1. OvernightTrend_H6a (H3 + filtro causal daily_close > SMA200):
//      - Entra largo a las 16:00 NY (cierre de la barra que empieza en 15:59)
//        si y solo si existen >= 200 cierres diarios RTH y daily_close > SMA200.
//      - Sale a las 09:30 NY de la siguiente sesión RTH.
//      - Resultados NQ: Sharpe 0,893 en eval 2018-24 (DSR 0,954, -58,6 % MaxDD
//        vs H3) y Sharpe 1,281 en examen final virgen 2025-26 (-46,2 % MaxDD).
//
//   2. OvernightRaw_H3 (H3 sin filtro SMA200):
//      - Largo 16:00 NY -> 09:30 NY en todas las sesiones con cierre 16:00.
//
//   3. WeeklyVolTarget_H0b (H0b en MNQ / H10a en MGC / patas 50-50 de H11):
//      - contratos = TargetRiskUsd / sigma_ewma60(dollar_chg_diario)
//      - Rebalanceo semanal el último día hábil de la semana en CME, ejecutado
//        en la primera barra >= 16:05 NY (con fallback causal si cierre corto).
//
// Convención de timestamps:
//   `barStartUtc` es el INICIO de la barra de 1 minuto en UTC (igual que
//   `ts_event` de Databento). En NinjaTrader 8, donde `Time[0]` etiqueta el
//   CIERRE de la barra de 1 minuto, el adaptador pasa `BarUtc(Time[0]).AddMinutes(-1)`.
// =====================================================================

using System;

namespace HFT_BOT_ML
{
    public enum V2StrategyMode
    {
        OvernightTrend_H6a = 0,
        OvernightRaw_H3 = 1,
        WeeklyVolTarget_H0b = 2
    }

    public enum V2OrderAction
    {
        None = 0,
        Enter = 1,
        Trim = 2,
        ExitAll = 3
    }

    public sealed class V2OrderPlan
    {
        public V2OrderAction Action;
        public int Quantity;
        public string SignalName;
        public string FromEntrySignal;
    }

    /// <summary>
    /// Reglas del adaptador NinjaScript sobre CUÁNDO y CÓMO enviar órdenes,
    /// renderizar el panel y diagnosticar el gráfico, separadas del adaptador
    /// para poder probarlas sin NinjaTrader (tools/csharp_tests).
    /// </summary>
    public static class V2OrderGate
    {
        public const string EntrySignalName = "V2_Long";
        public const string TrimSignalName = "V2_Trim";
        public const string ExitSignalName = "V2_Exit";

        /// <summary>
        /// Cadena vacía para `fromEntrySignal` en ExitLong: con IsAdoptAccountPositionAware = true,
        /// una posición adoptada tras reiniciar NT8 no tiene señal de entrada "V2_Long". Pasar
        /// "V2_Long" haría que NT8 ignore el recorte o el cierre; con "" cierra/recorta FIFO tanto
        /// entradas propias como posiciones adoptadas (la estrategia solo gestiona una posición larga).
        /// </summary>
        public const string ExitFromEntrySignal = "";

        /// <summary>
        /// ¿Se envían órdenes en esta barra? Los modos de posición permanente
        /// (WeeklyVolTarget) NO simulan órdenes durante la carga histórica de un
        /// gráfico: su posición virtual casi nunca queda plana y, con
        /// StartBehavior.WaitUntilFlat, la estrategia no llegaría a operar en tiempo
        /// real. En Strategy Analyzer (todo es histórico) sí se envían. Los modos
        /// Overnight quedan planos cada mañana y no necesitan la excepción.
        /// </summary>
        public static bool ShouldSubmitOrders(V2StrategyMode mode, bool isHistorical, bool isStrategyAnalyzer)
        {
            if (!isHistorical || isStrategyAnalyzer)
                return true;
            return mode != V2StrategyMode.WeeklyVolTarget_H0b;
        }

        /// <summary>
        /// Entrada desde plano con la cuenta ya posicionada en el instrumento: la
        /// estrategia no conoce esa posición (reinicio de NT8 con la posición viva, otra
        /// estrategia u operación manual) y abrir encima la duplicaría.
        /// accountNetQuantity: contratos netos de la cuenta (+ largo, − corto).
        /// </summary>
        public static bool IsEntryBlockedByAccount(int strategyLongQuantity, int accountNetQuantity)
        {
            return strategyLongQuantity <= 0 && accountNetQuantity != 0;
        }

        /// <summary>Entradas de margen por contrato de tope (ver RequiredEntriesPerDirection).</summary>
        public const int EntriesPerContract = 100;

        /// <summary>
        /// EntriesPerDirection que nunca limita al adaptador. Cada ampliación es una entrada
        /// más y NinjaTrader ignora EN SILENCIO las que superan el límite; una posición
        /// permanente que recorta y vuelve a ampliar acumula entradas sin pasar por plano,
        /// así que un límite igual a maxContracts podría agotarse. El tope real de
        /// contratos lo pone el motor (GetTargetContractsRounded), no este límite.
        /// </summary>
        public static int RequiredEntriesPerDirection(int maxContracts)
        {
            return (maxContracts < 1 ? 1 : maxContracts) * EntriesPerContract;
        }

        /// <summary>
        /// Planifica la orden Managed necesaria para reconciliar la posición larga actual
        /// con el objetivo entero del motor. Todas las salidas/recortes usan
        /// `FromEntrySignal = ""` para funcionar también sobre posiciones adoptadas.
        /// </summary>
        public static V2OrderPlan PlanLongOrder(int currentLongQty, int desiredQty)
        {
            int cur = currentLongQty < 0 ? 0 : currentLongQty;
            int tgt = desiredQty < 0 ? 0 : desiredQty;

            if (tgt == 0)
            {
                if (cur > 0)
                {
                    return new V2OrderPlan
                    {
                        Action = V2OrderAction.ExitAll,
                        Quantity = cur,
                        SignalName = ExitSignalName,
                        FromEntrySignal = ExitFromEntrySignal
                    };
                }
                return new V2OrderPlan
                {
                    Action = V2OrderAction.None,
                    Quantity = 0,
                    SignalName = "",
                    FromEntrySignal = ""
                };
            }

            if (tgt == cur)
            {
                return new V2OrderPlan
                {
                    Action = V2OrderAction.None,
                    Quantity = 0,
                    SignalName = "",
                    FromEntrySignal = ""
                };
            }

            if (tgt > cur)
            {
                return new V2OrderPlan
                {
                    Action = V2OrderAction.Enter,
                    Quantity = tgt - cur,
                    SignalName = EntrySignalName,
                    FromEntrySignal = ""
                };
            }

            return new V2OrderPlan
            {
                Action = V2OrderAction.Trim,
                Quantity = cur - tgt,
                SignalName = TrimSignalName,
                FromEntrySignal = ExitFromEntrySignal
            };
        }

        /// <summary>
        /// Limita el repintado del panel en carga histórica (p. ej. 320 días de 1m ≈ 440k barras)
        /// incluso cuando una cuenta real está bloqueada por AllowRealAccount=false.
        /// </summary>
        public static bool ShouldRenderPanel(bool showPanel, bool isRealtime, int currentBar, int totalBars)
        {
            if (!showPanel)
                return false;
            if (isRealtime)
                return true;
            if (totalBars <= 0 || currentBar < 0)
                return false;
            int lastHistBar = totalBars >= 2 ? (totalBars - 2) : 0;
            return currentBar == lastHistBar;
        }

        /// <summary>
        /// True cuando la posición larga se ha reducido (recorte parcial V2_Trim o cierre total),
        /// momento en que cambia el PnL realizado de la cuenta y conviene sincronizar GlobalRiskCoordinator.
        /// </summary>
        public static bool ShouldPublishRealizedPnL(int previousLongQty, int currentLongQty)
        {
            return previousLongQty > 0 && currentLongQty < previousLongQty;
        }

        /// <summary>Sesiones RTH mínimas que necesita el motor antes de poder emitir señales.</summary>
        public static int RequiredWarmupRthDays(V2StrategyMode mode)
        {
            if (mode == V2StrategyMode.OvernightTrend_H6a)
                return 200;
            if (mode == V2StrategyMode.WeeklyVolTarget_H0b)
                return 21; // 20 retornos diarios para EWMA60 (min_periods = 20)
            return 0;
        }

        /// <summary>
        /// Devuelve un aviso si al entrar en tiempo real el gráfico no cargó suficientes
        /// sesiones RTH para calentar el modo activo, o null si ya está listo.
        /// </summary>
        public static string GetWarmupWarning(V2StrategyMode mode, int rthDayCount)
        {
            int required = RequiredWarmupRthDays(mode);
            if (rthDayCount >= required)
                return null;

            if (mode == V2StrategyMode.OvernightTrend_H6a)
            {
                return string.Format(
                    "Histórico insuficiente para H6a (SMA200): {0}/{1} días RTH cargados. "
                    + "La estrategia no abrirá entradas hasta completar {1} sesiones; subir 'Days to load' a >= 320.",
                    rthDayCount, required);
            }

            return string.Format(
                "Histórico insuficiente para WeeklyVolTarget (EWMA60): {0}/{1} días RTH cargados. "
                + "El objetivo seguirá en 0 ct hasta completar {1} sesiones; subir 'Days to load' a >= 180 (recomendado >= 320).",
                rthDayCount, required);
        }

        /// <summary>
        /// Devuelve un aviso si la política de fusión de vencimientos (MergePolicy) del instrumento
        /// en NT8 puede distorsionar SMA200 / EWMA60, o null si no aplica o es adecuada.
        /// </summary>
        public static string GetMergePolicyWarning(V2StrategyMode mode, string effectiveMergePolicyName)
        {
            if (mode == V2StrategyMode.OvernightRaw_H3 || string.IsNullOrEmpty(effectiveMergePolicyName))
                return null;

            if (string.Equals(effectiveMergePolicyName, "MergeNonBackAdjusted", StringComparison.OrdinalIgnoreCase))
            {
                return string.Format(
                    "MergePolicy={0} para {1}: los saltos de rollover entran sin ajustar en daily_close, "
                    + "distorsionando EWMA60 y SMA200. Recomendado: MergeBackAdjusted.",
                    effectiveMergePolicyName, mode);
            }

            if (string.Equals(effectiveMergePolicyName, "DoNotMerge", StringComparison.OrdinalIgnoreCase))
            {
                return string.Format(
                    "MergePolicy={0} para {1}: un único vencimiento suele carecer de histórico líquido de 1m "
                    + "suficiente para SMA200 / EWMA60. Recomendado: MergeBackAdjusted en serie continua.",
                    effectiveMergePolicyName, mode);
            }

            return null;
        }
    }

    public sealed class V2SessionSnapshot
    {
        public DateTime DateNy;
        public double DailyClose;
        public double DailyCloseRaw;
        public bool HasClose1600;
        public double Sma200;
        public double EwmaSigmaUsd;
        public double VolTargetContracts;
        public bool IsWeekEnd;
        public double WeeklyHeldContracts;
        public int H6aDecision;
        public int H3Decision;
    }

    public sealed class V2SessionEngine
    {
        public const int M_0930 = 570;
        public const int M_1559 = 959;
        public const int M_1605 = 965;
        public const int M_1700 = 1020;

        private const int SMA_WINDOW = 200;
        private const double EWMA_COM = 60.0;
        private const int EWMA_MIN_PERIODS = 20;

        private static readonly TimeZoneInfo NyTz = ResolveNewYorkTz();

        private readonly V2StrategyMode _mode;
        private readonly double _pointValue;
        private readonly double _targetRiskUsd;
        private readonly int _fixedContracts;

        // Ventana circular SMA(200) sobre daily_close
        private readonly double[] _smaBuf = new double[SMA_WINDOW];
        private int _smaIdx;
        private int _rthDayCount;
        private double _smaSum;
        private double _lastSma200 = double.NaN;

        // EWMA(com=60, adjust=False, min_periods=20) de (dollar_chg^2)
        private bool _hasPrevDaily;
        private double _prevDailyClose;
        private double _prevDailyCloseRaw;
        private int _ewmaValidCount;
        private double _ewmaSq;
        private double _lastEwmaSigma = double.NaN;
        private double _lastVolTarget;

        // Estado de acumulación RTH del día en curso
        private bool _hasPendingRth;
        private DateTime _pendingRthDate;
        private double _pendingDailyClose;
        private double _pendingDailyCloseRaw;
        private bool _pendingHas1600;

        // Estado de posición Overnight (H6a / H3)
        private bool _overnightActive;
        private DateTime _overnightEntryDate;
        private int _lastH6aDecision;
        private int _lastH3Decision;

        // Estado de posición Weekly Vol-Target (H0b / H10a / H11)
        private bool _hasArmedWeekly;
        private DateTime _armedWeeklyDate;
        private double _armedWeeklyTarget;
        private double _currentWeeklyTarget;

        private V2SessionSnapshot _lastFinalizedSession;

        public V2SessionEngine(
            V2StrategyMode mode,
            double pointValue = 2.0,
            double targetRiskUsd = 1000.0,
            int fixedContracts = 1)
        {
            if (pointValue <= 0.0) throw new ArgumentOutOfRangeException("pointValue");
            if (targetRiskUsd <= 0.0) throw new ArgumentOutOfRangeException("targetRiskUsd");
            if (fixedContracts < 1) throw new ArgumentOutOfRangeException("fixedContracts");

            _mode = mode;
            _pointValue = pointValue;
            _targetRiskUsd = targetRiskUsd;
            _fixedContracts = fixedContracts;
        }

        public V2StrategyMode Mode { get { return _mode; } }
        public int RthDayCount { get { return _rthDayCount; } }
        public double LastSma200 { get { return _lastSma200; } }
        public double LastEwmaSigmaUsd { get { return _lastEwmaSigma; } }
        public bool IsOvernightActive { get { return _overnightActive; } }
        public double CurrentWeeklyTarget { get { return _currentWeeklyTarget; } }
        public V2SessionSnapshot LastFinalizedSession { get { return _lastFinalizedSession; } }
        public Action<V2SessionSnapshot> OnSessionFinalized;

        public double TargetContractsExact
        {
            get
            {
                if (_mode == V2StrategyMode.WeeklyVolTarget_H0b)
                    return _currentWeeklyTarget;
                return _overnightActive ? (double)_fixedContracts : 0.0;
            }
        }

        public int GetTargetContractsRounded(int maxContracts)
        {
            if (maxContracts <= 0) return 0;
            double exact = TargetContractsExact;
            if (double.IsNaN(exact) || double.IsInfinity(exact) || exact <= 0.0)
                return 0;
            int rounded = (int)Math.Round(exact, MidpointRounding.AwayFromZero);
            if (rounded < 0) return 0;
            return rounded > maxContracts ? maxContracts : rounded;
        }

        /// <summary>
        /// Procesa una barra de 1 minuto identificada por su instante de INICIO en UTC.
        /// Devuelve true si en esta barra se cerró y consolidó una sesión RTH diaria.
        /// </summary>
        public bool OnMinuteBar(
            DateTime barStartUtc,
            double open,
            double close,
            double openRaw,
            double closeRaw)
        {
            if (double.IsNaN(open) || double.IsNaN(close) || double.IsNaN(openRaw) || double.IsNaN(closeRaw))
                return false;

            DateTime utc = barStartUtc.Kind == DateTimeKind.Utc
                ? barStartUtc
                : DateTime.SpecifyKind(barStartUtc, DateTimeKind.Utc);
            DateTime ny = TimeZoneInfo.ConvertTimeFromUtc(utc, NyTz);
            DateTime nyDate = ny.Date;
            int hm = ny.Hour * 60 + ny.Minute;

            bool finalized = false;

            // 1. Si quedó una sesión RTH abierta sin barra 15:59 (cierre anticipado festivo)
            //    y ya pasamos de las 15:59 o cambiamos de fecha, consolidarla ahora.
            if (_hasPendingRth && (nyDate > _pendingRthDate || (nyDate == _pendingRthDate && hm > M_1559)))
            {
                FinalizePendingRthDay(nyDate, hm);
                finalized = true;
            }

            // 2. Si había un rebalanceo semanal armado esperando [16:05, 17:00) y ya pasó
            //    esa ventana sin barras (p.ej. festivo con cierre temprano), ejecutarlo.
            if (_hasArmedWeekly && (nyDate > _armedWeeklyDate || (nyDate == _armedWeeklyDate && hm >= M_1700)))
            {
                _currentWeeklyTarget = _armedWeeklyTarget;
                _hasArmedWeekly = false;
            }

            // 3. Salida Overnight a las 09:30:00 NY (cierre de barra 09:29 si hay Globex,
            //    o barra 09:30 si el stream solo trae RTH) en un día posterior a la entrada.
            if (_overnightActive && hm >= (M_0930 - 1) && hm <= M_1559 && nyDate > _overnightEntryDate)
            {
                _overnightActive = false;
            }

            // 4. Acumulación de sesión RTH (09:30..15:59 NY)
            if (hm >= M_0930 && hm <= M_1559)
            {
                _hasPendingRth = true;
                _pendingRthDate = nyDate;
                _pendingDailyClose = close;
                _pendingDailyCloseRaw = closeRaw;
                if (hm == M_1559)
                {
                    _pendingHas1600 = true;
                    FinalizePendingRthDay(nyDate, hm);
                    finalized = true;
                }
            }

            // 5. Ejecución del rebalanceo semanal en la primera barra [16:05, 17:00) NY
            if (_hasArmedWeekly && nyDate == _armedWeeklyDate && hm >= M_1605 && hm < M_1700)
            {
                _currentWeeklyTarget = _armedWeeklyTarget;
                _hasArmedWeekly = false;
            }

            return finalized;
        }

        /// <summary>Fuerza la consolidación si el stream termina tras un cierre temprano sin barra posterior.</summary>
        public bool FlushPendingSession()
        {
            if (!_hasPendingRth && !_hasArmedWeekly) return false;
            bool fin = false;
            if (_hasPendingRth)
            {
                FinalizePendingRthDay(DateTime.MaxValue, 0);
                fin = true;
            }
            if (_hasArmedWeekly)
            {
                _currentWeeklyTarget = _armedWeeklyTarget;
                _hasArmedWeekly = false;
            }
            return fin;
        }

        private void FinalizePendingRthDay(DateTime triggerNyDate, int triggerHm)
        {
            DateTime rthDate = _pendingRthDate;
            double dc = _pendingDailyClose;
            double dcRaw = _pendingDailyCloseRaw;
            bool has1600 = _pendingHas1600;

            _hasPendingRth = false;
            _pendingHas1600 = false;

            // Actualizar SMA(200) sobre daily_close
            if (_rthDayCount >= SMA_WINDOW)
                _smaSum -= _smaBuf[_smaIdx];
            _smaBuf[_smaIdx] = dc;
            _smaSum += dc;
            _smaIdx = (_smaIdx + 1) % SMA_WINDOW;
            _rthDayCount++;
            _lastSma200 = _rthDayCount >= SMA_WINDOW ? (_smaSum / SMA_WINDOW) : double.NaN;

            // Actualizar EWMA(com=60, adjust=False, min_periods=20) sobre dchg = r_close * prev_raw * pv
            if (_hasPrevDaily && _prevDailyClose != 0.0)
            {
                double rClose = dc / _prevDailyClose - 1.0;
                double dchg = rClose * _prevDailyCloseRaw * _pointValue;
                double sq = dchg * dchg;
                if (_ewmaValidCount == 0)
                {
                    _ewmaSq = sq;
                }
                else
                {
                    const double alpha = 1.0 / (1.0 + EWMA_COM);
                    _ewmaSq = alpha * sq + (1.0 - alpha) * _ewmaSq;
                }
                _ewmaValidCount++;
            }
            _hasPrevDaily = true;
            _prevDailyClose = dc;
            _prevDailyCloseRaw = dcRaw;

            if (_ewmaValidCount >= EWMA_MIN_PERIODS && _ewmaSq > 0.0)
            {
                _lastEwmaSigma = Math.Sqrt(_ewmaSq);
                _lastVolTarget = _targetRiskUsd / _lastEwmaSigma;
            }
            else
            {
                _lastEwmaSigma = double.NaN;
                _lastVolTarget = 0.0;
            }

            // Decisiones Overnight (H3 y H6a) al cierre 16:00 NY
            _lastH3Decision = has1600 ? 1 : 0;
            _lastH6aDecision = (has1600 && _rthDayCount >= SMA_WINDOW && dc > _lastSma200) ? 1 : 0;

            if (_mode == V2StrategyMode.OvernightRaw_H3)
            {
                _overnightActive = (_lastH3Decision == 1);
                if (_overnightActive) _overnightEntryDate = rthDate;
            }
            else if (_mode == V2StrategyMode.OvernightTrend_H6a)
            {
                _overnightActive = (_lastH6aDecision == 1);
                if (_overnightActive) _overnightEntryDate = rthDate;
            }

            // Rebalanceo semanal (H0b / H10a)
            bool isWeekEnd = IsLastTradingDayOfWeek(rthDate);
            double heldSnapshot = _currentWeeklyTarget;
            if (isWeekEnd)
            {
                heldSnapshot = _lastVolTarget;
                // Si aún estamos en el mismo día antes de las 17:00 NY, armar para [16:05, 17:00)
                if (triggerNyDate == rthDate && triggerHm < M_1700)
                {
                    _hasArmedWeekly = true;
                    _armedWeeklyDate = rthDate;
                    _armedWeeklyTarget = _lastVolTarget;
                }
                else
                {
                    _currentWeeklyTarget = _lastVolTarget;
                    _hasArmedWeekly = false;
                }
            }

            _lastFinalizedSession = new V2SessionSnapshot
            {
                DateNy = rthDate,
                DailyClose = dc,
                DailyCloseRaw = dcRaw,
                HasClose1600 = has1600,
                Sma200 = _lastSma200,
                EwmaSigmaUsd = _lastEwmaSigma,
                VolTargetContracts = _lastVolTarget,
                IsWeekEnd = isWeekEnd,
                WeeklyHeldContracts = heldSnapshot,
                H6aDecision = _lastH6aDecision,
                H3Decision = _lastH3Decision
            };
            var cb = OnSessionFinalized;
            if (cb != null) cb(_lastFinalizedSession);
        }

        /// <summary>
        /// Determina causalmente si `nyDate` es el último día hábil de su semana ISO en CME RTH:
        /// - Viernes siempre es último día hábil.
        /// - Jueves lo es cuando el viernes siguiente es cierre completo CME RTH
        ///   (Viernes Santo, Navidad en viernes o Navidad en sábado observada en viernes,
        ///   y Año Nuevo en viernes).
        /// </summary>
        public static bool IsLastTradingDayOfWeek(DateTime nyDate)
        {
            if (nyDate.DayOfWeek == DayOfWeek.Friday)
                return true;
            if (nyDate.DayOfWeek == DayOfWeek.Thursday)
                return IsCmeFridayFullClose(nyDate.AddDays(1));
            return false;
        }

        public static bool IsCmeFridayFullClose(DateTime friday)
        {
            if (friday.DayOfWeek != DayOfWeek.Friday) return false;
            if (friday.Month == 1 && friday.Day == 1) return true;   // Año Nuevo en viernes
            if (friday.Month == 12 && (friday.Day == 25 || friday.Day == 24)) return true; // Navidad / observada
            DateTime goodFriday = ComputeEasterSunday(friday.Year).AddDays(-2);
            return friday.Date == goodFriday.Date;
        }

        /// <summary>Algoritmo gregoriano anónimo (Meeus/Jones/Butcher) para Domingo de Pascua.</summary>
        public static DateTime ComputeEasterSunday(int year)
        {
            int a = year % 19;
            int b = year / 100;
            int c = year % 100;
            int d = b / 4;
            int e = b % 4;
            int f = (b + 8) / 25;
            int g = (b - f + 1) / 3;
            int h = (19 * a + b - d - g + 15) % 30;
            int i = c / 4;
            int k = c % 4;
            int l = (32 + 2 * e + 2 * i - h - k) % 7;
            int m = (a + 11 * h + 22 * l) / 451;
            int month = (h + l - 7 * m + 114) / 31;
            int day = ((h + l - 7 * m + 114) % 31) + 1;
            return new DateTime(year, month, day);
        }

        public static TimeZoneInfo ResolveNewYorkTz()
        {
            string[] ids = new[] { "America/New_York", "Eastern Standard Time" };
            foreach (string id in ids)
            {
                try { return TimeZoneInfo.FindSystemTimeZoneById(id); }
                catch { /* probar siguiente */ }
            }
            throw new InvalidOperationException("No se encontró la zona horaria America/New_York / Eastern Standard Time.");
        }
    }
}
