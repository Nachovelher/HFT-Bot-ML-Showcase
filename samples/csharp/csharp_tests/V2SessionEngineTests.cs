using System;

namespace HFT_BOT_ML.Tests
{
    internal static class V2SessionEngineTests
    {
        private static readonly TimeZoneInfo NyTz = V2SessionEngine.ResolveNewYorkTz();

        private static DateTime NyToUtc(int year, int month, int day, int hour, int minute)
        {
            var unspec = new DateTime(year, month, day, hour, minute, 0, DateTimeKind.Unspecified);
            return TimeZoneInfo.ConvertTimeToUtc(unspec, NyTz);
        }

        /// <summary>Alimenta una sesion RTH sintetica minima (09:30 y 15:59 NY).</summary>
        private static bool FeedRthSession(V2SessionEngine eng, DateTime nyDate, double openPrice, double closePrice)
        {
            eng.OnMinuteBar(
                NyToUtc(nyDate.Year, nyDate.Month, nyDate.Day, 9, 30),
                openPrice, openPrice, openPrice, openPrice);
            return eng.OnMinuteBar(
                NyToUtc(nyDate.Year, nyDate.Month, nyDate.Day, 15, 59),
                closePrice, closePrice, closePrice, closePrice);
        }

        public static void Run()
        {
            T.Section("V2SessionEngine");

            T.Run("valida parametros del constructor (fail-fast)", delegate
            {
                T.Throws<ArgumentOutOfRangeException>(
                    delegate { new V2SessionEngine(V2StrategyMode.OvernightTrend_H6a, 0.0, 1000.0, 1); },
                    "pointValue <= 0");
                T.Throws<ArgumentOutOfRangeException>(
                    delegate { new V2SessionEngine(V2StrategyMode.OvernightTrend_H6a, 2.0, -10.0, 1); },
                    "targetRiskUsd <= 0");
                T.Throws<ArgumentOutOfRangeException>(
                    delegate { new V2SessionEngine(V2StrategyMode.OvernightTrend_H6a, 2.0, 1000.0, 0); },
                    "fixedContracts < 1");
            });

            T.Run("H6a: calienta 200 sesiones, entra en 15:59 NY solo si close > SMA200 y sale en 09:29 NY", delegate
            {
                var eng = new V2SessionEngine(V2StrategyMode.OvernightTrend_H6a, 2.0, 1000.0, 2);
                DateTime cur = new DateTime(2024, 1, 2); // martes
                int fed = 0;

                // Primeras 199 sesiones RTH con tendencia creciente suave: debe permanecer plano
                while (fed < 199)
                {
                    if (cur.DayOfWeek != DayOfWeek.Saturday && cur.DayOfWeek != DayOfWeek.Sunday)
                    {
                        double px = 15000.0 + fed * 10.0;
                        bool fin = FeedRthSession(eng, cur, px - 5.0, px);
                        T.True(fin, "debe consolidar sesion en 15:59");
                        T.True(double.IsNaN(eng.LastSma200), "SMA200 debe ser NaN antes de 200 dias");
                        T.True(!eng.IsOvernightActive, "H6a no puede entrar antes de 200 sesiones");
                        T.Eq(0, eng.GetTargetContractsRounded(5), "0 contratos en calentamiento");
                        fed++;
                    }
                    cur = cur.AddDays(1);
                }

                // Avanzar al siguiente dia habil (sesion #200): close = 17000 > SMA200
                while (cur.DayOfWeek == DayOfWeek.Saturday || cur.DayOfWeek == DayOfWeek.Sunday)
                    cur = cur.AddDays(1);

                bool fin200 = FeedRthSession(eng, cur, 16990.0, 17000.0);
                T.True(fin200, "sesion 200 consolidada");
                T.Eq(200, eng.RthDayCount, "RthDayCount == 200");
                // Media de 15000, 15010, ..., 16980 (199 terminos) + 17000:
                // suma 199 = 199 * (15000 + 16980) / 2 = 3182010; + 17000 = 3199010 -> /200 = 15995.05
                T.Near(15995.05, eng.LastSma200, 1e-9, "SMA200 exacta en dia 200");
                T.True(eng.IsOvernightActive, "H6a debe activar posicion en 15:59 NY cuando close > SMA200");
                T.Eq(2, eng.GetTargetContractsRounded(5), "2 contratos fijos activos");
                T.Eq(1, eng.GetTargetContractsRounded(1), "respeta tope maxContracts=1");

                // Durante la noche Globex (18:05 del mismo dia y 09:28 del dia siguiente) sigue activa
                eng.OnMinuteBar(NyToUtc(cur.Year, cur.Month, cur.Day, 18, 5), 17002.0, 17005.0, 17002.0, 17005.0);
                T.True(eng.IsOvernightActive, "sigue activa a las 18:05 NY");

                DateTime nextDay = cur.AddDays(1);
                while (nextDay.DayOfWeek == DayOfWeek.Saturday || nextDay.DayOfWeek == DayOfWeek.Sunday)
                    nextDay = nextDay.AddDays(1);

                eng.OnMinuteBar(NyToUtc(nextDay.Year, nextDay.Month, nextDay.Day, 9, 28), 17010.0, 17012.0, 17010.0, 17012.0);
                T.True(eng.IsOvernightActive, "sigue activa a las 09:28 NY (cierre 09:29)");

                // Barra 09:29 NY (cierre exacto 09:30:00 NY en NT8): debe cerrar posicion overnight
                eng.OnMinuteBar(NyToUtc(nextDay.Year, nextDay.Month, nextDay.Day, 9, 29), 17012.0, 17015.0, 17012.0, 17015.0);
                T.True(!eng.IsOvernightActive, "debe salir exactamente al cierre de 09:29 NY (09:30:00)");
                T.Eq(0, eng.GetTargetContractsRounded(5), "0 contratos tras salida 09:30 NY");

                // Sesion #201 con caida por debajo de SMA200: NO debe entrar en 15:59
                FeedRthSession(eng, nextDay, 17015.0, 14000.0);
                T.True(!eng.IsOvernightActive, "no debe entrar cuando close <= SMA200");
                T.Eq(0, eng.LastFinalizedSession.H6aDecision, "H6aDecision == 0");
                T.Eq(1, eng.LastFinalizedSession.H3Decision, "H3Decision == 1");
            });

            T.Run("H3 y cierre temprano sin barra 15:59: consolida al reabrir sin abrir overnight", delegate
            {
                var eng = new V2SessionEngine(V2StrategyMode.OvernightRaw_H3, 2.0, 1000.0, 1);

                // Dia normal en invierno (EST, UTC-5): 2025-01-17 (viernes) -> entra en 15:59 NY (20:59 UTC)
                eng.OnMinuteBar(new DateTime(2025, 1, 17, 14, 30, 0, DateTimeKind.Utc), 21000.0, 21010.0, 21000.0, 21010.0);
                eng.OnMinuteBar(new DateTime(2025, 1, 17, 20, 59, 0, DateTimeKind.Utc), 21050.0, 21060.0, 21050.0, 21060.0);
                T.True(eng.IsOvernightActive, "H3 entra en sesion 1 en EST (20:59 UTC = 15:59 NY)");

                // Lunes MLK 2025-01-20: cierre anticipado CME 13:00 NY (sin barra 15:59)
                // Sale a las 09:29 NY (14:29 UTC)
                eng.OnMinuteBar(new DateTime(2025, 1, 20, 14, 29, 0, DateTimeKind.Utc), 21080.0, 21090.0, 21080.0, 21090.0);
                T.True(!eng.IsOvernightActive, "H3 sale a las 09:29 NY del lunes");

                // Ultima barra antes del cierre temprano a las 12:59 NY (17:59 UTC)
                bool finEarly = eng.OnMinuteBar(new DateTime(2025, 1, 20, 17, 59, 0, DateTimeKind.Utc), 21100.0, 21110.0, 21100.0, 21110.0);
                T.True(!finEarly, "a las 12:59 NY aun no sabe que no habra barra 15:59");

                // Reapertura Globex a las 18:00 NY (23:00 UTC del mismo dia): consolida sesion previa sin entrar
                bool finReopen = eng.OnMinuteBar(new DateTime(2025, 1, 20, 23, 0, 0, DateTimeKind.Utc), 21115.0, 21120.0, 21115.0, 21120.0);
                T.True(finReopen, "consolida el dia de cierre temprano al llegar barra > 15:59");
                T.True(!eng.LastFinalizedSession.HasClose1600, "HasClose1600 == false en festivo de cierre temprano");
                T.True(!eng.IsOvernightActive, "no abre overnight si no hubo cierre 16:00");

                // Verano (EDT, UTC-4): 2025-07-08 -> 15:59 NY es 19:59 UTC
                eng.OnMinuteBar(new DateTime(2025, 7, 8, 13, 30, 0, DateTimeKind.Utc), 22000.0, 22010.0, 22000.0, 22010.0);
                eng.OnMinuteBar(new DateTime(2025, 7, 8, 19, 59, 0, DateTimeKind.Utc), 22020.0, 22030.0, 22020.0, 22030.0);
                T.True(eng.IsOvernightActive, "H3 entra en EDT (19:59 UTC = 15:59 NY)");
            });

            T.Run("WeeklyVolTarget_H0b: EWMA60 exacta, armado viernes 16:00 y ejecucion 16:05 NY", delegate
            {
                var eng = new V2SessionEngine(V2StrategyMode.WeeklyVolTarget_H0b, 10.0, 1000.0, 1);
                const double alpha = 1.0 / 61.0;
                double expectedEwmaSq = 0.0;
                int retCount = 0;
                double prevClose = double.NaN;

                // Empezamos el lunes 2025-01-06 y alimentamos 5 semanas (25 dias habiles)
                DateTime d = new DateTime(2025, 1, 6);
                for (int w = 0; w < 5; w++)
                {
                    for (int dow = 0; dow < 5; dow++)
                    {
                        DateTime cur = d.AddDays(w * 7 + dow);
                        // Alternar subidas/bajadas para volatilidad no trivial en MGC (10 $/pt)
                        double close = 2650.0 + ((w * 5 + dow) % 2 == 0 ? 12.0 : -8.0) + (w * 3.0);
                        FeedRthSession(eng, cur, close - 1.0, close);

                        if (!double.IsNaN(prevClose))
                        {
                            double r = close / prevClose - 1.0;
                            double dchg = r * prevClose * 10.0; // raw == adjusted aqui
                            double sq = dchg * dchg;
                            expectedEwmaSq = (retCount == 0) ? sq : (alpha * sq + (1.0 - alpha) * expectedEwmaSq);
                            retCount++;
                        }
                        prevClose = close;

                        if (retCount < 20)
                        {
                            T.True(double.IsNaN(eng.LastEwmaSigmaUsd), "EWMA debe ser NaN con < 20 retornos");
                            T.Near(0.0, eng.CurrentWeeklyTarget, 1e-12, "0 contratos antes de min_periods=20");
                        }
                        else
                        {
                            double expectedSigma = Math.Sqrt(expectedEwmaSq);
                            T.Near(expectedSigma, eng.LastEwmaSigmaUsd, 1e-9, "EWMA60 exacta dia " + retCount);

                            if (cur.DayOfWeek == DayOfWeek.Friday)
                            {
                                // Justo tras 15:59 NY del viernes, esta ARMADO pero aun no ejecutado hasta 16:05 NY
                                double prevTarget = eng.CurrentWeeklyTarget;
                                eng.OnMinuteBar(NyToUtc(cur.Year, cur.Month, cur.Day, 16, 4), close, close, close, close);
                                T.Near(prevTarget, eng.CurrentWeeklyTarget, 1e-12, "no rebalancea antes de 16:05 NY");

                                eng.OnMinuteBar(NyToUtc(cur.Year, cur.Month, cur.Day, 16, 5), close, close, close, close);
                                T.Near(1000.0 / expectedSigma, eng.CurrentWeeklyTarget, 1e-9, "rebalancea exactamente en 16:05 NY");
                            }
                        }
                    }
                }
                T.True(eng.CurrentWeeklyTarget > 0.0, "objetivo semanal positivo tras 5 semanas");
            });

            T.Run("calendario CME: detecta jueves previos a Viernes Santo, Navidad y Ano Nuevo", delegate
            {
                // Viernes Santos 2022..2026 -> el jueves previo debe ser fin de semana bursatil CME
                T.True(V2SessionEngine.IsLastTradingDayOfWeek(new DateTime(2022, 4, 14)), "Jueves Santo 2022-04-14");
                T.True(V2SessionEngine.IsLastTradingDayOfWeek(new DateTime(2023, 4, 6)), "Jueves Santo 2023-04-06");
                T.True(V2SessionEngine.IsLastTradingDayOfWeek(new DateTime(2024, 3, 28)), "Jueves Santo 2024-03-28");
                T.True(V2SessionEngine.IsLastTradingDayOfWeek(new DateTime(2025, 4, 17)), "Jueves Santo 2025-04-17");
                T.True(V2SessionEngine.IsLastTradingDayOfWeek(new DateTime(2026, 4, 2)), "Jueves Santo 2026-04-02");

                // Navidad en viernes (2020-12-25) o en sabado observada viernes (2021-12-24)
                T.True(V2SessionEngine.IsLastTradingDayOfWeek(new DateTime(2020, 12, 24)), "Nochebuena jueves 2020-12-24");
                T.True(V2SessionEngine.IsLastTradingDayOfWeek(new DateTime(2021, 12, 23)), "Jueves 2021-12-23 previo a Navidad obs");
                // Ano Nuevo en viernes (2021-01-01)
                T.True(V2SessionEngine.IsLastTradingDayOfWeek(new DateTime(2020, 12, 31)), "Nochevieja jueves 2020-12-31");

                // Jueves ordinario -> false; viernes ordinario -> true
                T.True(!V2SessionEngine.IsLastTradingDayOfWeek(new DateTime(2025, 5, 8)), "jueves ordinario");
                T.True(V2SessionEngine.IsLastTradingDayOfWeek(new DateTime(2025, 5, 9)), "viernes ordinario");
            });

            T.Run("V2OrderGate: vol-target semanal no simula ordenes en la carga historica de un grafico", delegate
            {
                // Posicion permanente: su posicion virtual casi nunca queda plana y con
                // StartBehavior.WaitUntilFlat la estrategia no llegaria a operar en tiempo real.
                T.True(!V2OrderGate.ShouldSubmitOrders(V2StrategyMode.WeeklyVolTarget_H0b, true, false),
                    "semanal + historico de grafico: sin ordenes");
                T.True(V2OrderGate.ShouldSubmitOrders(V2StrategyMode.WeeklyVolTarget_H0b, true, true),
                    "semanal en Strategy Analyzer: el backtest si envia ordenes");
                T.True(V2OrderGate.ShouldSubmitOrders(V2StrategyMode.WeeklyVolTarget_H0b, false, false),
                    "semanal en tiempo real: envia ordenes");

                // Overnight queda plano cada manana: su historico se sigue simulando como antes.
                T.True(V2OrderGate.ShouldSubmitOrders(V2StrategyMode.OvernightTrend_H6a, true, false), "H6a historico");
                T.True(V2OrderGate.ShouldSubmitOrders(V2StrategyMode.OvernightRaw_H3, true, false), "H3 historico");
                T.True(V2OrderGate.ShouldSubmitOrders(V2StrategyMode.OvernightTrend_H6a, false, false), "H6a tiempo real");
            });

            T.Run("V2OrderGate: no abre desde plano si la cuenta ya tiene posicion que la estrategia no conoce", delegate
            {
                T.True(V2OrderGate.IsEntryBlockedByAccount(0, 2), "estrategia plana + cuenta larga 2: bloquea (duplicaria)");
                T.True(V2OrderGate.IsEntryBlockedByAccount(0, -1), "estrategia plana + cuenta corta: bloquea");
                T.True(!V2OrderGate.IsEntryBlockedByAccount(0, 0), "todo plano: abre");
                T.True(!V2OrderGate.IsEntryBlockedByAccount(2, 2), "posicion propia o adoptada: ampliar/recortar no se bloquea");
                T.True(!V2OrderGate.IsEntryBlockedByAccount(1, 3), "ya posicionada: la cuenta puede llevar mas de otra estrategia");
            });

            T.Run("V2OrderGate: EntriesPerDirection nunca limita las ampliaciones", delegate
            {
                // NinjaTrader ignora en silencio las entradas que superan EntriesPerDirection, y
                // una posicion permanente que recorta y vuelve a ampliar acumula entradas sin
                // pasar por plano: un limite igual al tope de contratos se agotaria. El tope
                // real lo pone el motor (GetTargetContractsRounded), no este limite.
                T.Eq(500, V2OrderGate.RequiredEntriesPerDirection(5), "tope 5 -> 100 entradas por contrato");
                T.Eq(100, V2OrderGate.RequiredEntriesPerDirection(1), "tope 1 -> 100");
                T.Eq(100, V2OrderGate.RequiredEntriesPerDirection(0), "nunca menos que el de un contrato");
            });

            T.Run("V2OrderGate: PlanLongOrder genera entradas, recortes y salidas compatibles con AdoptAccountPosition", delegate
            {
                // Entrada inicial desde plano
                var enter = V2OrderGate.PlanLongOrder(0, 2);
                T.Eq(V2OrderAction.Enter, enter.Action, "0 -> 2 entra");
                T.Eq(2, enter.Quantity, "cantidad de entrada 2");
                T.Eq(V2OrderGate.EntrySignalName, enter.SignalName, "signal V2_Long");

                // Ampliacion (scale-in)
                var scaleIn = V2OrderGate.PlanLongOrder(2, 5);
                T.Eq(V2OrderAction.Enter, scaleIn.Action, "2 -> 5 amplia");
                T.Eq(3, scaleIn.Quantity, "delta de ampliacion 3");
                T.Eq(V2OrderGate.EntrySignalName, scaleIn.SignalName, "signal V2_Long");

                // Recorte parcial: fromEntrySignal DEBE ser "" para funcionar tras AdoptAccountPosition
                var trim = V2OrderGate.PlanLongOrder(5, 2);
                T.Eq(V2OrderAction.Trim, trim.Action, "5 -> 2 recorta");
                T.Eq(3, trim.Quantity, "delta de recorte 3");
                T.Eq(V2OrderGate.TrimSignalName, trim.SignalName, "signal V2_Trim");
                T.Eq("", trim.FromEntrySignal, "recorte sin fromEntrySignal para posiciones adoptadas");

                // Cierre total: fromEntrySignal DEBE ser "" para funcionar tras AdoptAccountPosition
                var exitAll = V2OrderGate.PlanLongOrder(2, 0);
                T.Eq(V2OrderAction.ExitAll, exitAll.Action, "2 -> 0 cierra todo");
                T.Eq(2, exitAll.Quantity, "cantidad de cierre 2");
                T.Eq(V2OrderGate.ExitSignalName, exitAll.SignalName, "signal V2_Exit");
                T.Eq("", exitAll.FromEntrySignal, "cierre sin fromEntrySignal para posiciones adoptadas");

                // Sin cambios / defensivos
                T.Eq(V2OrderAction.None, V2OrderGate.PlanLongOrder(2, 2).Action, "2 -> 2 no-op");
                T.Eq(V2OrderAction.None, V2OrderGate.PlanLongOrder(0, 0).Action, "0 -> 0 no-op");
                T.Eq(V2OrderAction.None, V2OrderGate.PlanLongOrder(-1, -3).Action, "negativos -> no-op");
                var negTarget = V2OrderGate.PlanLongOrder(3, -1);
                T.Eq(V2OrderAction.ExitAll, negTarget.Action, "objetivo negativo con posicion larga -> ExitAll");
                T.Eq("", negTarget.FromEntrySignal, "ExitAll defensivo sin fromEntrySignal");
            });

            T.Run("V2OrderGate: ShouldRenderPanel evita repintar 440k barras historicas incluso si cuenta real bloqueada", delegate
            {
                // ShowPanel=false nunca dibuja
                T.True(!V2OrderGate.ShouldRenderPanel(false, true, 100, 101), "ShowPanel=false en tiempo real");
                T.True(!V2OrderGate.ShouldRenderPanel(false, false, 98, 100), "ShowPanel=false en ultima historica");

                // En tiempo real siempre dibuja
                T.True(V2OrderGate.ShouldRenderPanel(true, true, 500, 501), "tiempo real dibuja");

                // En carga historica solo dibuja en la ultima barra (Count - 2)
                T.True(!V2OrderGate.ShouldRenderPanel(true, false, 0, 440000), "barra 0 historica no dibuja");
                T.True(!V2OrderGate.ShouldRenderPanel(true, false, 200000, 440000), "barra intermedia no dibuja");
                T.True(V2OrderGate.ShouldRenderPanel(true, false, 439998, 440000), "Count - 2 historica si dibuja");
                T.True(!V2OrderGate.ShouldRenderPanel(true, false, 439999, 440000), "Count - 1 no dibuja");

                // Casos borde de graficos minimos
                T.True(V2OrderGate.ShouldRenderPanel(true, false, 0, 1), "grafico de 1 barra dibuja en 0");
                T.True(!V2OrderGate.ShouldRenderPanel(true, false, 0, 0), "0 barras no dibuja");
            });

            T.Run("V2OrderGate: ShouldPublishRealizedPnL dispara en recortes parciales y en cierres totales", delegate
            {
                T.True(V2OrderGate.ShouldPublishRealizedPnL(3, 2), "recorte parcial 3 -> 2 publica PnL");
                T.True(V2OrderGate.ShouldPublishRealizedPnL(2, 0), "cierre total 2 -> 0 publica PnL");
                T.True(!V2OrderGate.ShouldPublishRealizedPnL(0, 2), "apertura 0 -> 2 no realiza PnL");
                T.True(!V2OrderGate.ShouldPublishRealizedPnL(2, 3), "ampliacion 2 -> 3 no realiza PnL");
                T.True(!V2OrderGate.ShouldPublishRealizedPnL(2, 2), "sin cambio no publica");
                T.True(!V2OrderGate.ShouldPublishRealizedPnL(0, 0), "plano -> plano no publica");
            });

            T.Run("V2OrderGate: diagnosticos de calentamiento RTH y MergePolicy por modo", delegate
            {
                // Calentamiento minimo por modo
                T.Eq(200, V2OrderGate.RequiredWarmupRthDays(V2StrategyMode.OvernightTrend_H6a), "H6a exige 200 dias RTH");
                T.Eq(21, V2OrderGate.RequiredWarmupRthDays(V2StrategyMode.WeeklyVolTarget_H0b), "VolTarget exige 21 dias RTH");
                T.Eq(0, V2OrderGate.RequiredWarmupRthDays(V2StrategyMode.OvernightRaw_H3), "H3 no exige calentamiento");

                T.True(V2OrderGate.GetWarmupWarning(V2StrategyMode.OvernightTrend_H6a, 199) != null, "H6a con 199 dias avisa");
                T.True(V2OrderGate.GetWarmupWarning(V2StrategyMode.OvernightTrend_H6a, 200) == null, "H6a con 200 dias OK");
                T.True(V2OrderGate.GetWarmupWarning(V2StrategyMode.WeeklyVolTarget_H0b, 20) != null, "VolTarget con 20 dias avisa");
                T.True(V2OrderGate.GetWarmupWarning(V2StrategyMode.WeeklyVolTarget_H0b, 21) == null, "VolTarget con 21 dias OK");
                T.True(V2OrderGate.GetWarmupWarning(V2StrategyMode.OvernightRaw_H3, 0) == null, "H3 con 0 dias OK");

                // MergePolicy
                T.True(V2OrderGate.GetMergePolicyWarning(V2StrategyMode.OvernightTrend_H6a, "MergeNonBackAdjusted") != null,
                    "H6a + MergeNonBackAdjusted avisa");
                T.True(V2OrderGate.GetMergePolicyWarning(V2StrategyMode.WeeklyVolTarget_H0b, "MergeNonBackAdjusted") != null,
                    "VolTarget + MergeNonBackAdjusted avisa");
                T.True(V2OrderGate.GetMergePolicyWarning(V2StrategyMode.OvernightTrend_H6a, "DoNotMerge") != null,
                    "H6a + DoNotMerge avisa");
                T.True(V2OrderGate.GetMergePolicyWarning(V2StrategyMode.WeeklyVolTarget_H0b, "DoNotMerge") != null,
                    "VolTarget + DoNotMerge avisa");
                T.True(V2OrderGate.GetMergePolicyWarning(V2StrategyMode.OvernightTrend_H6a, "MergeBackAdjusted") == null,
                    "H6a + MergeBackAdjusted sin aviso");
                T.True(V2OrderGate.GetMergePolicyWarning(V2StrategyMode.WeeklyVolTarget_H0b, "MergeBackAdjusted") == null,
                    "VolTarget + MergeBackAdjusted sin aviso");
                T.True(V2OrderGate.GetMergePolicyWarning(V2StrategyMode.OvernightRaw_H3, "MergeNonBackAdjusted") == null,
                    "H3 no depende de serie continua multi-mes");
            });
        }
    }
}
