using System;
using System.IO;

namespace HFT_BOT_ML.Tests
{
    internal static class PureBarsExportEngineTests
    {
        private static PureBarsExportConfig MakeConfig(string dir, bool includeTick = true)
        {
            return new PureBarsExportConfig
            {
                InstrumentFullName = "MNQ 12-26",
                MasterInstrument = "MNQ",
                BarsPeriodTypeId = 910,
                BarsTypeName = "Pure Delta 250",
                Value = 250,
                Value2 = 0,
                TickSize = 0.25,
                PointValue = 2.0,
                MergePolicy = "MergeBackAdjusted",
                IsRolloverAdjusted = true,
                Nt8TimeZoneId = "Romance Standard Time",
                IncludeTickMetrics = includeTick,
                OutputDirectory = dir,
                OverwriteExisting = true,
                FileNameOverride = ""
            };
        }

        public static void Run()
        {
            T.Section("PureBarsExportEngine");

            T.Run("ClassifyAggressor replica PureDeltaImbalanceBarsType (bid/ask + fallback uptick/downtick)", delegate
            {
                double lastPx = 0.0;
                int lastSide = 0;

                // Con bid/ask validos: >= ask -> +1, <= bid -> -1, intermedio -> 0
                T.Eq(1, PureBarsExportEngine.ClassifyAggressor(21000.25, 21000.00, 21000.25, ref lastPx, ref lastSide), "trade al ask -> +1");
                T.Eq(-1, PureBarsExportEngine.ClassifyAggressor(21000.00, 21000.00, 21000.25, ref lastPx, ref lastSide), "trade al bid -> -1");
                T.Eq(0, PureBarsExportEngine.ClassifyAggressor(21000.25, 21000.00, 21000.50, ref lastPx, ref lastSide), "trade en medio del spread -> 0");

                // Sin bid/ask (0 o NaN): fallback uptick/downtick mantiene lastSide en igualdad
                T.Eq(1, PureBarsExportEngine.ClassifyAggressor(21000.50, 0.0, 0.0, ref lastPx, ref lastSide), "uptick sin quote -> +1");
                T.Eq(1, PureBarsExportEngine.ClassifyAggressor(21000.50, double.NaN, double.NaN, ref lastPx, ref lastSide), "igual precio conserva +1");
                T.Eq(-1, PureBarsExportEngine.ClassifyAggressor(21000.25, 0.0, 0.0, ref lastPx, ref lastSide), "downtick sin quote -> -1");
            });

            T.Run("buffer de 1 barra absorbe ticks de cierre que NT8 entrega despues de BarsInProgress==0", delegate
            {
                // Reproduce exactamente el orden real observado en NT8 multi-serie (MES PureReversal):
                // al cerrar la barra b en tBoundary, NT8 dispara OnClosedBar(b) ANTES de entregar
                // en la serie 1-Tick el tick final de ese mismo milisegundo tBoundary.
                T.WithTempDir(delegate (string dir)
                {
                    var cfg = MakeConfig(dir, includeTick: true);
                    DateTime t0 = new DateTime(2026, 11, 25, 23, 0, 0, 20, DateTimeKind.Utc);
                    DateTime tBoundary = new DateTime(2026, 11, 25, 23, 0, 10, 548, DateTimeKind.Utc);
                    DateTime t1 = new DateTime(2026, 11, 25, 23, 0, 53, 884, DateTimeKind.Utc);

                    PureBarsExportResult res;
                    using (var eng = new PureBarsExportEngine(cfg))
                    {
                        // Barra 0 (vol=10): llegan 8 ct antes del cierre
                        eng.EnqueueTick(t0, 7190.25, 7190.00, 7190.25, 8);
                        // NT8 dispara BarsInProgress==0 para Barra 0 ANTES de los 2 ct de cierre en tBoundary
                        var ret0 = eng.OnClosedBar(0, tBoundary, 7190.25, 7191.00, 7190.00, 7190.50, 10, true);
                        T.True(ret0 == null, "barra 0 queda pendiente en espera");
                        T.True(eng.HasPendingBar, "HasPendingBar == true");

                        // Inmediatamente despues llegan en BarsInProgress==1:
                        //   - el tick de cierre de Barra 0 (vol 2 en tBoundary, venta al bid)
                        //   - el primer tick de Barra 1 (vol 5 en el MISMO tBoundary, venta al bid)
                        eng.EnqueueTick(tBoundary, 7190.50, 7190.50, 7190.75, 2);
                        eng.EnqueueTick(tBoundary, 7190.25, 7190.25, 7190.50, 5);
                        T.Eq(1, eng.PendingBarCount, "mismo milisegundo aun no drena Barra 0");

                        // En cuanto llega un tick con timestamp > tBoundary, Barra 0 se drena limpia
                        eng.EnqueueTick(t1.AddMilliseconds(-50), 7190.00, 7190.00, 7190.25, 3);
                        T.Eq(0, eng.PendingBarCount, "Barra 0 drenada al avanzar el reloj > tBoundary");
                        var r0 = eng.LastRecord;
                        T.True(r0 != null, "barra 0 drenada");
                        T.Eq(0, r0.BarIdx, "indice barra 0");
                        T.Eq(0L, r0.VolDiff, "barra 0 vol_diff == 0 (absorbio su tick de cierre tardio)");
                        T.Eq(2, r0.TickCount, "barra 0 consume exactamente 2 ticks (8 + 2)");
                        T.Eq(8L, r0.BuyVol, "barra 0 buy_vol == 8");
                        T.Eq(2L, r0.SellVol, "barra 0 sell_vol == 2");
                        T.Eq(6L, r0.Delta, "barra 0 delta == +6");
                        T.Eq(10528L, r0.DurationMs, "barra 0 duration_ms exacto");

                        // NT8 dispara Barra 1 (vol=12) ANTES de su tick final de 4 ct en t1
                        eng.OnClosedBar(1, t1, 7190.25, 7190.50, 7189.75, 7190.00, 12, false);
                        // Llega el tick final de Barra 1 (vol 4 en t1, compra al ask) antes de State.Transition
                        eng.EnqueueTick(t1, 7190.25, 7190.00, 7190.25, 4);

                        res = eng.FinalizeExport();
                        var r1 = eng.LastRecord;
                        T.Eq(1, r1.BarIdx, "barra 1 drenada en FinalizeExport");
                        T.Eq(0L, r1.VolDiff, "barra 1 vol_diff == 0");
                        T.Eq(3, r1.TickCount, "barra 1 consume 3 ticks (5 + 3 + 4)");
                        T.Eq(tBoundary, r1.OpenTimeUtc.Value, "barra 1 abre exactamente en tBoundary");
                        T.Eq(-4L, r1.Delta, "barra 1 delta == +4 - 8 == -4");
                    }

                    T.Eq(2, res.BarsExported, "2 barras exportadas");
                    T.Eq(0, res.VolMismatchBars, "0 barras con vol_mismatch");
                    T.Eq(0L, res.StragglerTicksDropped, "0 stragglers descartados");
                });
            });

            T.Run("rafaga de 5 barras cerrando en el mismo milisegundo mantiene vol_diff == 0", delegate
            {
                // Reproduce exactamente el caso real observado en MES PureDelta 250 (barras 200..204
                // a las 13:52:00.660): 5 barridos en el mismo milisegundo donde NT8 dispara los 5
                // BarsInProgress==0 seguidos ANTES de entregar los ticks de ese milisegundo.
                T.WithTempDir(delegate (string dir)
                {
                    var cfg = MakeConfig(dir, includeTick: true);
                    DateTime tOpen = new DateTime(2026, 5, 14, 13, 51, 59, 0, DateTimeKind.Utc);
                    DateTime tBurst = new DateTime(2026, 5, 14, 13, 52, 0, 660, DateTimeKind.Utc);
                    DateTime tAfter = new DateTime(2026, 5, 14, 13, 52, 0, 800, DateTimeKind.Utc);

                    PureBarsExportResult res;
                    using (var eng = new PureBarsExportEngine(cfg))
                    {
                        // Ticks previos de la barra 200 (100 ct antes del burst)
                        eng.EnqueueTick(tOpen, 6800.25, 6800.00, 6800.25, 100);

                        // NT8 dispara las 5 barras en el MISMO milisegundo tBurst antes de sus ticks
                        eng.OnClosedBar(200, tBurst, 6800.25, 6801.00, 6800.25, 6801.00, 266, false);
                        eng.OnClosedBar(201, tBurst, 6801.25, 6801.25, 6801.25, 6801.25, 253, false);
                        eng.OnClosedBar(202, tBurst, 6801.50, 6801.50, 6801.50, 6801.50, 251, false);
                        eng.OnClosedBar(203, tBurst, 6801.75, 6801.75, 6801.75, 6801.75, 253, false);
                        eng.OnClosedBar(204, tBurst, 6802.00, 6802.00, 6802.00, 6802.00, 251, false);
                        T.Eq(5, eng.PendingBarCount, "las 5 barras del mismo ms esperan juntas");

                        // Ahora llegan en BarsInProgress==1 todos los ticks de tBurst
                        eng.EnqueueTick(tBurst, 6801.00, 6800.75, 6801.00, 166); // cierra 200 (100+166=266)
                        eng.EnqueueTick(tBurst, 6801.25, 6801.00, 6801.25, 253); // barra 201
                        eng.EnqueueTick(tBurst, 6801.50, 6801.25, 6801.50, 251); // barra 202
                        eng.EnqueueTick(tBurst, 6801.75, 6801.50, 6801.75, 253); // barra 203
                        eng.EnqueueTick(tBurst, 6802.00, 6801.75, 6802.00, 251); // barra 204
                        T.Eq(5, eng.PendingBarCount, "siguen en espera mientras el reloj siga en tBurst");

                        // Llega el primer tick posterior (tAfter > tBurst) -> drena las 5 barras limpias
                        eng.EnqueueTick(tAfter, 6801.75, 6801.75, 6802.00, 10);
                        T.Eq(0, eng.PendingBarCount, "las 5 barras drenadas al avanzar el reloj");
                        T.Eq(5, eng.BarsExported, "5 barras ya exportadas");
                        T.Eq(0, eng.VolMismatchBars, "0 mismatches tras la rafaga de 5 barras");
                        T.Eq(1, eng.PendingTicks, "el tick de tAfter queda intacto para barra 205");

                        eng.OnClosedBar(205, tAfter, 6801.75, 6801.75, 6801.75, 6801.75, 10, false);
                        res = eng.FinalizeExport();
                    }

                    T.Eq(6, res.BarsExported, "6 barras totales exportadas");
                    T.Eq(0, res.VolMismatchBars, "0 mismatches en total");
                    T.Eq(0L, res.StragglerTicksDropped, "0 stragglers");
                });
            });

            T.Run("drenaje FIFO exacto cuando varios ticks comparten el mismo milisegundo entre dos barras", delegate
            {
                T.WithTempDir(delegate (string dir)
                {
                    var cfg = MakeConfig(dir, includeTick: true);
                    DateTime t0 = new DateTime(2026, 10, 12, 13, 30, 0, 100, DateTimeKind.Utc);
                    DateTime tBoundary = new DateTime(2026, 10, 12, 13, 30, 1, 250, DateTimeKind.Utc);
                    DateTime t2 = new DateTime(2026, 10, 12, 13, 30, 2, 750, DateTimeKind.Utc);

                    using (var eng = new PureBarsExportEngine(cfg))
                    {
                        // Barra 0: volumen total = 10 (ticks de vol 4 y vol 6 cerrando en tBoundary)
                        eng.EnqueueTick(t0, 21000.25, 21000.00, 21000.25, 4);
                        eng.EnqueueTick(tBoundary, 21000.50, 21000.25, 21000.50, 6);
                        // Primer tick de la Barra 1 con el MISMO milisegundo tBoundary
                        eng.EnqueueTick(tBoundary, 21000.00, 21000.00, 21000.25, 5);

                        eng.OnClosedBar(0, tBoundary, 21000.25, 21000.50, 21000.25, 21000.50, 10, true);
                        var r0 = eng.FlushPendingBar();
                        T.Eq(0L, r0.VolDiff, "barra 0 vol_diff == 0");
                        T.Eq(2, r0.TickCount, "barra 0 consume exactamente 2 ticks");
                        T.Eq(10L, r0.BuyVol, "barra 0 buy_vol == 10");
                        T.Eq(0L, r0.SellVol, "barra 0 sell_vol == 0");
                        T.Eq(10L, r0.Delta, "barra 0 delta == +10");
                        T.Eq(1150L, r0.DurationMs, "barra 0 duration_ms == 1150");
                        T.Eq(1, eng.PendingTicks, "el tick del mismo ms de la barra 1 permanece intacto en cola");

                        // Segundo tick de la Barra 1 en t2
                        eng.EnqueueTick(t2, 20999.75, 20999.75, 21000.00, 3);
                        eng.OnClosedBar(1, t2, 21000.00, 21000.00, 20999.75, 20999.75, 8, false);
                        var r1 = eng.FlushPendingBar();
                        T.Eq(0L, r1.VolDiff, "barra 1 vol_diff == 0");
                        T.Eq(2, r1.TickCount, "barra 1 consume 2 ticks");
                        T.Eq(tBoundary, r1.OpenTimeUtc.Value, "barra 1 abre exactamente en tBoundary");
                        T.Eq(1500L, r1.DurationMs, "barra 1 duration_ms == 1500");
                        T.Eq(-8L, r1.Delta, "barra 1 delta == -8");
                        T.Eq(0, eng.PendingTicks, "cola vacia tras barra 1");
                    }
                });
            });

            T.Run("calcula delta, max/min delta, VWAP, POC, nocional USD y bid/ask al cierre", delegate
            {
                T.WithTempDir(delegate (string dir)
                {
                    var cfg = MakeConfig(dir, includeTick: true);
                    DateTime t0 = new DateTime(2026, 10, 12, 14, 0, 0, 0, DateTimeKind.Utc);
                    DateTime t1 = t0.AddMilliseconds(400);
                    DateTime t2 = t0.AddMilliseconds(900);
                    DateTime t3 = t0.AddMilliseconds(1200);

                    using (var eng = new PureBarsExportEngine(cfg))
                    {
                        // Tick 1: +10 en 100.25 -> delta = +10 (max=+10, min=0)
                        eng.EnqueueTick(t0, 100.25, 100.00, 100.25, 10);
                        // Tick 2: -15 en 100.00 -> delta = -5 (max=+10, min=-5)
                        eng.EnqueueTick(t1, 100.00, 100.00, 100.25, 15);
                        // Tick 3: +3 en 100.50 -> delta = -2 (max=+10, min=-5)
                        eng.EnqueueTick(t2, 100.50, 100.25, 100.50, 3);
                        // Tick 4: 0 (spread medio) vol 2 en 100.25 -> delta = -2
                        eng.EnqueueTick(t3, 100.25, 100.00, 100.50, 2);

                        eng.OnClosedBar(0, t3, 100.25, 100.50, 100.00, 100.25, 30, false);
                        var r = eng.FlushPendingBar();
                        T.Eq(0L, r.VolDiff, "vol_diff == 0");
                        T.Eq(4, r.TickCount, "4 ticks");
                        T.Eq(13L, r.BuyVol, "buy_vol == 13");
                        T.Eq(15L, r.SellVol, "sell_vol == 15");
                        T.Eq(-2L, r.Delta, "delta == -2");
                        T.Near(-2.0 / 30.0, r.DeltaPct, 1e-12, "delta_pct");
                        T.Eq(10L, r.MaxDelta, "max_delta == +10");
                        T.Eq(-5L, r.MinDelta, "min_delta == -5");

                        // VWAP = (100.25*10 + 100.00*15 + 100.50*3 + 100.25*2) / 30 = 3004.5 / 30 = 100.15
                        T.Near(100.15, r.VwapBar, 1e-12, "vwap_bar exacta");
                        // Notional = 3004.5 * PV(2.0) = 6009.0
                        T.Near(6009.0, r.NotionalUsd, 1e-12, "notional_usd exacta");
                        // Volumen por nivel: 100.00 -> 15 (POC), 100.25 -> 12, 100.50 -> 3
                        T.Near(100.00, r.PocPrice, 1e-12, "poc_price == 100.00");
                        T.Near(100.00, r.CloseBid, 1e-12, "close_bid");
                        T.Near(100.50, r.CloseAsk, 1e-12, "close_ask");
                    }
                });
            });

            T.Run("autocuracion defensiva: nunca roba ticks futuros y audita rezagados en vol_diff", delegate
            {
                T.WithTempDir(delegate (string dir)
                {
                    var cfg = MakeConfig(dir, includeTick: true);
                    DateTime tOld = new DateTime(2026, 10, 12, 14, 0, 0, 0, DateTimeKind.Utc);
                    DateTime tBar0 = new DateTime(2026, 10, 12, 14, 0, 5, 0, DateTimeKind.Utc);
                    DateTime tFuture = new DateTime(2026, 10, 12, 14, 0, 6, 0, DateTimeKind.Utc);

                    using (var eng = new PureBarsExportEngine(cfg))
                    {
                        // Tick rezagado anterior a tBar0 (vol 2) + tick extra (vol 3) + tick futuro (vol 4)
                        eng.EnqueueTick(tOld, 21000.0, 20999.75, 21000.0, 2);
                        eng.EnqueueTick(tOld.AddSeconds(1), 21000.25, 21000.0, 21000.25, 3);
                        eng.EnqueueTick(tFuture, 21001.0, 21000.75, 21001.0, 4);

                        // Barra 0 solo reporta volumen 2 -> al drenar consume tick 1, purga tick 2 (< tBar0)
                        eng.OnClosedBar(0, tBar0, 21000.0, 21000.0, 21000.0, 21000.0, 2, false);
                        var r0 = eng.FlushPendingBar();
                        T.Eq(3L, r0.VolDiff, "vol_diff audita el tick rezagado descartado (+3)");
                        T.Eq(1, eng.VolMismatchBars, "VolMismatchBars == 1");
                        T.Eq(1L, eng.StragglerTicksDropped, "StragglerTicksDropped == 1");
                        T.Eq(1, eng.PendingTicks, "tick futuro sigue intacto para la barra 1");

                        // Barra 1 recibe su tick futuro exactamente
                        eng.OnClosedBar(1, tFuture, 21001.0, 21001.0, 21001.0, 21001.0, 4, false);
                        var r1 = eng.FlushPendingBar();
                        T.Eq(0L, r1.VolDiff, "barra 1 recuperada con vol_diff == 0");
                        T.Eq(1, r1.TickCount, "barra 1 consume el tick futuro");
                    }
                });
            });

            T.Run("escritura atomica (.tmp -> .csv + .meta.json) y esquema coherente con y sin tick metrics", delegate
            {
                int expectedCols = PureBarsExportEngine.CsvHeader.Split(',').Length;

                // Caso 1: IncludeTickMetrics = true (PureVIB) — FinalizeExport drena la barra pendiente automaticamente
                T.WithTempDir(delegate (string dir)
                {
                    var cfg = MakeConfig(dir, includeTick: true);
                    cfg.Value2 = 20;
                    cfg.BarsTypeName = "Pure VIB 250 (20)";

                    PureBarsExportResult res;
                    using (var eng = new PureBarsExportEngine(cfg))
                    {
                        DateTime t = new DateTime(2026, 5, 4, 15, 0, 0, 0, DateTimeKind.Utc);
                        eng.EnqueueTick(t, 20000.25, 20000.00, 20000.25, 10);
                        eng.OnClosedBar(0, t, 20000.25, 20000.25, 20000.25, 20000.25, 10, true);
                        res = eng.FinalizeExport();
                    }

                    T.True(File.Exists(res.CsvPath), "CSV final existe");
                    T.True(File.Exists(res.MetaPath), "sidecar .meta.json existe");
                    T.Eq(0, Directory.GetFiles(dir, "*.tmp").Length, "no quedan ficheros .tmp");
                    T.True(Path.GetFileName(res.CsvPath).StartsWith("MNQ_PureVIB_250_20_20260504_20260504"),
                        "nombre automatico PureVIB correcto: " + Path.GetFileName(res.CsvPath));

                    string[] lines = File.ReadAllLines(res.CsvPath);
                    T.Eq(2, lines.Length, "cabecera + 1 fila");
                    T.Eq(expectedCols, lines[1].Split(',').Length, "numero de columnas exacto (tick metrics ON)");

                    // Verificar que .meta.json es JSON valido parseable por MiniJson
                    var meta = JObject.Parse(File.ReadAllText(res.MetaPath));
                    T.Eq("MNQ", meta["master_instrument"].Value<string>(), "meta master_instrument");
                    T.Eq(910, meta["bars_period_type_id"].Value<int>(), "meta bars_period_type_id");
                    T.Eq("PureVIB", meta["bars_type_tag"].Value<string>(), "meta bars_type_tag");
                    T.Eq(1, meta["bars_exported"].Value<int>(), "meta bars_exported");
                    T.Eq(0, meta["vol_mismatch_bars"].Value<int>(), "meta vol_mismatch_bars");
                });

                // Caso 2: IncludeTickMetrics = false (PureDollar OHLCV rapido; ignora Value2=1 residual de NT8)
                T.WithTempDir(delegate (string dir)
                {
                    var cfg = MakeConfig(dir, includeTick: false);
                    cfg.BarsPeriodTypeId = 911;
                    cfg.BarsTypeName = "Pure Dollar $50M";
                    cfg.Value = 50000;
                    cfg.Value2 = 1;

                    PureBarsExportResult res;
                    using (var eng = new PureBarsExportEngine(cfg))
                    {
                        DateTime t = new DateTime(2026, 5, 4, 15, 0, 0, 0, DateTimeKind.Utc);
                        eng.OnClosedBar(0, t, 20000.0, 20010.0, 19995.0, 20005.0, 1200, true);
                        res = eng.FinalizeExport();
                    }

                    string[] lines = File.ReadAllLines(res.CsvPath);
                    T.Eq(2, lines.Length, "cabecera + 1 fila OHLCV");
                    T.Eq(expectedCols, lines[1].Split(',').Length, "numero de columnas exacto (tick metrics OFF)");
                    T.True(Path.GetFileName(res.CsvPath).StartsWith("MNQ_PureDollar_50000_20260504_20260504"),
                        "nombre automatico PureDollar correcto: " + Path.GetFileName(res.CsvPath));
                });
            });
        }
    }
}
