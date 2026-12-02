// =====================================================================
// PureBarsExportEngine.cs
//
// Motor en C# 7.3 PURO (0 referencias a NinjaTrader.*) para exportar
// barras construidas por Pure*BarsType (910..913) o cualquier serie
// NT8 a CSV + sidecar .meta.json listos para investigación en Python.
//
// Garantías clave:
//   - 100 % causal: ninguna columna mira barras futuras.
//   - Sincronización exacta tick -> barra por drenaje FIFO de volumen
//     (sin ambigüedad cuando varios ticks comparten el mismo milisegundo
//     entre el cierre de la barra b y la apertura de b+1), con auditoría
//     explícita `vol_diff` en cada fila.
//   - Clasificación de agresor idéntica a PureDeltaImbalanceBarsType
//     (bid/ask real de db\tick\ con fallback uptick/downtick).
//   - Escritura en búfer de 64 KB sobre fichero temporal .tmp + rename
//     atómico al finalizar (sin pérdida de filas en ráfagas históricas).
// =====================================================================

using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;

namespace HFT_BOT_ML
{
    public sealed class PureBarsExportConfig
    {
        public string InstrumentFullName = "";
        public string MasterInstrument = "";
        public int BarsPeriodTypeId;
        public string BarsTypeName = "";
        public int Value;
        public int Value2;
        public double TickSize = 0.25;
        public double PointValue = 1.0;
        public string MergePolicy = "Unknown";
        public bool IsRolloverAdjusted;
        public string Nt8TimeZoneId = "UTC";
        public bool IncludeTickMetrics = true;
        public string OutputDirectory = "";
        public bool OverwriteExisting = true;
        public string FileNameOverride = "";
    }

    public struct PureBarTick
    {
        public DateTime TimeUtc;
        public double Price;
        public double Bid;
        public double Ask;
        public long Volume;
    }

    public sealed class PureBarRecord
    {
        public int BarIdx;
        public DateTime? OpenTimeUtc;
        public DateTime CloseTimeUtc;
        public long DurationMs;
        public bool IsSessionStart;
        public double Open;
        public double High;
        public double Low;
        public double Close;
        public long Volume;
        public int TickCount;
        public long BuyVol;
        public long SellVol;
        public long Delta;
        public double DeltaPct;
        public long MaxDelta;
        public long MinDelta;
        public double NotionalUsd;
        public double VwapBar;
        public double PocPrice;
        public double CloseBid;
        public double CloseAsk;
        public long VolDiff;
    }

    public sealed class PureBarsExportResult
    {
        public string CsvPath;
        public string MetaPath;
        public int BarsExported;
        public int VolMismatchBars;
        public long StragglerTicksDropped;
        public DateTime? FirstBarUtc;
        public DateTime? LastBarUtc;
    }

    public sealed class PureBarsExportEngine : IDisposable
    {
        public const string ExporterVersion = "1.0";

        public const string CsvHeader =
            "bar_idx,open_time_utc,close_time_utc,duration_ms,is_session_start," +
            "open,high,low,close,volume," +
            "tick_count,buy_vol,sell_vol,delta,delta_pct,max_delta,min_delta," +
            "notional_usd,vwap_bar,poc_price,close_bid,close_ask,vol_diff";

        private static readonly char[] InvalidFileChars = Path.GetInvalidFileNameChars();
        private static readonly CultureInfo Inv = CultureInfo.InvariantCulture;

        private readonly PureBarsExportConfig _cfg;
        private readonly Queue<PureBarTick> _tickQueue = new Queue<PureBarTick>(1024);
        private readonly Dictionary<long, long> _pocBuckets = new Dictionary<long, long>(64);

        private StreamWriter _writer;
        private string _tempCsvPath;
        private bool _finalized;
        private bool _disposed;

        // Cola de barras pendientes (cuando IncludeTickMetrics=true): en NT8 multi-serie,
        // cuando 1 o varias barras primarias cierran en el mismo milisegundo T (p. ej. ráfaga
        // de barridos institucionales en PureDelta/PureDollar/PureReversal), NT8 dispara TODOS
        // los BarsInProgress==0 de T ANTES de entregar los ticks de T en BarsInProgress==1.
        // Solo drenamos barras pendientes cuyo CloseUtc sea ESTRICTAMENTE anterior (<) al nuevo
        // timestamp recibido (en EnqueueTick o en OnClosedBar), y el resto al finalizar.
        private struct PendingBarData
        {
            public int BarIdx;
            public DateTime CloseUtc;
            public double Open;
            public double High;
            public double Low;
            public double Close;
            public long Volume;
            public bool IsSessionStart;
        }
        private readonly Queue<PendingBarData> _pendingBars = new Queue<PendingBarData>(16);

        // Estado persistente para fallback uptick/downtick cuando falta bid/ask
        private double _lastTickPrice;
        private int _lastTickSide;

        // Estadísticas acumuladas
        private int _barsExported;
        private int _volMismatchBars;
        private long _stragglerTicksDropped;
        private DateTime? _firstBarUtc;
        private DateTime? _lastBarUtc;
        private PureBarRecord _lastRecord;
        private PureBarsExportResult _result;

        public PureBarsExportEngine(PureBarsExportConfig config)
        {
            if (config == null) throw new ArgumentNullException("config");
            if (string.IsNullOrWhiteSpace(config.OutputDirectory))
                throw new ArgumentException("OutputDirectory es obligatorio.", "config");
            if (!(config.PointValue > 0.0))
                throw new ArgumentOutOfRangeException("config", "PointValue debe ser > 0.");

            _cfg = config;
            OpenTempWriter();
        }

        public int BarsExported { get { return _barsExported; } }
        public int VolMismatchBars { get { return _volMismatchBars; } }
        public long StragglerTicksDropped { get { return _stragglerTicksDropped; } }
        public int PendingTicks { get { return _tickQueue.Count; } }
        public bool HasPendingBar { get { return _pendingBars.Count > 0; } }
        public int PendingBarCount { get { return _pendingBars.Count; } }
        public bool IsFinalized { get { return _finalized; } }
        public PureBarRecord LastRecord { get { return _lastRecord; } }
        public PureBarsExportResult Result { get { return _result; } }

        private void OpenTempWriter()
        {
            Directory.CreateDirectory(_cfg.OutputDirectory);
            string tag = SafeFileToken(ResolveBarsTypeTag(_cfg.BarsPeriodTypeId, _cfg.BarsTypeName, _cfg.Value2));
            string master = SafeFileToken(string.IsNullOrEmpty(_cfg.MasterInstrument) ? "INST" : _cfg.MasterInstrument);
            string tmpName = string.Format(Inv, ".{0}_{1}_{2}.tmp",
                master, tag, Guid.NewGuid().ToString("N").Substring(0, 8));
            _tempCsvPath = Path.Combine(_cfg.OutputDirectory, tmpName);
            _writer = new StreamWriter(
                new FileStream(_tempCsvPath, FileMode.Create, FileAccess.Write, FileShare.Read, 65536),
                new UTF8Encoding(false),
                65536);
            _writer.WriteLine(CsvHeader);
        }

        /// <summary>
        /// Encola un tick de la serie 1-Tick (timestamp ya convertido a UTC).
        /// Si el timestamp supera estrictamente el CloseUtc de barras pendientes, drena primero
        /// esas barras ya completadas para mantener la FIFO mínima.
        /// </summary>
        public void EnqueueTick(DateTime timeUtc, double price, double bid, double ask, long volume)
        {
            if (_finalized || _disposed || !_cfg.IncludeTickMetrics)
                return;
            if (volume <= 0 || double.IsNaN(price) || double.IsInfinity(price))
                return;

            DateTime utc = EnsureUtc(timeUtc);

            // Si ya avanzó el reloj por encima de barras pendientes, todos los ticks de esas
            // barras ya entraron en la FIFO: drenarlas antes de encolar este tick posterior.
            FlushPendingBarsBefore(utc);

            _tickQueue.Enqueue(new PureBarTick
            {
                TimeUtc = utc,
                Price = price,
                Bid = bid,
                Ask = ask,
                Volume = volume
            });
        }

        /// <summary>
        /// Registra una barra cerrada de la serie primaria.
        /// Con IncludeTickMetrics=true encola la barra y solo drena las pendientes con
        /// CloseUtc estrictamente anterior al de la nueva barra (para absorber ráfagas de
        /// varias barras en el mismo milisegundo cuyos ticks NT8 entrega después).
        /// Devuelve la última barra drenada en esta llamada (o null si ninguna quedó lista aún).
        /// Con IncludeTickMetrics=false escribe y devuelve la barra de inmediato.
        /// </summary>
        public PureBarRecord OnClosedBar(
            int barIdx,
            DateTime barCloseUtc,
            double open,
            double high,
            double low,
            double close,
            long volume,
            bool isSessionStart)
        {
            if (_finalized || _disposed)
                return null;

            var incoming = new PendingBarData
            {
                BarIdx = barIdx,
                CloseUtc = EnsureUtc(barCloseUtc),
                Open = open,
                High = high,
                Low = low,
                Close = close,
                Volume = volume < 0 ? 0 : volume,
                IsSessionStart = isSessionStart
            };

            if (!_cfg.IncludeTickMetrics)
                return ProcessAndWriteBar(incoming);

            PureBarRecord lastFlushed = FlushPendingBarsBefore(incoming.CloseUtc);
            _pendingBars.Enqueue(incoming);
            return lastFlushed;
        }

        /// <summary>
        /// Drena y escribe todas las barras pendientes cuyo CloseUtc es estrictamente
        /// anterior a `cutoffUtc`. Devuelve la última barra drenada o null.
        /// </summary>
        private PureBarRecord FlushPendingBarsBefore(DateTime cutoffUtc)
        {
            PureBarRecord last = null;
            while (_pendingBars.Count > 0 && _pendingBars.Peek().CloseUtc < cutoffUtc)
            {
                last = ProcessAndWriteBar(_pendingBars.Dequeue());
            }
            return last;
        }

        /// <summary>
        /// Drena y escribe todas las barras pendientes en espera (si las hay).
        /// Devuelve la última barra drenada o null. Se invoca automáticamente en FinalizeExport().
        /// </summary>
        public PureBarRecord FlushPendingBar()
        {
            if (_pendingBars.Count == 0 || _finalized || _disposed)
                return null;
            PureBarRecord last = null;
            while (_pendingBars.Count > 0)
            {
                last = ProcessAndWriteBar(_pendingBars.Dequeue());
            }
            return last;
        }

        private PureBarRecord ProcessAndWriteBar(PendingBarData bar)
        {
            var rec = new PureBarRecord
            {
                BarIdx = bar.BarIdx,
                OpenTimeUtc = null,
                CloseTimeUtc = bar.CloseUtc,
                DurationMs = 0,
                IsSessionStart = bar.IsSessionStart,
                Open = bar.Open,
                High = bar.High,
                Low = bar.Low,
                Close = bar.Close,
                Volume = bar.Volume,
                TickCount = 0,
                BuyVol = 0,
                SellVol = 0,
                Delta = 0,
                DeltaPct = double.NaN,
                MaxDelta = 0,
                MinDelta = 0,
                NotionalUsd = double.NaN,
                VwapBar = double.NaN,
                PocPrice = double.NaN,
                CloseBid = double.NaN,
                CloseAsk = double.NaN,
                VolDiff = 0
            };

            if (_cfg.IncludeTickMetrics)
            {
                DrainTicksForBar(rec, bar.CloseUtc, bar.Volume);
            }

            if (_firstBarUtc == null) _firstBarUtc = bar.CloseUtc;
            _lastBarUtc = bar.CloseUtc;
            _barsExported++;
            if (rec.VolDiff != 0) _volMismatchBars++;
            _lastRecord = rec;

            _writer.WriteLine(FormatCsvRow(rec));
            return rec;
        }

        private void DrainTicksForBar(PureBarRecord rec, DateTime closeUtc, long barVolume)
        {
            _pocBuckets.Clear();
            long drainedVol = 0;
            int tickCount = 0;
            long buyVol = 0;
            long sellVol = 0;
            long curDelta = 0;
            long maxDelta = 0;
            long minDelta = 0;
            double sumPriceVol = 0.0;
            double notionalUsd = 0.0;
            DateTime? firstTickUtc = null;
            double lastValidBid = double.NaN;
            double lastValidAsk = double.NaN;

            double tickSize = _cfg.TickSize > 0.0 ? _cfg.TickSize : 0.0;
            double pointValue = _cfg.PointValue;

            // Drenar ticks FIFO hasta igualar exactamente el volumen de la barra.
            // Como Pure*BarsType nunca divide un tick entre dos barras, detenerse al
            // alcanzar `barVolume` separa con precisión incluso ticks del mismo milisegundo.
            while (_tickQueue.Count > 0 && drainedVol < barVolume)
            {
                PureBarTick tk = _tickQueue.Peek();

                // Nunca consumir un tick con timestamp posterior al cierre de la barra.
                if (tk.TimeUtc > closeUtc)
                    break;

                // Si ya drenamos algo y el siguiente tick excedería el volumen de la barra,
                // pertenece a la barra siguiente (posible desfase previo): no robarlo.
                if (drainedVol > 0 && drainedVol + tk.Volume > barVolume)
                    break;

                _tickQueue.Dequeue();

                if (firstTickUtc == null)
                    firstTickUtc = tk.TimeUtc;

                int side = ClassifyAggressor(tk.Price, tk.Bid, tk.Ask, ref _lastTickPrice, ref _lastTickSide);
                tickCount++;
                drainedVol += tk.Volume;

                if (side > 0)
                {
                    buyVol += tk.Volume;
                    curDelta += tk.Volume;
                }
                else if (side < 0)
                {
                    sellVol += tk.Volume;
                    curDelta -= tk.Volume;
                }

                if (curDelta > maxDelta) maxDelta = curDelta;
                if (curDelta < minDelta) minDelta = curDelta;

                sumPriceVol += tk.Price * tk.Volume;
                notionalUsd += Math.Abs(tk.Price) * tk.Volume * pointValue;

                if (IsValidQuote(tk.Bid, tk.Ask))
                {
                    lastValidBid = tk.Bid;
                    lastValidAsk = tk.Ask;
                }

                if (tickSize > 0.0)
                {
                    long bucket = (long)Math.Round(tk.Price / tickSize, MidpointRounding.AwayFromZero);
                    long prev;
                    _pocBuckets.TryGetValue(bucket, out prev);
                    _pocBuckets[bucket] = prev + tk.Volume;
                }
            }

            // Autocuración: cualquier tick que quede en cola con timestamp ESTRICTAMENTE
            // anterior al cierre de esta barra ya no puede pertenecer a ninguna barra futura.
            long stragglerVol = 0;
            while (_tickQueue.Count > 0 && _tickQueue.Peek().TimeUtc < closeUtc)
            {
                PureBarTick orphan = _tickQueue.Dequeue();
                stragglerVol += orphan.Volume;
                _stragglerTicksDropped++;
            }

            rec.TickCount = tickCount;
            rec.BuyVol = buyVol;
            rec.SellVol = sellVol;
            rec.Delta = curDelta;
            rec.DeltaPct = barVolume > 0 ? ((double)curDelta / barVolume) : 0.0;
            rec.MaxDelta = maxDelta;
            rec.MinDelta = minDelta;
            rec.NotionalUsd = notionalUsd;
            rec.CloseBid = lastValidBid;
            rec.CloseAsk = lastValidAsk;
            rec.VolDiff = (drainedVol - barVolume) + stragglerVol;

            if (firstTickUtc.HasValue)
            {
                rec.OpenTimeUtc = firstTickUtc.Value;
                long ms = (long)Math.Round((closeUtc - firstTickUtc.Value).TotalMilliseconds);
                rec.DurationMs = ms < 0 ? 0 : ms;
            }
            else
            {
                rec.OpenTimeUtc = closeUtc;
                rec.DurationMs = 0;
            }

            double vwap = drainedVol > 0 ? (sumPriceVol / drainedVol) : rec.Close;
            rec.VwapBar = vwap;
            rec.PocPrice = ComputePocPrice(_pocBuckets, tickSize, vwap, rec.Close);
        }

        /// <summary>
        /// Clasifica el lado agresor de un tick replicando exactamente
        /// PureDeltaImbalanceBarsType.ClassifyAggressor (bid/ask real + fallback uptick/downtick).
        /// </summary>
        public static int ClassifyAggressor(
            double price,
            double bid,
            double ask,
            ref double lastPrice,
            ref int lastSide)
        {
            if (IsValidQuote(bid, ask))
            {
                lastPrice = price;
                if (price >= ask) { lastSide = 1; return 1; }
                if (price <= bid) { lastSide = -1; return -1; }
                return 0;
            }

            if (lastPrice > 0.0)
            {
                if (price > lastPrice) lastSide = 1;
                else if (price < lastPrice) lastSide = -1;
            }
            lastPrice = price;
            return lastSide;
        }

        private static bool IsValidQuote(double bid, double ask)
        {
            return !double.IsNaN(ask) && !double.IsNaN(bid)
                && !double.IsInfinity(ask) && !double.IsInfinity(bid)
                && ask > double.MinValue && bid > double.MinValue
                && ask > 0.0 && bid > 0.0;
        }

        private static double ComputePocPrice(
            Dictionary<long, long> buckets,
            double tickSize,
            double vwap,
            double fallbackClose)
        {
            if (buckets.Count == 0 || !(tickSize > 0.0))
                return fallbackClose;

            long bestVol = -1;
            double bestPrice = fallbackClose;
            double bestDistVwap = double.MaxValue;

            foreach (var kv in buckets)
            {
                double px = kv.Key * tickSize;
                long v = kv.Value;
                double dist = Math.Abs(px - vwap);

                if (v > bestVol
                    || (v == bestVol && dist < bestDistVwap - 1e-12)
                    || (v == bestVol && Math.Abs(dist - bestDistVwap) <= 1e-12 && px > bestPrice))
                {
                    bestVol = v;
                    bestPrice = px;
                    bestDistVwap = dist;
                }
            }
            return bestPrice;
        }

        /// <summary>
        /// Cierra el flujo, renombra atómicamente el .tmp al .csv definitivo y escribe .meta.json.
        /// Idempotente: llamadas repetidas devuelven el mismo resultado.
        /// </summary>
        public PureBarsExportResult FinalizeExport()
        {
            if (_finalized)
                return _result;

            // Drenar todas las barras pendientes antes de sellar el fichero.
            if (_pendingBars.Count > 0)
                FlushPendingBar();

            _finalized = true;

            if (_writer != null)
            {
                _writer.Flush();
                _writer.Dispose();
                _writer = null;
            }

            string baseName = BuildOutputBaseName(_cfg, _firstBarUtc, _lastBarUtc);
            string finalCsv = Path.Combine(_cfg.OutputDirectory, baseName + ".csv");
            string finalMeta = Path.Combine(_cfg.OutputDirectory, baseName + ".meta.json");

            if (!_cfg.OverwriteExisting && File.Exists(finalCsv))
            {
                string stamp = DateTime.UtcNow.ToString("yyyyMMdd_HHmmss", Inv);
                finalCsv = Path.Combine(_cfg.OutputDirectory, baseName + "_" + stamp + ".csv");
                finalMeta = Path.Combine(_cfg.OutputDirectory, baseName + "_" + stamp + ".meta.json");
            }

            if (File.Exists(_tempCsvPath))
            {
                if (File.Exists(finalCsv))
                    File.Delete(finalCsv);
                File.Move(_tempCsvPath, finalCsv);
            }

            File.WriteAllText(finalMeta, BuildMetaJson(), new UTF8Encoding(false));

            _result = new PureBarsExportResult
            {
                CsvPath = finalCsv,
                MetaPath = finalMeta,
                BarsExported = _barsExported,
                VolMismatchBars = _volMismatchBars,
                StragglerTicksDropped = _stragglerTicksDropped,
                FirstBarUtc = _firstBarUtc,
                LastBarUtc = _lastBarUtc
            };
            return _result;
        }

        public void Dispose()
        {
            if (_disposed) return;
            try
            {
                if (!_finalized && (_barsExported > 0 || _pendingBars.Count > 0))
                    FinalizeExport();
                else
                    CleanupTemp();
            }
            finally
            {
                _disposed = true;
            }
        }

        private void CleanupTemp()
        {
            if (_writer != null)
            {
                try { _writer.Dispose(); } catch { /* ignore */ }
                _writer = null;
            }
            if (!string.IsNullOrEmpty(_tempCsvPath) && File.Exists(_tempCsvPath))
            {
                try { File.Delete(_tempCsvPath); } catch { /* ignore */ }
            }
        }

        public static string ResolveBarsTypeTag(int barsPeriodTypeId, string barsTypeName, int value2)
        {
            switch (barsPeriodTypeId)
            {
                case 910: return value2 > 0 ? "PureVIB" : "PureDelta";
                case 911: return "PureDollar";
                case 912: return "PureReversal";
                case 913: return "PureAdaptiveRange";
                default:
                    return string.IsNullOrWhiteSpace(barsTypeName)
                        ? ("BarsType" + barsPeriodTypeId)
                        : barsTypeName;
            }
        }

        public static string BuildOutputBaseName(
            PureBarsExportConfig cfg,
            DateTime? firstBarUtc,
            DateTime? lastBarUtc)
        {
            if (!string.IsNullOrWhiteSpace(cfg.FileNameOverride))
            {
                string ov = cfg.FileNameOverride.Trim();
                if (ov.EndsWith(".csv", StringComparison.OrdinalIgnoreCase))
                    ov = ov.Substring(0, ov.Length - 4);
                return SafeFileToken(ov);
            }

            string master = SafeFileToken(string.IsNullOrEmpty(cfg.MasterInstrument) ? "INST" : cfg.MasterInstrument);
            string tag = SafeFileToken(ResolveBarsTypeTag(cfg.BarsPeriodTypeId, cfg.BarsTypeName, cfg.Value2));
            // PureDollar (911) oculta Value2 en NT8 pero el BarsPeriod conserva Value2=1 por defecto.
            bool includeValue2 = cfg.Value2 > 0 && cfg.BarsPeriodTypeId != 911;
            string paramPart = includeValue2
                ? string.Format(Inv, "{0}_{1}", cfg.Value, cfg.Value2)
                : string.Format(Inv, "{0}", cfg.Value);

            string datePart = (firstBarUtc.HasValue && lastBarUtc.HasValue)
                ? string.Format(Inv, "{0:yyyyMMdd}_{1:yyyyMMdd}", firstBarUtc.Value, lastBarUtc.Value)
                : "empty";

            return string.Format(Inv, "{0}_{1}_{2}_{3}", master, tag, paramPart, datePart);
        }

        public static string SafeFileToken(string raw)
        {
            if (string.IsNullOrWhiteSpace(raw)) return "unnamed";
            var sb = new StringBuilder(raw.Length);
            bool prevUnderscore = false;
            for (int i = 0; i < raw.Length; i++)
            {
                char c = raw[i];
                bool bad = char.IsWhiteSpace(c) || c == '/' || c == '\\' || c == ':'
                    || Array.IndexOf(InvalidFileChars, c) >= 0;
                if (bad)
                {
                    if (!prevUnderscore && sb.Length > 0)
                    {
                        sb.Append('_');
                        prevUnderscore = true;
                    }
                }
                else
                {
                    sb.Append(c);
                    prevUnderscore = false;
                }
            }
            string s = sb.ToString().TrimEnd('_');
            return s.Length > 0 ? s : "unnamed";
        }

        private string FormatCsvRow(PureBarRecord r)
        {
            var sb = new StringBuilder(192);
            sb.Append(r.BarIdx.ToString(Inv)).Append(',');
            sb.Append(r.OpenTimeUtc.HasValue ? FormatUtc(r.OpenTimeUtc.Value) : "").Append(',');
            sb.Append(FormatUtc(r.CloseTimeUtc)).Append(',');
            sb.Append(r.DurationMs.ToString(Inv)).Append(',');
            sb.Append(r.IsSessionStart ? '1' : '0').Append(',');
            sb.Append(FmtDouble(r.Open)).Append(',');
            sb.Append(FmtDouble(r.High)).Append(',');
            sb.Append(FmtDouble(r.Low)).Append(',');
            sb.Append(FmtDouble(r.Close)).Append(',');
            sb.Append(r.Volume.ToString(Inv)).Append(',');
            if (_cfg.IncludeTickMetrics)
            {
                sb.Append(r.TickCount.ToString(Inv)).Append(',');
                sb.Append(r.BuyVol.ToString(Inv)).Append(',');
                sb.Append(r.SellVol.ToString(Inv)).Append(',');
                sb.Append(r.Delta.ToString(Inv)).Append(',');
                sb.Append(FmtDouble(r.DeltaPct)).Append(',');
                sb.Append(r.MaxDelta.ToString(Inv)).Append(',');
                sb.Append(r.MinDelta.ToString(Inv)).Append(',');
                sb.Append(FmtDouble(r.NotionalUsd)).Append(',');
                sb.Append(FmtDouble(r.VwapBar)).Append(',');
                sb.Append(FmtDouble(r.PocPrice)).Append(',');
                sb.Append(FmtDouble(r.CloseBid)).Append(',');
                sb.Append(FmtDouble(r.CloseAsk)).Append(',');
                sb.Append(r.VolDiff.ToString(Inv));
            }
            else
            {
                // 13 campos (12 comas) coherentes con CsvHeader cuando se exporta solo OHLCV
                sb.Append("0,,,,,,,,,,,,0");
            }
            return sb.ToString();
        }

        private string BuildMetaJson()
        {
            var sb = new StringBuilder(512);
            sb.AppendLine("{");
            sb.Append("  \"exporter_version\": ").Append(JsonStr(ExporterVersion)).AppendLine(",");
            sb.Append("  \"instrument\": ").Append(JsonStr(_cfg.InstrumentFullName)).AppendLine(",");
            sb.Append("  \"master_instrument\": ").Append(JsonStr(_cfg.MasterInstrument)).AppendLine(",");
            sb.Append("  \"bars_period_type_id\": ").Append(_cfg.BarsPeriodTypeId.ToString(Inv)).AppendLine(",");
            sb.Append("  \"bars_type_tag\": ").Append(JsonStr(ResolveBarsTypeTag(_cfg.BarsPeriodTypeId, _cfg.BarsTypeName, _cfg.Value2))).AppendLine(",");
            sb.Append("  \"bars_type_name\": ").Append(JsonStr(_cfg.BarsTypeName)).AppendLine(",");
            sb.Append("  \"value\": ").Append(_cfg.Value.ToString(Inv)).AppendLine(",");
            sb.Append("  \"value2\": ").Append(_cfg.Value2.ToString(Inv)).AppendLine(",");
            sb.Append("  \"tick_size\": ").Append(FmtDouble(_cfg.TickSize)).AppendLine(",");
            sb.Append("  \"point_value\": ").Append(FmtDouble(_cfg.PointValue)).AppendLine(",");
            sb.Append("  \"merge_policy\": ").Append(JsonStr(_cfg.MergePolicy)).AppendLine(",");
            sb.Append("  \"is_rollover_adjusted\": ").Append(_cfg.IsRolloverAdjusted ? "true" : "false").AppendLine(",");
            sb.Append("  \"nt8_timezone\": ").Append(JsonStr(_cfg.Nt8TimeZoneId)).AppendLine(",");
            sb.Append("  \"include_tick_metrics\": ").Append(_cfg.IncludeTickMetrics ? "true" : "false").AppendLine(",");
            sb.Append("  \"bars_exported\": ").Append(_barsExported.ToString(Inv)).AppendLine(",");
            sb.Append("  \"vol_mismatch_bars\": ").Append(_volMismatchBars.ToString(Inv)).AppendLine(",");
            sb.Append("  \"straggler_ticks_dropped\": ").Append(_stragglerTicksDropped.ToString(Inv)).AppendLine(",");
            sb.Append("  \"first_bar_utc\": ").Append(_firstBarUtc.HasValue ? JsonStr(FormatUtc(_firstBarUtc.Value)) : "null").AppendLine(",");
            sb.Append("  \"last_bar_utc\": ").Append(_lastBarUtc.HasValue ? JsonStr(FormatUtc(_lastBarUtc.Value)) : "null").AppendLine();
            sb.Append("}");
            return sb.ToString();
        }

        private static string FormatUtc(DateTime utc)
        {
            return utc.ToString("yyyy-MM-dd HH:mm:ss.fff", Inv);
        }

        private static string FmtDouble(double v)
        {
            if (double.IsNaN(v) || double.IsInfinity(v))
                return "";
            return v.ToString("0.######", Inv);
        }

        private static string JsonStr(string s)
        {
            if (s == null) return "null";
            var sb = new StringBuilder(s.Length + 2);
            sb.Append('"');
            for (int i = 0; i < s.Length; i++)
            {
                char c = s[i];
                if (c == '\\') sb.Append("\\\\");
                else if (c == '"') sb.Append("\\\"");
                else if (c == '\r') sb.Append("\\r");
                else if (c == '\n') sb.Append("\\n");
                else if (c == '\t') sb.Append("\\t");
                else sb.Append(c);
            }
            sb.Append('"');
            return sb.ToString();
        }

        private static DateTime EnsureUtc(DateTime dt)
        {
            return dt.Kind == DateTimeKind.Utc ? dt : DateTime.SpecifyKind(dt, DateTimeKind.Utc);
        }
    }
}
