using System.Diagnostics;
using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

const int Frames = 60, Channels = 11, Sessions = 120;
using var metrics = JsonDocument.Parse(File.ReadAllText("results/metrics.json"));
var threshold = metrics.RootElement.GetProperty("events").GetProperty("dual").GetProperty("threshold").GetDouble();
using var input = new BinaryReader(File.OpenRead("results/inputs.bin"));
using var reference = new BinaryReader(File.OpenRead("results/reference.bin"));
using var events = new BinaryReader(File.OpenRead("results/events.bin"));
using var options = new SessionOptions { IntraOpNumThreads = 1 };
var clock = Stopwatch.StartNew();
using var session = new InferenceSession("results/crossing.onnx", options);
double loadMs = clock.Elapsed.TotalMilliseconds;
var latency = new List<double>();
double maxError = 0;
int mismatches = 0;
for (int row = 0; row < Sessions; row++)
{
    var tensor = new DenseTensor<float>(new[] { 1, Channels, Frames });
    for (int j = 0; j < Channels * Frames; j++) tensor.Buffer.Span[j] = input.ReadSingle();
    var feeds = new[] { NamedOnnxValue.CreateFromTensor("sensors", tensor) };
    clock.Restart();
    using var outputs = session.Run(feeds);
    latency.Add(clock.Elapsed.TotalMilliseconds);
    var logits = outputs.First().AsEnumerable<float>().ToArray();
    foreach (var score in logits)
        maxError = Math.Max(maxError, Math.Abs(score - reference.ReadSingle()));
    int last = -10, prior = 0;
    for (int t = 0; t < Frames; t++)
    {
        double p = 1.0 / (1.0 + Math.Exp(-logits[t]));
        int current = p >= threshold ? (logits[Frames+t] > 0 ? 1 : -1) : 0;
        bool emit = current != 0 && prior == current && t - last >= 10;
        if (emit) last = t;
        if ((emit ? current : 0) != events.ReadInt32()) mismatches++;
        prior = current;
    }
}
if (!double.IsFinite(maxError) || maxError > 1e-4 || mismatches > 0)
    throw new InvalidDataException($"Logit drift {maxError}, decision mismatches {mismatches}");
var warm = latency.Skip(10).OrderBy(t => t).ToArray();
double Percentile(double p) => warm[(int)Math.Ceiling(p * warm.Length)-1];
var report = new { sessions = Sessions, frame_decisions = Frames * Sessions, mismatches, maxError,
    loadMs, firstRunMs = latency[0], warmCount = warm.Length, p50Ms = Percentile(.50), p99Ms = Percentile(.99) };
var json = JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true });
Console.WriteLine(json);
File.WriteAllText("results/dotnet.json", json + Environment.NewLine);
