using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using System.Text.Json;

using var session = new InferenceSession("model.onnx");
using var fixture = JsonDocument.Parse(File.ReadAllText("parity.json"));
double maxError = 0;
int count = 0;
foreach (var row in fixture.RootElement.EnumerateArray())
{
    var features = row.GetProperty("x").EnumerateArray().Select(x => x.GetSingle()).ToArray();
    var input = new DenseTensor<float>(features, new[] { 1, 3 });
    var feed = new[] { NamedOnnxValue.CreateFromTensor("x", input) };
    using var outputs = session.Run(feed);
    var actual = outputs.First().AsEnumerable<float>().Single();
    var expected = row.GetProperty("p").GetDouble();
    var error = Math.Abs(actual - expected);
    if (!double.IsFinite(error) || error > 1e-5 || (actual > .5) != (expected > .5))
        throw new InvalidDataException($"Prediction mismatch at example {count}");
    maxError = Math.Max(maxError, error);
    count++;
}
if (count != 200) throw new InvalidDataException("Expected 200 test cases");
Console.WriteLine($"{count} predictions matched. Maximum absolute error {maxError:G4}");
