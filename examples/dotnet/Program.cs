using System.Text;

// Legacy SI /predict client for the local console service. For the current
// backend integration use the /v1 contract in docs/ai-contract.md instead.
// In ASP.NET Core, reuse HttpClient through IHttpClientFactory.
if (args.Length != 1)
{
    Console.Error.WriteLine("Usage: dotnet run --project examples/dotnet -- data/demo/request.json");
    return 1;
}

using var http = new HttpClient
{
    BaseAddress = new Uri("http://127.0.0.1:8001"),
    Timeout = TimeSpan.FromSeconds(2)
};
using var body = new StringContent(await File.ReadAllTextAsync(args[0]), Encoding.UTF8, "application/json");
using var response = await http.PostAsync("/predict", body);
Console.WriteLine(await response.Content.ReadAsStringAsync());
return response.IsSuccessStatusCode ? 0 : 1;
