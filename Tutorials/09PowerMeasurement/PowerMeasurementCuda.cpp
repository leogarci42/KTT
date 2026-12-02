// KTT tutorial demonstrating energy-aware kernel tuning via weighted
// duration/energy objectives.
//
// The tutorial performs three real optimizations of the same kernel, each
// driven by a different objective, and shows that the searcher is steered
// towards a different answer depending on the user input:
//   1) Duration          (default objective)  -> fastest configuration.
//   2) Balanced 0.5/0.5 (weighted objective) -> middle ground.
//   3) Energy-only       (weighted objective) -> greenest configuration.
//
// Steering mechanism: every run installs a fresh ktt::McmcSearcher, which is
// the objective-aware searcher (the default DeterministicSearcher sweeps
// exhaustively and ignores objective values). Every run visits all six
// configurations, while the MCMC visit *order* differs per objective,
// evidencing the steering on identical menus. Best configuration per run is
// selected with the local SelectBestResult below (identical semantics to
// ktt::TunerCore::SelectBestResult, reimplemented here so the tutorial only
// depends on public API and compiles with -ISource alone).
//
// Measurement protocol (why runs are comparable):
//   * ms-scale workload (default 64M elements, ~1.5-2 ms per run) so kernel
//     power/timing dominate harness noise and board power actually moves with
//     the configuration. At smaller sizes config gaps (~2%) drown in run to
//     run jitter of the same order; override with --elements for smoke tests.
//   * one warm-up + baseline TuneIteration up front (shared duration/energy
//     references for all three runs, clocks/caches hot).
//   * temperature-gated cooldown between runs back to idle + margin, so every
//     optimization starts from a similar thermal state. Without this, later
//     runs inherit a hotter GPU and slower clocks, biasing the comparison.
//     Setups whose sensor yields nothing usable (non-positive readings, which
//     the engine stores unconditionally) fall back to a fixed 60 s sleep and
//     print n/a instead of fake 0.0 C values.
//   * temperatures are printed everywhere, so thermal parity is shown, not
//     claimed. Total wall time is reported at the end (budget ~10-20 min,
//     finish-regardless on overrun).
//
// This tutorial is only generated and compiled when KTT is configured with
// the --power-usage option (see premake5.lua, project "09PowerMeasurementCuda").
// It requires a power-capable CUDA backend (Nvidia NVML, which provides both
// a total energy counter and temperature). Without power data the test cannot
// measure anything, so it prints a skip notice and exits with code 77 (SKIP)
// instead of running; the KTT library itself only warns and continues without
// power data in that case.
// Users are recommended to start with KTT Introductory guide
// at https://github.com/HiPerCoRe/KTT/blob/master/OnboardingGuide.md
// before reading the tutorial's code.

#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <Api/Objective/TuningObjective.h>
#include <Api/Searcher/McmcSearcher.h>
#include <Api/StopCondition/ConfigurationCount.h>
#include <Ktt.h>
#include <limits>

#if defined(_MSC_VER)
const std::string kernelPrefix = "";
#else
const std::string kernelPrefix = "../";
#endif

namespace
{

// Average temperature over computations carrying temperature data.
// Readings at or below 0 C are discarded: the engine unconditionally stores
// the power manager value, and managers without a working sensor report 0.0,
// which is non-physical for a GPU and would fake thermal parity.
// Returns false through outHas when no usable temperature data exists.
double AverageTemperature(const ktt::KernelResult& result, bool& outHas)
{
    double sum = 0.0;
    size_t count = 0;

    for (const auto& computation : result.GetResults())
    {
        if (computation.HasTemperatureData() && computation.GetTemperature() > 0.0)
        {
            sum += computation.GetTemperature();
            ++count;
        }
    }

    outHas = count > 0;
    return outHas ? sum / static_cast<double>(count) : 0.0;
}

// Average power over computations carrying power data (milliwatts).
// Returns false through outHas when no computation has power data.
uint32_t AveragePower(const ktt::KernelResult& result, bool& outHas)
{
    uint64_t sum = 0;
    size_t count = 0;

    for (const auto& computation : result.GetResults())
    {
        if (computation.HasPowerData())
        {
            sum += computation.GetPowerUsage();
            ++count;
        }
    }

    outHas = count > 0;
    return outHas ? static_cast<uint32_t>(sum / count) : 0;
}

// Total energy over computations carrying energy data (joules).
// Returns false through outHas when no computation has energy data.
double TotalEnergy(const ktt::KernelResult& result, bool& outHas)
{
    double sum = 0.0;
    bool any = false;

    for (const auto& computation : result.GetResults())
    {
        if (computation.HasEnergyData())
        {
            sum += computation.GetEnergyConsumption();
            any = true;
        }
        else if (computation.HasPowerData())
        {
            // Power-only backends derive energy from power x duration inside
            // the computation; reuse the same conversion for display.
            sum += computation.GetEnergyConsumption(computation.GetDuration());
            any = true;
        }
    }

    outHas = any;
    return sum;
}

// Cooldown phase: sleep in 15 s steps until the device temperature reported by
// cheap single-run probes falls back to idleTemp + margin, or timeout expires.
// Probes use no precise measurement so they add negligible heat.
// Prints progress; always returns (finish-regardless), reporting honestly
// whether parity was reached or the timeout tripped.
void CooldownToIdle(ktt::Tuner& tuner, const ktt::KernelId kernel, const double idleTemp,
    const bool tempAvailable, const bool enabled, const double margin, const int timeoutSeconds)
{
    if (!enabled)
    {
        std::cout << "Cooldown skipped by user request (--no-cooldown)." << std::endl;
        return;
    }

    if (!tempAvailable)
    {
        std::cout << "No temperature data available, fixed 60 s cooldown sleep." << std::endl;
        std::this_thread::sleep_for(std::chrono::seconds(60));
        return;
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeoutSeconds);
    std::cout << "Cooldown: waiting for temperature <= " << idleTemp + margin << " C"
        << " (idle " << idleTemp << " C + margin " << margin << " C, timeout "
        << timeoutSeconds << " s)." << std::endl;

    while (true)
    {
        std::this_thread::sleep_for(std::chrono::seconds(15));
        const ktt::KernelResult probe = tuner.TuneIteration(kernel,
            std::vector<ktt::BufferOutputDescriptor>{}, false, std::nullopt);

        bool hasTemp = false;
        const double temp = AverageTemperature(probe, hasTemp);

        if (!hasTemp)
        {
            std::cout << "Cooldown: probe has no temperature data, stopping wait." << std::endl;
            return;
        }

        std::cout << "Cooldown: device at " << temp << " C." << std::endl;

        if (temp <= idleTemp + margin)
        {
            std::cout << "Cooldown: thermal parity reached." << std::endl;
            return;
        }

        if (std::chrono::steady_clock::now() >= deadline)
        {
            std::cout << "Cooldown: timeout tripped at " << temp
                << " C, continuing anyway (finish-regardless)." << std::endl;
            return;
        }
    }
}

struct RunVerdict
{
    std::string title;
    std::string bestConfig;
    uint64_t bestDuration = 0;
    double bestEnergy = 0.0;
    bool hasEnergy = false;
    uint32_t bestPower = 0;
    bool hasPower = false;
    double bestTemp = 0.0;
    bool hasTemp = false;
    double bestScore = 0.0;
    bool hasBest = false;
};

void PrintResults(const std::string& title, const std::vector<ktt::KernelResult>& results)
{
    std::cout << "--- " << title << " ---" << std::endl;
    for (const auto& result : results)
    {
        std::cout << "Configuration: " << result.GetConfiguration().GetString()
            << " -> Duration: " << result.GetTotalDuration() << " ns";

        bool hasPower = false;
        const uint32_t power = AveragePower(result, hasPower);
        bool hasEnergy = false;
        const double energy = TotalEnergy(result, hasEnergy);
        if (hasPower || hasEnergy)
        {
            std::cout << " -> Power: " << (hasPower ? std::to_string(power) : std::string("n/a")) << " mW"
                << " Energy: " << (hasEnergy ? std::to_string(energy) : std::string("n/a")) << " J";
        }

        bool hasTemp = false;
        const double temp = AverageTemperature(result, hasTemp);
        if (hasTemp)
        {
            std::cout << " -> Temp: " << temp << " C";
        }

        if (result.HasObjectiveMetadata())
        {
            std::cout << " -> Objective[" << result.GetObjectiveMetadata().name << "]: "
                << result.GetObjectiveMetadata().score;
        }

        std::cout << " -> Status: " << (result.IsValid() ? "OK" : "FAILED") << std::endl;
    }
}

// Local best-result selection with identical semantics to
// ktt::TunerCore::SelectBestResult (Source/TunerCore.cpp): empty input throws,
// invalid results are skipped, stored metadata scores win when the objective
// name matches and the score is finite, otherwise CanEvaluate -> Evaluate,
// strict < keeps the first result on ties, throws when nothing is evaluable.
// Lives here so the tutorial needs no internal headers (TunerCore.h pulls a
// third-party include chain the tutorial target is not given include paths
// for -- see ctpl_stl.h build failure).
ktt::KernelResult SelectBestResult(const std::vector<ktt::KernelResult>& results,
    const ktt::TuningObjective& objective)
{
    if (results.empty())
    {
        throw ktt::KttException("Unable to select the best result because input vector is empty");
    }

    const std::string objectiveName = objective.GetName();
    double bestScore = std::numeric_limits<double>::infinity();
    size_t bestIdx = results.size();
    bool evaluatedAny = false;

    for (size_t i = 0; i < results.size(); ++i)
    {
        const ktt::KernelResult& candidate = results[i];

        if (!candidate.IsValid())
        {
            continue;
        }

        double score = std::numeric_limits<double>::infinity();

        if (candidate.HasObjectiveMetadata() && candidate.GetObjectiveMetadata().name == objectiveName)
        {
            const double stored = candidate.GetObjectiveMetadata().score;

            if (std::isfinite(stored))
            {
                score = stored;
            }
            else if (objective.CanEvaluate(candidate))
            {
                score = objective.Evaluate(candidate);
            }
            else
            {
                continue;
            }
        }
        else if (objective.CanEvaluate(candidate))
        {
            score = objective.Evaluate(candidate);
        }
        else
        {
            continue;
        }

        evaluatedAny = true;

        if (score < bestScore)
        {
            bestScore = score;
            bestIdx = i;
        }
    }

    if (!evaluatedAny || bestIdx >= results.size())
    {
        throw ktt::KttException("Unable to select the best result because no valid and evaluable result was provided");
    }

    return results[bestIdx];
}

// Picks the best result of a run under the given objective and fills the
// verdict. Never throws: runs without evaluable results report no best.
RunVerdict MakeVerdict(const std::string& title, const std::vector<ktt::KernelResult>& results,
    const ktt::TuningObjective& objective)
{
    RunVerdict verdict;
    verdict.title = title;

    try
    {
        const ktt::KernelResult best = SelectBestResult(results, objective);
        verdict.hasBest = true;
        verdict.bestConfig = best.GetConfiguration().GetString();
        verdict.bestDuration = best.GetTotalDuration();
        verdict.bestEnergy = TotalEnergy(best, verdict.hasEnergy);
        verdict.bestPower = AveragePower(best, verdict.hasPower);
        verdict.bestTemp = AverageTemperature(best, verdict.hasTemp);
        verdict.bestScore = best.HasObjectiveMetadata()
            ? best.GetObjectiveMetadata().score
            : objective.Evaluate(best);
    }
    catch (const ktt::KttException& exception)
    {
        std::cout << "No evaluable best for " << title << ": " << exception.what() << std::endl;
    }

    return verdict;
}

void PrintVerdict(const RunVerdict& verdict)
{
    if (!verdict.hasBest)
    {
        std::cout << "Best under " << verdict.title << ": none." << std::endl;
        return;
    }

    std::cout << "Best under " << verdict.title << ": " << verdict.bestConfig
        << " (duration=" << verdict.bestDuration << " ns"
        << ", energy=" << (verdict.hasEnergy ? std::to_string(verdict.bestEnergy) : std::string("n/a")) << " J"
        << ", power=" << (verdict.hasPower ? std::to_string(verdict.bestPower) : std::string("n/a")) << " mW"
        << ", temp=" << (verdict.hasTemp ? std::to_string(verdict.bestTemp) : std::string("n/a")) << " C"
        << ", score=" << verdict.bestScore << ")" << std::endl;
}

} // namespace

int main(int argc, char** argv)
{
    const auto wallStart = std::chrono::steady_clock::now();

    ktt::DeviceIndex deviceIndex = 0;
    std::string kernelFile = kernelPrefix + "../Tutorials/09PowerMeasurement/CudaKernel.cu";
    size_t numberOfElements = 64 * 1024 * 1024;
    bool cooldownEnabled = true;
    double cooldownMargin = 3.0;
    int cooldownTimeout = 120;

    for (int i = 1; i < argc; ++i)
    {
        const std::string arg(argv[i]);
        if (arg.rfind("--elements=", 0) == 0)
        {
            numberOfElements = std::stoul(arg.substr(std::string("--elements=").size()));
        }
        else if (arg.rfind("--cooldown-timeout=", 0) == 0)
        {
            cooldownTimeout = std::stoi(arg.substr(std::string("--cooldown-timeout=").size()));
        }
        else if (arg.rfind("--cooldown-margin=", 0) == 0)
        {
            cooldownMargin = std::stod(arg.substr(std::string("--cooldown-margin=").size()));
        }
        else if (arg == "--no-cooldown")
        {
            cooldownEnabled = false;
        }
        else if (arg.rfind("--", 0) == 0)
        {
            std::cerr << "Unknown option: " << arg << std::endl;
            return 1;
        }
        else if (i == 1)
        {
            deviceIndex = std::stoul(arg);
        }
        else if (i == 2)
        {
            kernelFile = arg;
        }
    }

    const ktt::DimensionVector gridDimensions(numberOfElements);
    const ktt::DimensionVector blockDimensions;

    std::vector<float> a(numberOfElements);
    std::vector<float> b(numberOfElements);
    std::vector<float> result(numberOfElements, 0.0f);
    const float scalarValue = 3.0f;

    for (size_t i = 0; i < numberOfElements; ++i)
    {
        a[i] = static_cast<float>(i);
        b[i] = static_cast<float>(i + 1);
    }

    ktt::Tuner tuner(0, deviceIndex, ktt::ComputeApi::CUDA);

    const ktt::KernelDefinitionId definition = tuner.AddKernelDefinitionFromFile("vectorAddition", kernelFile, gridDimensions,
            blockDimensions);

    const ktt::ArgumentId aId = tuner.AddArgumentVector(a, ktt::ArgumentAccessType::ReadOnly);
    const ktt::ArgumentId bId = tuner.AddArgumentVector(b, ktt::ArgumentAccessType::ReadOnly);
    const ktt::ArgumentId resultId = tuner.AddArgumentVector(result, ktt::ArgumentAccessType::WriteOnly);
    const ktt::ArgumentId scalarId = tuner.AddArgumentScalar(scalarValue);
    tuner.SetArguments(definition, {aId, bId, resultId, scalarId});

    const ktt::KernelId kernel = tuner.CreateSimpleKernel("Addition", definition);

    tuner.SetReferenceComputation(resultId, [&a, &b, scalarValue](void* buffer)
            {
            float* resultArray = static_cast<float*>(buffer);

            for (size_t i = 0; i < a.size(); ++i)
            {
            resultArray[i] = a[i] + b[i] + scalarValue;
            }
            });

    // Six block sizes: a space small enough for a tutorial budget. Every run
    // visits all six, while the MCMC visit *order* differs per objective,
    // evidencing the steering on identical menus. The global thread-size
    // divide keeps the total work constant across block sizes so energy and
    // duration stay comparable between configurations.
    tuner.AddParameter(kernel, "multiply_block_size",
        std::vector<uint64_t>{16, 32, 64, 128, 256, 512});

    tuner.AddThreadModifier(kernel, {definition}, ktt::ModifierType::Local, ktt::ModifierDimension::X, "multiply_block_size",
            ktt::ModifierAction::Multiply);

    tuner.AddThreadModifier(kernel, {definition}, ktt::ModifierType::Global, ktt::ModifierDimension::X, "multiply_block_size",
            ktt::ModifierAction::Divide);

    tuner.SetTimeUnit(ktt::TimeUnit::Microseconds);

    const std::optional<ktt::PreciseMeasurementParameters> preciseParams =
        ktt::PreciseMeasurementParameters(2000, 20000, 0.005, ktt::DurationCalculationMethod::Minimum);

    // Idle temperature reference on the cold device, then warm-up + shared
    // energy/duration references. All three optimizations below reuse these
    // references so their scores stay comparable.
    std::cout << "Idle temperature probe (cold device)..." << std::endl;
    const ktt::KernelResult idleProbe = tuner.TuneIteration(kernel,
        std::vector<ktt::BufferOutputDescriptor>{}, false, std::nullopt);
    bool idleHasTemp = false;
    const double idleTemp = AverageTemperature(idleProbe, idleHasTemp);
    if (idleHasTemp)
    {
        std::cout << "Idle temperature: " << idleTemp << " C." << std::endl;
    }
    else
    {
        std::cout << "No temperature data; cooldowns fall back to fixed sleep." << std::endl;
    }

    std::cout << "Warm-up + energy-ratio baseline..." << std::endl;
    const ktt::KernelResult baseline =
        tuner.TuneIteration(kernel, std::vector<ktt::BufferOutputDescriptor>{}, false, preciseParams);
    tuner.ClearConfigurationData(kernel);

    if (!baseline.IsValid() || baseline.GetResults().empty())
    {
        std::cerr << "Energy-ratio baseline measurement failed" << std::endl;
        return 1;
    }

    double referenceEnergy = 0.0;
    bool baselineHasEnergy = true;
    for (const auto& computation : baseline.GetResults())
    {
        if (!computation.HasEnergyData() && !computation.HasPowerData())
        {
            baselineHasEnergy = false;
            break;
        }

        referenceEnergy += computation.HasEnergyData()
            ? computation.GetEnergyConsumption()
            : computation.GetEnergyConsumption(computation.GetDuration());
    }

    if (!baselineHasEnergy || !std::isfinite(referenceEnergy) || referenceEnergy <= 0.0)
    {
        std::cout << "Warning: no power/energy data measured; 09PowerMeasurement "
            << "requires a power-capable backend, skipping test." << std::endl;
        return 77;
    }

    const double referenceDuration = static_cast<double>(baseline.GetTotalDuration());
    std::cout << "Energy-ratio baseline: duration=" << referenceDuration
        << " ns energy=" << referenceEnergy << " J" << std::endl;

    // Each optimization gets a fresh MCMC searcher (chain state must not leak
    // between runs) with a short boot phase. All six configurations are
    // visited every run so best-selections are comparable across objectives;
    // the per-objective visit order still differs, showing the steering.
    const uint64_t stopCount = 6;
    const size_t bootIterations = 2;

    auto runOptimization = [&](const std::string& title, const double performanceWeight, const double energyWeight)
    {
        std::cout << "=== " << title << " ===" << std::endl;
        auto searcher = std::make_unique<ktt::McmcSearcher>();
        searcher->SetBootIterations(bootIterations);
        tuner.SetSearcher(kernel, std::move(searcher));
        tuner.ClearConfigurationData(kernel);

        if (performanceWeight == 1.0 && energyWeight == 0.0)
        {
            std::cout << "Objective: Duration (default, no weights set)." << std::endl;
        }
        else
        {
            tuner.SetPerformanceEnergyWeights(kernel, performanceWeight, energyWeight, referenceDuration, referenceEnergy);
        }

        return tuner.Tune(kernel, std::make_unique<ktt::ConfigurationCount>(stopCount), preciseParams);
    };

    // 1) Duration-only (default objective, reference point for the comparison).
    const std::vector<ktt::KernelResult> durationResults = runOptimization("Duration objective", 1.0, 0.0);
    PrintResults("Duration objective", durationResults);
    tuner.SaveResults(durationResults, "PowerMeasurementDuration", ktt::OutputFormat::JSON);
    const ktt::DurationObjective durationObjective;
    const RunVerdict durationVerdict = MakeVerdict("Duration", durationResults, durationObjective);
    PrintVerdict(durationVerdict);

    CooldownToIdle(tuner, kernel, idleTemp, idleHasTemp, cooldownEnabled, cooldownMargin, cooldownTimeout);

    // 2) Balanced 0.5 perf / 0.5 energy.
    const std::vector<ktt::KernelResult> balancedResults = runOptimization("Balanced 0.5/0.5 objective", 0.5, 0.5);
    PrintResults("Balanced 0.5/0.5 objective", balancedResults);
    tuner.SaveResults(balancedResults, "PowerMeasurementBalanced", ktt::OutputFormat::JSON);
    const ktt::WeightedEnergyPerformanceObjective balancedObjective(0.5, 0.5, referenceDuration, referenceEnergy);
    const RunVerdict balancedVerdict = MakeVerdict("Balanced 0.5/0.5", balancedResults, balancedObjective);
    PrintVerdict(balancedVerdict);

    CooldownToIdle(tuner, kernel, idleTemp, idleHasTemp, cooldownEnabled, cooldownMargin, cooldownTimeout);

    // 3) Energy-only 0.0 perf / 1.0 energy.
    const std::vector<ktt::KernelResult> energyResults = runOptimization("Energy-only objective", 0.0, 1.0);
    PrintResults("Energy-only objective", energyResults);
    tuner.SaveResults(energyResults, "PowerMeasurementEnergyOnly", ktt::OutputFormat::JSON);
    const ktt::WeightedEnergyPerformanceObjective energyObjective(0.0, 1.0, referenceDuration, referenceEnergy);
    const RunVerdict energyVerdict = MakeVerdict("Energy-only", energyResults, energyObjective);
    PrintVerdict(energyVerdict);

    std::cout << "--- Final comparison: best configuration per user objective ---" << std::endl;
    PrintVerdict(durationVerdict);
    PrintVerdict(balancedVerdict);
    PrintVerdict(energyVerdict);

    const auto wallSeconds =
        std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - wallStart).count();
    std::cout << "Tutorial wall time: " << wallSeconds << " s." << std::endl;

    return 0;
}
