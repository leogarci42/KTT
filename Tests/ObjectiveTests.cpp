#include <catch.hpp>

#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <Api/KttException.h>
#include <Api/Objective/ObjectiveFactory.h>
#include <Api/Objective/ObjectiveType.h>
#include <Api/Objective/Pareto.h>
#include <Api/Objective/TuningObjective.h>
#include <Api/Output/ComputationResult.h>
#include <Api/Output/KernelResult.h>
#include <Api/Configuration/DimensionVector.h>
#include <Api/Configuration/KernelConfiguration.h>
#include <Api/Searcher/DeterministicSearcher.h>
#include <Api/Searcher/McmcSearcher.h>
#include <Kernel/Kernel.h>
#include <Kernel/KernelManager.h>
#include <Kernel/KernelParameter.h>
#include <KernelArgument/KernelArgumentManager.h>
#include <Output/JsonConverters.h>
#include <Tuner.h>
#include <TunerCore.h>
#include <TuningRunner/ConfigurationData.h>

namespace
{

// Builds a valid kernel result with the given total duration (ns) and energy (J)
// carried directly as energy data, mimicking an NVML-backed measurement.
ktt::KernelResult MakeResultWithEnergy(const ktt::Nanoseconds duration, const double energyJoules)
{
    ktt::ComputationResult computation("vectorAddition");
    computation.SetDurationData(duration, 0, 0);
    computation.SetSizeData(ktt::DimensionVector(1024), ktt::DimensionVector(32));
    computation.SetEnergyConsumption(energyJoules);

    ktt::KernelConfiguration configuration;
    return ktt::KernelResult("kernel", configuration, {computation}, "timestamp");
}

// Builds a valid kernel result with power-only data (mW). Energy is derived as
// power * duration, mimicking a Sysman-style power sampling measurement.
ktt::KernelResult MakeResultWithPower(const ktt::Nanoseconds duration, const uint32_t powerMilliwatts)
{
    ktt::ComputationResult computation("vectorAddition");
    computation.SetDurationData(duration, 0, 0);
    computation.SetSizeData(ktt::DimensionVector(1024), ktt::DimensionVector(32));
    computation.SetPowerUsage(powerMilliwatts);

    ktt::KernelConfiguration configuration;
    return ktt::KernelResult("kernel", configuration, {computation}, "timestamp");
}

// Owns a kernel with a single tuning parameter "p" taking values 0 and 1,
// so results can be tied to explored configurations without any device.
// A real definition is required: Kernel rejects definition-less kernels.
struct SingleParameterKernelFixture
{
    ktt::KernelArgumentManager argumentManager;
    ktt::KernelManager manager;
    ktt::KernelDefinitionId definition;
    ktt::KernelId kernelId;

    SingleParameterKernelFixture() :
        manager(argumentManager)
    {
        definition = manager.AddKernelDefinition("vectorAddition", "kernel source",
            ktt::DimensionVector(1024), ktt::DimensionVector(32));
        kernelId = manager.CreateKernel("kernel", {definition});
        manager.AddParameter(kernelId, "p",
            std::vector<ktt::ParameterValue>{uint64_t(0), uint64_t(1)}, "", false);
    }

    const ktt::Kernel& GetKernel() const
    {
        return manager.GetKernel(kernelId);
    }
};

ktt::KernelConfiguration ConfigFor(const uint64_t value)
{
    return ktt::KernelConfiguration(
        {ktt::ParameterPair("p", ktt::ParameterValue(value))});
}

// Builds a valid kernel result tied to parameter value, with the given total
// duration (ns) and energy (J).
ktt::KernelResult MakeConfiguredResult(const uint64_t value, const ktt::Nanoseconds duration, const double energyJoules)
{
    ktt::ComputationResult computation("vectorAddition");
    computation.SetDurationData(duration, 0, 0);
    computation.SetSizeData(ktt::DimensionVector(1024), ktt::DimensionVector(32));
    computation.SetEnergyConsumption(energyJoules);

    return ktt::KernelResult("kernel", ConfigFor(value), {computation}, "timestamp");
}

} // namespace

TEST_CASE("Weighted energy-performance objective validates its inputs", "[Objective]")
{
    SECTION("Negative or zero-sum weights are rejected")
    {
        REQUIRE_THROWS_AS(ktt::WeightedEnergyPerformanceObjective(-0.5, 0.5, 1000.0, 1.0), ktt::KttException);
        REQUIRE_THROWS_AS(ktt::WeightedEnergyPerformanceObjective(0.0, 0.0, 1000.0, 1.0), ktt::KttException);
    }

    SECTION("Non-positive references are rejected")
    {
        REQUIRE_THROWS_AS(ktt::WeightedEnergyPerformanceObjective(0.5, 0.5, 0.0, 1.0), ktt::KttException);
        REQUIRE_THROWS_AS(ktt::WeightedEnergyPerformanceObjective(0.5, 0.5, 1000.0, -1.0), ktt::KttException);
    }

    SECTION("Weights are normalized to sum to one")
    {
        ktt::WeightedEnergyPerformanceObjective objective(1.0, 3.0, 1000.0, 1.0);
        REQUIRE(objective.GetPerformanceWeight() == Approx(0.25));
        REQUIRE(objective.GetEnergyWeight() == Approx(0.75));
    }
}

TEST_CASE("Weighted energy-performance objective scores results", "[Objective]")
{
    // Reference: 1000 ns, 2.0 J. Result under test: 500 ns, 1.0 J.
    // Expected score with 0.5/0.5 weights: 0.5 * 0.5 + 0.5 * 0.5 = 0.5.
    ktt::WeightedEnergyPerformanceObjective objective(0.5, 0.5, 1000.0, 2.0);
    const auto result = MakeResultWithEnergy(500, 1.0);

    SECTION("Score combines normalized duration and energy")
    {
        REQUIRE(objective.CanEvaluate(result));
        REQUIRE(objective.Evaluate(result) == Approx(0.5));
        REQUIRE(objective.GetName() == "WeightedEnergyPerformance");
    }

    SECTION("Metadata carries weights and references")
    {
        const auto metadata = objective.CreateMetadata(0.5);
        REQUIRE(metadata.name == "WeightedEnergyPerformance");
        REQUIRE(metadata.score == Approx(0.5));
        REQUIRE(metadata.performanceWeight.value() == Approx(0.5));
        REQUIRE(metadata.energyWeight.value() == Approx(0.5));
        REQUIRE(metadata.referenceDuration.value() == Approx(1000.0));
        REQUIRE(metadata.referenceEnergy.value() == Approx(2.0));
    }

    SECTION("Results without energy or power data cannot be evaluated")
    {
        ktt::ComputationResult bare("vectorAddition");
        bare.SetDurationData(500, 0, 0);

        ktt::KernelConfiguration configuration;
        const ktt::KernelResult bareResult("kernel", configuration, {bare}, "timestamp");

        REQUIRE(!objective.CanEvaluate(bareResult));
        REQUIRE_THROWS_AS(objective.Evaluate(bareResult), ktt::KttException);
    }

    SECTION("Power-only results are evaluated through derived energy")
    {
        // 1 W over 1 s yields 1 J: 1000 mW over 1e9 ns.
        const auto powerResult = MakeResultWithPower(1'000'000'000, 1000);
        REQUIRE(objective.CanEvaluate(powerResult));

        ktt::WeightedEnergyPerformanceObjective unitObjective(0.0, 1.0, 1.0, 1.0);
        REQUIRE(unitObjective.Evaluate(powerResult) == Approx(1.0));
    }
}

namespace
{

// Records the objective value forwarded by the 1-arg searcher overload.
class ObjectiveRecordingSearcher : public ktt::McmcSearcher
{
public:
    using ktt::McmcSearcher::CalculateNextConfiguration;
    mutable double seenObjectiveValue = 0.0;

    bool CalculateNextConfiguration(const ktt::KernelResult& previousResult, double objectiveValue) override
    {
        seenObjectiveValue = objectiveValue;
        return false;
    }
};

} // namespace

TEST_CASE("Single-argument searcher fallback scores invalid results as infinity", "[Objective]")
{
    ObjectiveRecordingSearcher searcher;

    SECTION("Invalid result forwards infinity, matching the 2-arg contract")
    {
        const ktt::KernelResult invalid;
        REQUIRE(!invalid.IsValid());

        searcher.CalculateNextConfiguration(invalid);
        REQUIRE(searcher.seenObjectiveValue == std::numeric_limits<double>::infinity());
    }

    SECTION("Valid result forwards its total duration")
    {
        const auto result = MakeResultWithEnergy(1234, 1.0);
        REQUIRE(result.IsValid());

        searcher.CalculateNextConfiguration(result);
        REQUIRE(searcher.seenObjectiveValue == Approx(1234.0));
    }
}

TEST_CASE("Duration objective and objective factory", "[Objective]")
{
    SECTION("Duration objective evaluates to total duration")
    {
        ktt::DurationObjective objective;
        const auto result = MakeResultWithEnergy(1234, 1.0);

        REQUIRE(objective.CanEvaluate(result));
        REQUIRE(objective.Evaluate(result) == Approx(1234.0));
        REQUIRE(objective.GetName() == "Duration");
    }

    SECTION("Factory creates both supported objective types")
    {
        ktt::ObjectiveSpec durationSpec;
        durationSpec.type = ktt::ObjectiveType::Duration;
        REQUIRE(CreateObjective(durationSpec)->GetName() == "Duration");

        ktt::ObjectiveSpec weightedSpec;
        weightedSpec.type = ktt::ObjectiveType::WeightedEnergyPerformance;
        weightedSpec.performanceWeight = 0.5;
        weightedSpec.energyWeight = 0.5;
        weightedSpec.referenceDuration = 1000.0;
        weightedSpec.referenceEnergy = 1.0;
        REQUIRE(CreateObjective(weightedSpec)->GetName() == "WeightedEnergyPerformance");
    }
}

TEST_CASE("Endpoint weights rank like their pure metric", "[Objective]")
{
    // Slower but cooler versus faster but hotter.
    const auto cool = MakeResultWithEnergy(800, 0.5);
    const auto fast = MakeResultWithEnergy(500, 2.0);

    SECTION("Performance-only weights match duration ranking")
    {
        ktt::WeightedEnergyPerformanceObjective performanceOnly(1.0, 0.0, 1000.0, 1.0);
        ktt::DurationObjective duration;

        REQUIRE(performanceOnly.Evaluate(fast) < performanceOnly.Evaluate(cool));
        REQUIRE(duration.Evaluate(fast) < duration.Evaluate(cool));
    }

    SECTION("Energy-only weights select the lowest-energy configuration")
    {
        ktt::WeightedEnergyPerformanceObjective energyOnly(0.0, 1.0, 1000.0, 1.0);

        REQUIRE(energyOnly.Evaluate(cool) < energyOnly.Evaluate(fast));
    }
}

TEST_CASE("Best-configuration selection through ConfigurationData", "[Objective]")
{
    SECTION("Duration objective selects the fastest configuration")
    {
        ktt::DeterministicSearcher searcher;
        SingleParameterKernelFixture fixture;
        const ktt::Kernel& kernel = fixture.GetKernel();
        ktt::DurationObjective objective;
        ktt::ConfigurationData data(searcher, kernel, objective);

        auto slow = MakeConfiguredResult(0, 800, 0.5);
        auto fast = MakeConfiguredResult(1, 500, 2.0);
        data.CalculateNextConfiguration(slow);
        data.CalculateNextConfiguration(fast);

        REQUIRE(data.HasBestConfiguration());
        REQUIRE(data.GetBestConfiguration().GetString() == ConfigFor(1).GetString());
        REQUIRE(data.GetBestObjectiveValue() == Approx(500.0));
    }

    SECTION("Energy-only objective selects the coolest configuration")
    {
        ktt::DeterministicSearcher searcher;
        SingleParameterKernelFixture fixture;
        const ktt::Kernel& kernel = fixture.GetKernel();
        ktt::WeightedEnergyPerformanceObjective objective(0.0, 1.0, 1000.0, 1.0);
        ktt::ConfigurationData data(searcher, kernel, objective);

        auto slow = MakeConfiguredResult(0, 800, 0.5);
        auto fast = MakeConfiguredResult(1, 500, 2.0);
        data.CalculateNextConfiguration(slow);
        data.CalculateNextConfiguration(fast);

        REQUIRE(data.HasBestConfiguration());
        REQUIRE(data.GetBestConfiguration().GetString() == ConfigFor(0).GetString());
    }

    SECTION("Invalid results never become best")
    {
        ktt::DeterministicSearcher searcher;
        SingleParameterKernelFixture fixture;
        const ktt::Kernel& kernel = fixture.GetKernel();
        ktt::DurationObjective objective;
        ktt::ConfigurationData data(searcher, kernel, objective);

        auto broken = MakeConfiguredResult(0, 100, 0.1);
        broken.SetStatus(ktt::ResultStatus::ComputationFailed);
        data.CalculateNextConfiguration(broken);

        REQUIRE(!data.HasBestConfiguration());

        auto valid = MakeConfiguredResult(1, 500, 2.0);
        data.CalculateNextConfiguration(valid);

        REQUIRE(data.HasBestConfiguration());
        REQUIRE(data.GetBestConfiguration().GetString() == ConfigFor(1).GetString());
    }

    SECTION("Ties keep the first best configuration")
    {
        ktt::DeterministicSearcher searcher;
        SingleParameterKernelFixture fixture;
        const ktt::Kernel& kernel = fixture.GetKernel();
        ktt::DurationObjective objective;
        ktt::ConfigurationData data(searcher, kernel, objective);

        auto first = MakeConfiguredResult(0, 500, 1.0);
        auto second = MakeConfiguredResult(1, 500, 1.0);
        data.CalculateNextConfiguration(first);
        data.CalculateNextConfiguration(second);

        REQUIRE(data.HasBestConfiguration());
        REQUIRE(data.GetBestConfiguration().GetString() == ConfigFor(0).GetString());
    }

    SECTION("Missing energy data forwards infinity instead of aborting tuning")
    {
        ktt::DeterministicSearcher searcher;
        SingleParameterKernelFixture fixture;
        const ktt::Kernel& kernel = fixture.GetKernel();
        ktt::WeightedEnergyPerformanceObjective objective(0.5, 0.5, 1000.0, 1.0);
        ktt::ConfigurationData data(searcher, kernel, objective);

        ktt::ComputationResult bare("vectorAddition");
        bare.SetDurationData(500, 0, 0);
        ktt::KernelResult noEnergy("kernel", ConfigFor(0), {bare}, "timestamp");

        // Hybrid handling: no throw, no best yet, search continues with inf penalty.
        bool continued = false;
        REQUIRE_NOTHROW(continued = data.CalculateNextConfiguration(noEnergy));
        REQUIRE(!data.HasBestConfiguration());
        REQUIRE(!noEnergy.HasObjectiveMetadata());

        // Direct objective use stays fail-closed.
        REQUIRE(!objective.CanEvaluate(noEnergy));
        REQUIRE_THROWS_AS(objective.Evaluate(noEnergy), ktt::KttException);

        // A later measurable result still becomes best; suppress unused-result warning.
        (void)continued;
        auto valid = MakeConfiguredResult(1, 500, 2.0);
        REQUIRE_NOTHROW(data.CalculateNextConfiguration(valid));
        REQUIRE(data.HasBestConfiguration());
        REQUIRE(data.GetBestConfiguration().GetString() == ConfigFor(1).GetString());
    }

    SECTION("Zero-weighted references are not required")
    {
        REQUIRE_NOTHROW(ktt::WeightedEnergyPerformanceObjective(1.0, 0.0, 1000.0, -5.0));
        REQUIRE_NOTHROW(ktt::WeightedEnergyPerformanceObjective(0.0, 1.0, -5.0, 1.0));

        ktt::WeightedEnergyPerformanceObjective performanceOnly(1.0, 0.0, 1000.0, -1.0);
        const auto result = MakeResultWithEnergy(500, 1.0);
        REQUIRE(performanceOnly.CanEvaluate(result));
        REQUIRE(performanceOnly.Evaluate(result) == Approx(0.5));
    }
}

TEST_CASE("Objective-aware best-result selection", "[Objective]")
{
    const auto cool = MakeResultWithEnergy(800, 0.5);
    const auto fast = MakeResultWithEnergy(500, 2.0);
    const std::vector<ktt::KernelResult> results{cool, fast};

    SECTION("Duration ranking selects the fastest result")
    {
        ktt::DurationObjective duration;
        const auto best = ktt::TunerCore::SelectBestResult(results, duration);
        REQUIRE(best.GetTotalDuration() == fast.GetTotalDuration());
    }

    SECTION("Energy-only ranking flips the winner")
    {
        ktt::WeightedEnergyPerformanceObjective energyOnly(0.0, 1.0, 1000.0, 1.0);
        const auto best = ktt::TunerCore::SelectBestResult(results, energyOnly);
        REQUIRE(best.GetTotalDuration() == cool.GetTotalDuration());
    }

    SECTION("Stored metadata is reused to avoid re-evaluation drift")
    {
        ktt::WeightedEnergyPerformanceObjective objective(0.5, 0.5, 1000.0, 2.0);
        ktt::KernelResult scored = fast;
        scored.SetObjectiveMetadata(objective.CreateMetadata(0.123));
        const std::vector<ktt::KernelResult> scoredResults{scored, cool};

        const auto best = ktt::TunerCore::SelectBestResult(scoredResults, objective);
        REQUIRE(best.GetObjectiveMetadata().score == Approx(0.123));
    }

    SECTION("Empty or unevaluable input throws")
    {
        ktt::DurationObjective duration;
        const std::vector<ktt::KernelResult> empty;
        REQUIRE_THROWS_AS(ktt::TunerCore::SelectBestResult(empty, duration), ktt::KttException);

        ktt::ComputationResult bare("vectorAddition");
        bare.SetDurationData(500, 0, 0);
        const ktt::KernelResult noEnergy("kernel", ktt::KernelConfiguration(), {bare}, "timestamp");
        ktt::WeightedEnergyPerformanceObjective energy(0.5, 0.5, 1000.0, 1.0);
        REQUIRE_THROWS_AS(ktt::TunerCore::SelectBestResult({noEnergy}, energy), ktt::KttException);
    }
}

TEST_CASE("Pareto frontier extraction", "[Objective][Pareto]")
{
    auto makeComputation = [](const ktt::Nanoseconds duration, const double energy)
    {
        ktt::ComputationResult computation("vectorAddition");
        computation.SetDurationData(duration, 0, 0);
        computation.SetSizeData(ktt::DimensionVector(1024), ktt::DimensionVector(32));
        computation.SetEnergyConsumption(energy);
        return computation;
    };

    SECTION("Dominance is strict and irreflexive")
    {
        REQUIRE(ktt::ParetoDominates(500.0, 1.0, 800.0, 2.0));
        REQUIRE_FALSE(ktt::ParetoDominates(500.0, 1.0, 500.0, 1.0));
        REQUIRE_FALSE(ktt::ParetoDominates(800.0, 0.5, 500.0, 2.0));
        REQUIRE_FALSE(ktt::ParetoDominates(500.0, 2.0, 800.0, 0.5));
    }

    SECTION("Non-dominated set keeps concave points scalarization would drop")
    {
        const std::vector<ktt::ComputationResult> inputs{
            makeComputation(500, 2.0),
            makeComputation(800, 0.5),
            makeComputation(600, 1.0),
            makeComputation(900, 0.6),
            makeComputation(500, 2.5),
        };

        const auto frontier = ktt::ExtractParetoFrontier(inputs);
        REQUIRE(frontier.size() == 3);
        // Sorted ascending by duration: 500/2.0, 600/1.0, 800/0.5.
        REQUIRE(frontier[0].energy == Approx(2.0));
        REQUIRE(frontier[1].energy == Approx(1.0));
        REQUIRE(frontier[2].energy == Approx(0.5));
        REQUIRE(frontier[0].index == 0);
        REQUIRE(frontier[1].index == 2);
        REQUIRE(frontier[2].index == 1);
    }

    SECTION("Missing or non-finite data is excluded")
    {
        ktt::ComputationResult bare("vectorAddition");
        bare.SetDurationData(100, 0, 0);

        const std::vector<ktt::ComputationResult> inputs{bare, makeComputation(500, 1.0)};
        const auto frontier = ktt::ExtractParetoFrontier(inputs);
        REQUIRE(frontier.size() == 1);
        REQUIRE(frontier.front().index == 1);

        REQUIRE(ktt::ExtractParetoFrontier({}).empty());
    }

    SECTION("Kernel-result overload agrees with computation overload")
    {
        const auto cool = MakeResultWithEnergy(800, 0.5);
        const auto fast = MakeResultWithEnergy(500, 2.0);
        const auto mid = MakeResultWithEnergy(600, 1.0);
        const std::vector<ktt::KernelResult> results{cool, fast, mid};

        const auto frontier = ktt::ExtractParetoFrontierFromKernelResults(results);
        REQUIRE(frontier.size() == 3);
        REQUIRE(frontier[0].energy == Approx(2.0));
        REQUIRE(frontier[2].energy == Approx(0.5));
    }
}

TEST_CASE("Objective metadata survives JSON round trip", "[Objective]")
{
    ktt::WeightedEnergyPerformanceObjective objective(0.5, 0.5, 1000.0, 2.0);
    ktt::ComputationResult computation("vectorAddition");
    computation.SetDurationData(500, 0, 0);
    computation.SetSizeData(ktt::DimensionVector(1024), ktt::DimensionVector(32));
    computation.SetEnergyConsumption(1.0);
    computation.SetPowerUsage(2000);
    ktt::KernelResult result("kernel", ktt::KernelConfiguration(), {computation}, "timestamp");
    result.SetObjectiveMetadata(objective.CreateMetadata(objective.Evaluate(result)));

    SECTION("Energy, power and metadata are preserved")
    {
        const nlohmann::json serialized = result;
        const ktt::KernelResult restored = serialized.get<ktt::KernelResult>();

        REQUIRE(restored.IsValid());
        REQUIRE(restored.GetTotalDuration() == Approx(result.GetTotalDuration()));
        REQUIRE(restored.GetResults().front().GetEnergyConsumption() == Approx(1.0));
        REQUIRE(restored.GetResults().front().GetPowerUsage() == 2000);
        REQUIRE(restored.HasObjectiveMetadata());
        REQUIRE(restored.GetObjectiveMetadata().name == "WeightedEnergyPerformance");
        REQUIRE(restored.GetObjectiveMetadata().score == Approx(0.5));
        REQUIRE(restored.GetObjectiveMetadata().performanceWeight.value() == Approx(0.5));
        REQUIRE(restored.GetObjectiveMetadata().energyWeight.value() == Approx(0.5));
        REQUIRE(restored.GetObjectiveMetadata().referenceDuration.value() == Approx(1000.0));
        REQUIRE(restored.GetObjectiveMetadata().referenceEnergy.value() == Approx(2.0));
    }

    SECTION("Legacy files without Objective metadata still load")
    {
        nlohmann::json serialized = result;
        serialized.erase("Objective");
        const ktt::KernelResult restored = serialized.get<ktt::KernelResult>();

        REQUIRE(restored.IsValid());
        REQUIRE(!restored.HasObjectiveMetadata());
        REQUIRE(restored.GetResults().front().GetEnergyConsumption() == Approx(1.0));
    }
}

#ifdef KTT_API_CUDA
TEST_CASE("Energy objective end-to-end on CUDA device", "[Objective]")
{
    // GPU-gated: self-skip cleanly when no CUDA device or driver is present.
    std::unique_ptr<ktt::Tuner> tuner;

    try
    {
        tuner = std::make_unique<ktt::Tuner>(0, 0, ktt::ComputeApi::CUDA);
    }
    catch (const ktt::KttException& exception)
    {
        WARN("Skipping CUDA objective test, no usable CUDA device: " + std::string(exception.what()));
        return;
    }

    const std::string source =
        "__global__ void vectorAddition(const float* a, const float* b, float* result, const float scalar)\n"
        "{\n"
        "    const int index = blockIdx.x * blockDim.x + threadIdx.x;\n"
        "    result[index] = a[index] + b[index] + scalar;\n"
        "}\n";

    const size_t numberOfElements = 1024;
    std::vector<float> a(numberOfElements, 1.0f);
    std::vector<float> b(numberOfElements, 2.0f);
    std::vector<float> result(numberOfElements, 0.0f);
    const float scalarValue = 3.0f;

    const ktt::KernelDefinitionId definition = tuner->AddKernelDefinition("vectorAddition", source,
        ktt::DimensionVector(numberOfElements), ktt::DimensionVector(32));
    const ktt::ArgumentId aId = tuner->AddArgumentVector(a, ktt::ArgumentAccessType::ReadOnly);
    const ktt::ArgumentId bId = tuner->AddArgumentVector(b, ktt::ArgumentAccessType::ReadOnly);
    const ktt::ArgumentId resultId = tuner->AddArgumentVector(result, ktt::ArgumentAccessType::WriteOnly);
    const ktt::ArgumentId scalarId = tuner->AddArgumentScalar(scalarValue);
    tuner->SetArguments(definition, {aId, bId, resultId, scalarId});

    const ktt::KernelId kernel = tuner->CreateSimpleKernel("Addition", definition);

    // At least one tuning parameter is required, otherwise no configurations
    // are generated and Tune() returns an empty result set.
    tuner->AddParameter(kernel, "BLOCK_SIZE", std::vector<uint64_t>{32, 64});

    tuner->SetTuningObjective(kernel,
        std::make_unique<ktt::WeightedEnergyPerformanceObjective>(0.5, 0.5, 1'000'000.0, 0.01));

    const std::vector<ktt::KernelResult> results = tuner->Tune(kernel);

    REQUIRE(!results.empty());
    REQUIRE(results.front().IsValid());

    // Energy data is only present when the power manager initialized (NVML on
    // NVIDIA builds with --power-usage). The objective must accept the result
    // exactly when energy data is available.
    const bool hasEnergy = !results.front().GetResults().empty()
        && (results.front().GetResults().front().HasEnergyData()
            || results.front().GetResults().front().HasPowerData());

    ktt::WeightedEnergyPerformanceObjective objective(0.5, 0.5, 1'000'000.0, 0.01);
    REQUIRE(objective.CanEvaluate(results.front()) == hasEnergy);
}
#endif // KTT_API_CUDA
