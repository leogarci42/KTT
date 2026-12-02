#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <system_error>
#include <unordered_map>
#include <vector>

#include <Ktt.h>

#if defined(_MSC_VER)
const std::string kernelPrefix = "";
#else
const std::string kernelPrefix = "../";
#endif

#if KTT_CUDA_EXAMPLE
    const std::string defaultKernelFile = kernelPrefix + "../Examples/Nbody/Nbody.cu";
    const std::string defaultReferenceKernelFile = kernelPrefix + "../Examples/Nbody/NbodyReference.cu";
    const auto computeApi = ktt::ComputeApi::CUDA;
#elif KTT_OPENCL_EXAMPLE
    const std::string defaultKernelFile = kernelPrefix + "../Examples/Nbody/Nbody.cl";
    const std::string defaultReferenceKernelFile = kernelPrefix + "../Examples/Nbody/NbodyReference.cl";
    const auto computeApi = ktt::ComputeApi::OpenCL;
#endif

// Toggle rapid test (e.g., disable output validation).
const bool rapidTest = false;

// Toggle kernel profiling.
const bool useProfiling = false;

// Add denser values to tuning parameters (useDenseParameters = true).
const bool useDenseParameters = false;

// Add wider ranges of tuning parameters (useWideParameters  = true).
const bool useWideParameters = false;

// Toggle robust power measurement with iterative execution for stable timing.
const bool useRobustPowerMeasurement = true;

// Toggle weighted energy-performance objective (0.5/0.5 trade-off).
const bool useEnergyObjective = true;
const double energyObjectivePerformanceWeight = 0.5;
const double energyObjectiveEnergyWeight = 0.5;

// Checkpoint file (without extension, KTT appends ".json") holding every
// evaluated configuration. Written atomically after each newly executed
// kernel, so a crash loses nothing; read back on startup to skip work.
const std::string checkpointPath = "nbody_results";

// Tester-side resume searcher: subclasses the deterministic searcher (KTT's
// default, run-stable order) and replays previously checkpointed results
// instead of re-executing their kernels. Skipped configurations still flow
// through the searcher logic, keeping its state and best tracking consistent.
// Subclassing (rather than wrapping) is required: the core initializes the
// searcher object itself, and the index machinery lives in non-virtual base
// methods bound to that object, so a wrapper's inner searcher would never be
// initialized and would crash on first use. Requires deterministic
// exploration order; switching searchers needs a fresh checkpoint file.
// Core KTT code is untouched.
class CheckpointResumeSearcher : public ktt::DeterministicSearcher
{
public:
    // evaluated: configuration string -> result loaded from a previous run.
    // onFreshResult: called with every newly EXECUTED result (checkpointing).
    CheckpointResumeSearcher(std::unordered_map<std::string, ktt::KernelResult> evaluated,
        std::function<void(const ktt::KernelResult&)> onFreshResult) :
        m_Evaluated(std::move(evaluated)),
        m_OnFreshResult(std::move(onFreshResult))
    {}

    bool CalculateNextConfiguration(const ktt::KernelResult& previousResult) override
    {
        return Advance(previousResult);
    }

    bool CalculateNextConfiguration(const ktt::KernelResult& previousResult, double) override
    {
        // The deterministic searcher ignores objective values; replayed
        // results keep its state consistent instead.
        return Advance(previousResult);
    }

private:
    bool Advance(const ktt::KernelResult& previousResult)
    {
        m_OnFreshResult(previousResult);

        bool hasNext = ktt::DeterministicSearcher::CalculateNextConfiguration(previousResult);
        while (hasNext)
        {
            std::string config;

            try
            {
                config = GetCurrentConfiguration().GetString();
            }
            catch (const ktt::KttException&)
            {
                return false; // walked past the configuration space
            }

            const auto it = m_Evaluated.find(config);

            if (it == m_Evaluated.end())
            {
                return true; // unexplored: the core will execute this kernel
            }

            // Already measured in a previous run: replay without execution.
            hasNext = ktt::DeterministicSearcher::CalculateNextConfiguration(it->second);
        }

        return false; // configuration space exhausted
    }

    std::unordered_map<std::string, ktt::KernelResult> m_Evaluated;
    std::function<void(const ktt::KernelResult&)> m_OnFreshResult;
};

int main(int argc, char** argv)
{
    ktt::PlatformIndex platformIndex = 0;
    ktt::DeviceIndex deviceIndex = 0;
    std::string kernelFile = defaultKernelFile;
    std::string referenceKernelFile = defaultReferenceKernelFile;

    if (argc >= 2)
    {
        platformIndex = std::stoul(std::string(argv[1]));
        if (argc >= 3)
        {
            deviceIndex = std::stoul(std::string(argv[2]));

            if (argc >= 4)
            {
                kernelFile = std::string(argv[3]);

                if (argc >= 5)
                {
                    referenceKernelFile = std::string(argv[4]);
                }
            }
        }
    }
    // Declare and initialize data
    int numberOfBodies = 128 * 1024;

    if constexpr (useProfiling)
    {
        numberOfBodies /= 8;
    }

    // Total NDRange size matches number of grid points
    const ktt::DimensionVector ndRangeDimensions(numberOfBodies, 1);
    const ktt::DimensionVector workGroupDimensions(1, 1);
    const ktt::DimensionVector referenceWorkGroupDimensions(64);

    const float timeDelta = 0.001f;
    const float damping = 0.5f;
    const float softeningSqr = 0.1f * 0.1f;
    std::vector<float> oldBodyInfo(4 * numberOfBodies);
    std::vector<float> oldPosX(numberOfBodies);
    std::vector<float> oldPosY(numberOfBodies);
    std::vector<float> oldPosZ(numberOfBodies);
    std::vector<float> bodyMass(numberOfBodies);

    std::vector<float> newBodyInfo(4 * numberOfBodies, 0.f);

    std::vector<float> oldBodyVel(4 * numberOfBodies);
    std::vector<float> newBodyVel(4 * numberOfBodies);
    std::vector<float> oldVelX(numberOfBodies);
    std::vector<float> oldVelY(numberOfBodies);
    std::vector<float> oldVelZ(numberOfBodies);

    // Initialize data
    std::random_device device;
    std::default_random_engine engine(device());
    std::uniform_real_distribution<float> distribution(0.0f, 20.0f);

    for (int i = 0; i < numberOfBodies; ++i)
    {
        oldPosX[i] = distribution(engine);
        oldPosY[i] = distribution(engine);
        oldPosZ[i] = distribution(engine);
        bodyMass[i] = distribution(engine);

        oldVelX[i] = distribution(engine);
        oldVelY[i] = distribution(engine);
        oldVelZ[i] = distribution(engine);

        oldBodyInfo[4 * i] = oldPosX[i];
        oldBodyInfo[4 * i + 1] = oldPosY[i];
        oldBodyInfo[4 * i + 2] = oldPosZ[i];
        oldBodyInfo[4 * i + 3] = bodyMass[i];

        oldBodyVel[4 * i] = oldVelX[i];
        oldBodyVel[4 * i + 1] = oldVelY[i];
        oldBodyVel[4 * i + 2] = oldVelZ[i];
        oldBodyVel[4 * i + 3] = 0.0f;
    }

    ktt::Tuner tuner(platformIndex, deviceIndex, computeApi);
    tuner.SetGlobalSizeType(ktt::GlobalSizeType::OpenCL);
    tuner.SetTimeUnit(ktt::TimeUnit::Microseconds);

    if constexpr (computeApi == ktt::ComputeApi::OpenCL)
    {
        tuner.SetCompilerOptions("-cl-fast-relaxed-math");
    }
    else
    {
        tuner.SetCompilerOptions("-use_fast_math");
    }

    if constexpr (useProfiling)
    {
        printf("Executing with profiling switched ON.\n");
        tuner.SetProfiling(true);
    }

    // Add two kernels to tuner, one of the kernels acts as reference kernel
    const ktt::KernelDefinitionId definition = tuner.AddKernelDefinitionFromFile("nbody_kernel", kernelFile, ndRangeDimensions, workGroupDimensions);
    const ktt::KernelDefinitionId referenceDefinition = tuner.AddKernelDefinitionFromFile("nbody_kernel_reference", referenceKernelFile, ndRangeDimensions,
        referenceWorkGroupDimensions);

    const ktt::KernelId kernel = tuner.CreateSimpleKernel("Nbody", definition);
    const ktt::KernelId referenceKernel = tuner.CreateSimpleKernel("NbodyReference", referenceDefinition);

    // Multiply work-group size in dimensions x and y by two parameters that follow (effectively setting work-group size to parameters' values)
    if constexpr (!useDenseParameters && !useWideParameters)
    {
        tuner.AddParameter(kernel, "WORK_GROUP_SIZE_X", std::vector<uint64_t>{16, 32, 64, 128, 256, 512});
    }
    else if constexpr (!useWideParameters)
    {
        tuner.AddParameter(kernel, "WORK_GROUP_SIZE_X", std::vector<uint64_t>{64, 80, 96, 112, 128,160, 192, 224, 256, 320, 384, 448, 512});
    }
    else
    {
        tuner.AddParameter(kernel, "WORK_GROUP_SIZE_X", std::vector<uint64_t>{32, 64, 80, 96, 112, 128,160, 192, 224, 256, 320, 384, 448,
            512, 640, 768, 894, 1024});
    }

    tuner.AddThreadModifier(kernel, {definition}, ktt::ModifierType::Local, ktt::ModifierDimension::X, "WORK_GROUP_SIZE_X",
        ktt::ModifierAction::Multiply);

    tuner.AddParameter(kernel, "WORK_GROUP_SIZE_Y", std::vector<uint64_t>{1, 2, 4, 8, 16});
    tuner.AddThreadModifier(kernel, {definition}, ktt::ModifierType::Local, ktt::ModifierDimension::Y, "WORK_GROUP_SIZE_Y",
        ktt::ModifierAction::Multiply);
    tuner.AddThreadModifier(kernel, {definition}, ktt::ModifierType::Global, ktt::ModifierDimension::Y, "WORK_GROUP_SIZE_Y",
        ktt::ModifierAction::Multiply);

    if constexpr (!useWideParameters)
    {
        tuner.AddParameter(kernel, "OUTER_UNROLL_FACTOR", std::vector<uint64_t>{1, 2, 4, 8});
    }
    else
    {
        tuner.AddParameter(kernel, "OUTER_UNROLL_FACTOR", std::vector<uint64_t>{1, 2, 4, 8, 16, 32});
    }

    tuner.AddThreadModifier(kernel, {definition}, ktt::ModifierType::Global, ktt::ModifierDimension::X, "OUTER_UNROLL_FACTOR",
        ktt::ModifierAction::Divide);

    if constexpr (!useDenseParameters)
    {
        tuner.AddParameter(kernel, "INNER_UNROLL_FACTOR1", std::vector<uint64_t>{0, 1, 2, 4, 8, 16, 32});
        tuner.AddParameter(kernel, "INNER_UNROLL_FACTOR2", std::vector<uint64_t>{0, 1, 2, 4, 8, 16, 32});

    }
    else
    {
        tuner.AddParameter(kernel, "INNER_UNROLL_FACTOR1", std::vector<uint64_t>{0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32});
        tuner.AddParameter(kernel, "INNER_UNROLL_FACTOR2", std::vector<uint64_t>{0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32});
    }

    tuner.AddParameter(kernel, "USE_SOA", std::vector<uint64_t>{0, 1});
    tuner.AddParameter(kernel, "LOCAL_MEM", std::vector<uint64_t>{0, 1});

    if constexpr (computeApi == ktt::ComputeApi::OpenCL)
    {
        tuner.AddParameter(kernel, "USE_CONSTANT_MEMORY", std::vector<uint64_t>{0});
        tuner.AddParameter(kernel, "VECTOR_TYPE", std::vector<uint64_t>{1, 2, 4, 8, 16});
    }
    else
    {
        tuner.AddParameter(kernel, "USE_CONSTANT_MEMORY", std::vector<uint64_t>{0});
        tuner.AddParameter(kernel, "VECTOR_TYPE", std::vector<uint64_t>{1, 2, 4});
    }

    // Add all arguments utilized by kernels
    const ktt::ArgumentId oldBodyInfoId = tuner.AddArgumentVector(oldBodyInfo, ktt::ArgumentAccessType::ReadOnly);
    const ktt::ArgumentId oldPosXId = tuner.AddArgumentVector(oldPosX, ktt::ArgumentAccessType::ReadOnly);
    const ktt::ArgumentId oldPosYId = tuner.AddArgumentVector(oldPosY, ktt::ArgumentAccessType::ReadOnly);
    const ktt::ArgumentId oldPosZId = tuner.AddArgumentVector(oldPosZ, ktt::ArgumentAccessType::ReadOnly);
    const ktt::ArgumentId massId = tuner.AddArgumentVector(bodyMass, ktt::ArgumentAccessType::ReadOnly);
    const ktt::ArgumentId newBodyInfoId = tuner.AddArgumentVector(newBodyInfo, ktt::ArgumentAccessType::WriteOnly);

    const ktt::ArgumentId oldVelId = tuner.AddArgumentVector(oldBodyVel, ktt::ArgumentAccessType::ReadOnly);
    const ktt::ArgumentId oldVelXId = tuner.AddArgumentVector(oldVelX, ktt::ArgumentAccessType::ReadOnly);
    const ktt::ArgumentId oldVelYId = tuner.AddArgumentVector(oldVelY, ktt::ArgumentAccessType::ReadOnly);
    const ktt::ArgumentId oldVelZId = tuner.AddArgumentVector(oldVelZ, ktt::ArgumentAccessType::ReadOnly);
    const ktt::ArgumentId newBodyVelId = tuner.AddArgumentVector(newBodyVel, ktt::ArgumentAccessType::WriteOnly);

    const ktt::ArgumentId deltaTimeId = tuner.AddArgumentScalar(timeDelta);
    const ktt::ArgumentId dampingId = tuner.AddArgumentScalar(damping);
    const ktt::ArgumentId softeningSqrId = tuner.AddArgumentScalar(softeningSqr);
    const ktt::ArgumentId numberOfBodiesId = tuner.AddArgumentScalar(numberOfBodies);

    // Add conditions
    auto lteq = [](const std::vector<uint64_t>& vector) {return vector.at(0) <= vector.at(1);};
    tuner.AddConstraint(kernel, {"INNER_UNROLL_FACTOR2", "OUTER_UNROLL_FACTOR"}, lteq);
    auto lteq256 = [](const std::vector<uint64_t>& vector) {return vector.at(0) * vector.at(1) <= 256;};
    tuner.AddConstraint(kernel, {"INNER_UNROLL_FACTOR1", "INNER_UNROLL_FACTOR2"}, lteq256);
    auto vectorizedSoA = [](const std::vector<uint64_t>& vector) {return (vector.at(0) == 1 && vector.at(1) == 0) || (vector.at(1) == 1);};
    tuner.AddConstraint(kernel, std::vector<std::string>{"VECTOR_TYPE", "USE_SOA"}, vectorizedSoA);
    auto blockSize = [](const std::vector<uint64_t>& vector) {return (vector.at(0) * vector.at(1) >= 64) && (vector.at(0) * vector.at(1) <= 1024);};
    tuner.AddConstraint(kernel, std::vector<std::string>{"WORK_GROUP_SIZE_X", "WORK_GROUP_SIZE_Y"}, blockSize);

    // Set kernel arguments for both tuned kernel and reference kernel, order of arguments is important
    tuner.SetArguments(definition, std::vector<ktt::ArgumentId>{deltaTimeId,
        oldBodyInfoId, oldPosXId, oldPosYId, oldPosZId, massId, newBodyInfoId, // position
        oldVelId, oldVelXId, oldVelYId, oldVelZId, newBodyVelId, // velocity
        dampingId, softeningSqrId, numberOfBodiesId});
    tuner.SetArguments(referenceDefinition, std::vector<ktt::ArgumentId>{deltaTimeId, oldBodyInfoId, newBodyInfoId, oldVelId, newBodyVelId,
        dampingId, softeningSqrId});

    if constexpr (!rapidTest)
    {
        tuner.SetValidationMethod(ktt::ValidationMethod::SideBySideComparison, 0.001);
        tuner.SetReferenceKernel(newBodyVelId, referenceKernel, ktt::KernelConfiguration());
        tuner.SetReferenceKernel(newBodyInfoId, referenceKernel, ktt::KernelConfiguration());
    }

    // Configure robust measurement parameters if enabled (minimum 2000ms,
    // maximum 20000ms, 0.5% power stability tolerance).
    std::optional<ktt::PreciseMeasurementParameters> preciseParams;

    if constexpr (useRobustPowerMeasurement)
    {
        preciseParams = ktt::PreciseMeasurementParameters(2000, 20000, 0.005, ktt::DurationCalculationMethod::Minimum);
    }

    // Calibrate the weighted energy-performance objective (0.5/0.5) against a
    // single baseline run. Fail-soft: without a power backend the example
    // continues with plain duration tuning.
    if constexpr (useEnergyObjective)
    {
        const auto baseline = tuner.TuneIteration(kernel, std::vector<ktt::BufferOutputDescriptor>{}, false, preciseParams);
        tuner.ClearConfigurationData(kernel);

        bool baselineUsable = baseline.IsValid() && !baseline.GetResults().empty();

        double referenceEnergy = 0.0;

        if (baselineUsable)
        {
            for (const auto& computation : baseline.GetResults())
            {
                if (!computation.HasEnergyData() && !computation.HasPowerData())
                {
                    baselineUsable = false;
                    break;
                }

                referenceEnergy += computation.GetEnergyConsumption();
            }
        }

        if (!baselineUsable)
        {
            std::cout << "Energy objective unavailable (no power backend); continuing duration-only tuning" << std::endl;
        }
        else
        {
            const double referenceDuration = static_cast<double>(baseline.GetTotalDuration());
            tuner.SetPerformanceEnergyWeights(kernel, energyObjectivePerformanceWeight, energyObjectiveEnergyWeight,
                referenceDuration, referenceEnergy);
            std::cout << "Using WeightedEnergyPerformance objective with refs duration=" << referenceDuration
                      << " ns energy=" << referenceEnergy << " J and weights perf=" << energyObjectivePerformanceWeight
                      << " energy=" << energyObjectiveEnergyWeight << std::endl;
        }
    }

    // Crash-proof checkpointing: reload previously evaluated configurations so
    // their kernels are skipped, then checkpoint every newly executed kernel
    // atomically (temp file + rename, a crash can never tear the good file).
    std::unordered_map<std::string, ktt::KernelResult> evaluated;

    if (std::filesystem::exists(checkpointPath + ".json"))
    {
        try
        {
            for (const auto& loaded : tuner.LoadResults(checkpointPath, ktt::OutputFormat::JSON))
            {
                evaluated.emplace(loaded.GetConfiguration().GetString(), loaded);
            }

            std::cout << "Resuming tuning from checkpoint: " << evaluated.size()
                << " configurations already evaluated" << std::endl;
        }
        catch (const std::exception& error)
        {
            std::cout << "Checkpoint file unreadable (" << error.what()
                << "), starting fresh tuning run" << std::endl;
            evaluated.clear();
        }
    }

    std::vector<ktt::KernelResult> sessionResults;

    // Full coverage in checkpoint order: loaded results first, then fresh
    // results whose configuration was not checkpointed yet (loaded wins ties,
    // e.g. the first configuration always executes once per process because
    // the core runs the initial configuration before consulting any searcher).
    const auto buildMergedResults = [&evaluated, &sessionResults]()
    {
        std::vector<ktt::KernelResult> merged;
        merged.reserve(evaluated.size() + sessionResults.size());

        for (const auto& entry : evaluated)
        {
            merged.push_back(entry.second);
        }

        for (const auto& fresh : sessionResults)
        {
            if (evaluated.find(fresh.GetConfiguration().GetString()) == evaluated.end())
            {
                merged.push_back(fresh);
            }
        }

        return merged;
    };

    const auto saveCheckpoint = [&](const char* reason)
    {
        try
        {
            tuner.SaveResults(buildMergedResults(), checkpointPath + ".tmp", ktt::OutputFormat::JSON);
            std::error_code code;
            std::filesystem::remove(checkpointPath + ".json", code);
            std::filesystem::rename(checkpointPath + ".tmp.json", checkpointPath + ".json", code);

            if (code)
            {
                std::cout << "Warning: checkpoint " << reason << " failed (" << code.message() << ")" << std::endl;
            }
        }
        catch (const std::exception& error)
        {
            // Checkpointing must never abort tuning; the next save retries.
            std::cout << "Warning: checkpoint " << reason << " failed (" << error.what() << ")" << std::endl;
        }
    };

    const auto onFreshResult = [&](const ktt::KernelResult& fresh)
    {
        sessionResults.push_back(fresh);
        saveCheckpoint("update");
    };

    tuner.SetSearcher(kernel, std::make_unique<CheckpointResumeSearcher>(evaluated, onFreshResult));

    std::vector<std::shared_ptr<ktt::StopCondition>> stopConditions;
    stopConditions.emplace_back(std::make_shared<ktt::TuningDuration>(7200.0));
    stopConditions.emplace_back(std::make_shared<ktt::ConfigurationCount>(1500));
    const auto freshResults = tuner.Tune(kernel, std::make_unique<ktt::UnionCondition>(stopConditions), preciseParams);
    (void)freshResults;
    saveCheckpoint("final");

    // Full results across all runs (loaded + fresh); core best tracking only
    // sees executed kernels, so best selection below uses the merged set.
    const std::vector<ktt::KernelResult> results = buildMergedResults();
    tuner.SaveResults(results, "NbodyOutput", ktt::OutputFormat::JSON);
    tuner.SaveResults(results, "NbodyOutput_T4", ktt::OutputFormat::JSON_T4);
    tuner.SaveResults(results, "NbodyOutput", ktt::OutputFormat::XML);

    double bestDuration = std::numeric_limits<double>::max();
    double bestScore = std::numeric_limits<double>::max();
    std::string bestConfig;
    const ktt::KernelResult* bestResult = nullptr;

    for (const auto& result : results)
    {
        const double duration = static_cast<double>(result.GetTotalDuration());
        const std::string config = result.GetConfiguration().GetString();

        std::cout << "Configuration: " << config
                  << " -> Duration: " << duration << " ns";

        if (!result.GetResults().empty())
        {
            double energy = 0.0;
            bool hasEnergy = true;

            for (const auto& computation : result.GetResults())
            {
                if (!computation.HasEnergyData() && !computation.HasPowerData())
                {
                    hasEnergy = false;
                    break;
                }

                energy += computation.GetEnergyConsumption();
            }

            if (hasEnergy)
            {
                std::cout << " -> Energy: " << energy << " J";
            }
        }

        if (result.HasObjectiveMetadata())
        {
            std::cout << " -> Objective[" << result.GetObjectiveMetadata().name << "]: "
                      << result.GetObjectiveMetadata().score;
        }

        std::cout << " -> Status: " << (result.GetStatus() == ktt::ResultStatus::Ok ? "OK" : "FAILED")
                  << std::endl;

        if (result.GetStatus() != ktt::ResultStatus::Ok)
        {
            continue;
        }

        const bool better = result.HasObjectiveMetadata()
            ? result.GetObjectiveMetadata().score < bestScore
            : duration < bestDuration;

        if (better)
        {
            bestDuration = duration;
            bestScore = result.HasObjectiveMetadata() ? result.GetObjectiveMetadata().score : duration;
            bestConfig = config;
            bestResult = &result;
        }
    }

    if (!results.empty())
    {
        std::cout << "\nBest configuration: " << bestConfig << " with duration " << bestDuration << " ns";

        if (bestResult != nullptr && bestResult->HasObjectiveMetadata())
        {
            std::cout << ", objective score " << bestResult->GetObjectiveMetadata().score;
        }

        std::cout << std::endl;
    }

    return 0;
}
