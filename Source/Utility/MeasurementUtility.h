/** @file MeasurementUtility.h
  * Utility functions for precise kernel measurement with iterative execution.
  */
#pragma once

#include <Api/Configuration/PreciseMeasurementParameters.h>
#include <Utility/Timer/Timer.h>
#include <Utility/Logger/Logger.h>
#include <functional>
#include <string_view>
#include <utility>
#include <vector>
#include <string>

namespace ktt
{

/** @struct MeasurementExecutionResult
  * Result of a measurement execution including timing statistics.
  */
struct MeasurementExecutionResult
{
    /** Duration samples collected during measurement. */
    std::vector<Nanoseconds> durationSamples;
    /** Calculated duration based on the selected method. */
    Nanoseconds duration;
    /** Standard deviation of duration samples. */
    double standardDeviation;
    /** Total number of kernel executions performed. */
    unsigned long long executionCount;
    /** Whether maxTimeMs warning was logged. */
    bool maxTimeWarningLogged;
};

/** @class MeasurementUtility
  * Utility class for executing kernels with precise timing measurement.
  * Provides common functionality for iterative kernel execution across different compute engines.
  */
class MeasurementUtility
{
public:
    /** Function type for kernel execution that returns duration in nanoseconds. */
    using KernelExecutor = std::function<Nanoseconds()>;

    /** Executes a kernel multiple times for stable timing measurement.
      * Template overload: accepts any callable directly, avoiding the
      * std::function type-erasure allocation of the compatibility overload
      * below. Prefer this overload in measurement hot loops.
      * @param executor Callable that executes the kernel and returns duration.
      * @param params Measurement parameters controlling execution.
      * @param backendName Name of the compute backend for logging purposes.
      * @param powerMeasurementActive Set when power is collected separately around
      * the measurement (e.g. OpenCL vendor/hwmon managers). Suppresses the
      * maxTimeMs warning since power data is available despite timing-only repeats.
      * @return Result containing duration samples and statistics.
      *
      * The executor is called repeatedly until at least minTimeMs milliseconds have elapsed.
      * Duration is calculated according to params.durationCalculationMethod.
      * Standard deviation is computed from all samples.
      */
    template <typename Callable>
    static MeasurementExecutionResult ExecuteWithStableTiming(
        Callable&& executor,
        const PreciseMeasurementParameters& params,
        const std::string_view backendName,
        const bool powerMeasurementActive = false)
    {
        MeasurementExecutionResult result;
        result.durationSamples.reserve(256);
        result.maxTimeWarningLogged = false;

        // Execute kernel at least once to get initial sample
        result.durationSamples.push_back(executor());
        result.executionCount = 1;

        Timer execTimer;
        execTimer.Start();

        // Log warning if maxTimeMs > minTimeMs (maxTimeMs is ignored in timing-only mode).
        // Skipped when power is collected separately around the measurement, since the
        // maxTimeMs/maxPowerDiff semantics then live in the power path, not here.
        if (!powerMeasurementActive && params.maxTimeMs > params.minTimeMs)
        {
            Logger::LogWarning("Power measurement is not available for " + std::string(backendName) + " backend. "
                               "maxTimeMs parameter is ignored; only minTimeMs is used for stable timing measurement.");
            result.maxTimeWarningLogged = true;
        }

        // Run kernel multiple times until at least minTimeMs has elapsed
        const auto minTimeNs = static_cast<unsigned long long>(params.minTimeMs) * 1000000ULL;

        while (execTimer.GetCheckpointTime() < minTimeNs)
        {
            result.durationSamples.push_back(executor());
            result.executionCount++;
        }

        // Calculate duration and standard deviation using the utility methods
        const auto measurementResult = PreciseMeasurementParameters::ComputeDurationAndStdev(
            result.durationSamples, params.durationCalculationMethod);

        result.duration = measurementResult.duration;
        result.standardDeviation = measurementResult.standardDeviation;

        Logger::LogInfo("Stable timing measured from " + std::to_string(result.durationSamples.size()) +
                        " kernel runs (out of " + std::to_string(result.executionCount) + " total executions)");

        return result;
    }

    /** Executes a kernel multiple times for stable timing measurement.
      * Compatibility overload preserving the std::function-based API; forwards
      * to the template overload above.
      * @param executor Function that executes the kernel and returns duration.
      * @param params Measurement parameters controlling execution.
      * @param backendName Name of the compute backend for logging purposes.
      * @param powerMeasurementActive Set when power is collected separately around
      * the measurement (e.g. OpenCL vendor/hwmon managers). Suppresses the
      * maxTimeMs warning since power data is available despite timing-only repeats.
      * @return Result containing duration samples and statistics.
      *
      * The executor is called repeatedly until at least minTimeMs milliseconds have elapsed.
      * Duration is calculated according to params.durationCalculationMethod.
      * Standard deviation is computed from all samples.
      */
    static MeasurementExecutionResult ExecuteWithStableTiming(
        const KernelExecutor& executor,
        const PreciseMeasurementParameters& params,
        const std::string& backendName,
        const bool powerMeasurementActive = false);

    /** Logs a warning if maxTimeMs > minTimeMs (parameter is ignored in timing-only mode).
      * No warning is logged when powerMeasurementActive is set.
      * @param params Measurement parameters to check.
      * @param backendName Name of the compute backend for the warning message.
      * @param powerMeasurementActive Set when power is collected separately.
      * @return True if warning was logged, false otherwise.
      */
    static bool LogMaxTimeWarningIfNeeded(const PreciseMeasurementParameters& params,
        const std::string& backendName, const bool powerMeasurementActive = false);
};

} // namespace ktt
