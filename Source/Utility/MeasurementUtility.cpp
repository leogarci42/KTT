#include <Utility/MeasurementUtility.h>

namespace ktt
{

MeasurementExecutionResult MeasurementUtility::ExecuteWithStableTiming(
    const KernelExecutor& executor,
    const PreciseMeasurementParameters& params,
    const std::string& backendName,
    const bool powerMeasurementActive)
{
    // Compatibility path: forwards to the allocation-free template overload.
    // Note: this overload itself still carries the caller's std::function
    // indirection; hot loops should call the template directly with a lambda.
    return ExecuteWithStableTiming<decltype(executor)>(executor, params, std::string_view(backendName),
        powerMeasurementActive);
}

bool MeasurementUtility::LogMaxTimeWarningIfNeeded(const PreciseMeasurementParameters& params,
    const std::string& backendName, const bool powerMeasurementActive)
{
    if (!powerMeasurementActive && params.maxTimeMs > params.minTimeMs)
    {
        Logger::LogWarning("Power measurement is not available for " + backendName + " backend. "
                           "maxTimeMs parameter is ignored; only minTimeMs is used for stable timing measurement.");
        return true;
    }
    return false;
}

} // namespace ktt
