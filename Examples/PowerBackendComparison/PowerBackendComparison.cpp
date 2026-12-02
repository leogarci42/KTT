#if defined(KTT_POWER_USAGE_HWMON)

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <json.hpp>

#include <Api/Configuration/DimensionVector.h>
#include <Api/KttException.h>
#include <Api/Output/BufferOutputDescriptor.h>
#include <Api/Output/ComputationResult.h>
#include <Api/Output/KernelResult.h>
#include <Api/Searcher/DeterministicSearcher.h>
#include <Api/StopCondition/ConfigurationCount.h>
#include <Api/StopCondition/StopCondition.h>
#include <Api/StopCondition/TuningDuration.h>
#include <Api/StopCondition/UnionCondition.h>
#include <ComputeEngine/ComputeApi.h>
#include <ComputeEngine/PowerMeasurement/HwMon/HwMonPowerManager.h>
#include <KttTypes.h>
#include <Tuner.h>

#if defined(KTT_API_OPENCL)
#include <ComputeEngine/OpenCl/OpenClDevice.h>
#include <ComputeEngine/OpenCl/OpenClPlatform.h>
#endif

#if defined(KTT_API_CUDA)
#include <ComputeEngine/Cuda/CudaDevice.h>
#endif

namespace
{

using json = nlohmann::json;

struct BackendSelection
{
    ktt::ComputeApi api = ktt::ComputeApi::OpenCL;
    ktt::PlatformIndex platformIndex = 0;
    ktt::DeviceIndex deviceIndex = 0;
    std::string platformName;
    std::string deviceName;
    std::string vendorBackend;
    std::string kernelRelativePath;
    std::string referenceKernelRelativePath;
    bool valid = false;
};

struct DeviceMeasurement
{
    std::optional<ktt::Nanoseconds> duration;
    std::optional<ktt::Nanoseconds> measurementWindow;
    std::optional<uint32_t> power;
    std::optional<double> energy;
    std::optional<double> derivedEnergy;
    std::optional<double> temperature;
    std::optional<uint32_t> smFrequency;
    std::optional<uint32_t> memoryFrequency;
    std::optional<int32_t> fanSpeed;
    std::optional<double> fanSpeedPercent;
};

struct RunSample
{
    std::string configuration;
    std::string status;
    std::optional<double> objective;
    double hwmonWindowNs = 0.0;
    DeviceMeasurement vendor;
    DeviceMeasurement hwmon;
};

struct AggregateData
{
    uint64_t runCount = 0;
    double kernelDurationNs = 0.0;
    double vendorPowerDurationNs = 0.0;
    double vendorPowerWeighted = 0.0;
    double hwmonPowerDurationNs = 0.0;
    double hwmonPowerWeighted = 0.0;
    double vendorEnergyDirect = 0.0;
    double vendorEnergyDerived = 0.0;
    double hwmonEnergyDirect = 0.0;
    double hwmonEnergyDerived = 0.0;
    double vendorTemperature = 0.0;
    double vendorSmFrequency = 0.0;
    double vendorMemoryFrequency = 0.0;
    double vendorFanSpeed = 0.0;
    double vendorFanSpeedPercent = 0.0;
    double hwmonTemperature = 0.0;
    double hwmonSmFrequency = 0.0;
    double hwmonMemoryFrequency = 0.0;
    double hwmonFanSpeed = 0.0;
    double hwmonFanSpeedPercent = 0.0;
    uint64_t vendorTemperatureCount = 0;
    uint64_t vendorSmFrequencyCount = 0;
    uint64_t vendorMemoryFrequencyCount = 0;
    uint64_t vendorFanSpeedCount = 0;
    uint64_t vendorFanSpeedPercentCount = 0;
    uint64_t hwmonTemperatureCount = 0;
    uint64_t hwmonSmFrequencyCount = 0;
    uint64_t hwmonMemoryFrequencyCount = 0;
    uint64_t hwmonFanSpeedCount = 0;
    uint64_t hwmonFanSpeedPercentCount = 0;
    bool hasVendorEnergyDirect = false;
    bool hasVendorEnergyDerived = false;
    bool hasHwmonEnergyDirect = false;
    bool hasHwmonEnergyDerived = false;
};

template <typename T>
json OptionalToJson(const std::optional<T>& value)
{
    return value.has_value() ? json(value.value()) : json(nullptr);
}

json MeasurementToJson(const DeviceMeasurement& measurement)
{
    json output;
    output["duration_ns"] = OptionalToJson(measurement.duration);
    output["measurement_window_ns"] = OptionalToJson(measurement.measurementWindow);
    output["power_mw"] = OptionalToJson(measurement.power);
    output["energy_j"] = OptionalToJson(measurement.energy);
    output["derived_energy_j"] = OptionalToJson(measurement.derivedEnergy);
    output["temperature_c"] = OptionalToJson(measurement.temperature);
    output["sm_frequency_mhz"] = OptionalToJson(measurement.smFrequency);
    output["memory_frequency_mhz"] = OptionalToJson(measurement.memoryFrequency);
    output["fan_rpm"] = OptionalToJson(measurement.fanSpeed);
    output["fan_percent"] = OptionalToJson(measurement.fanSpeedPercent);
    return output;
}

std::string ToLower(std::string value)
{
    std::transform(value.begin(), value.end(), value.begin(), [](const unsigned char character)
    {
        return static_cast<char>(std::tolower(character));
    });
    return value;
}

bool ContainsInsensitive(const std::string& value, const std::string& needle)
{
    return ToLower(value).find(ToLower(needle)) != std::string::npos;
}

std::string ComputeApiName(const ktt::ComputeApi api)
{
    switch (api)
    {
    case ktt::ComputeApi::OpenCL:
        return "OpenCL";
    case ktt::ComputeApi::CUDA:
        return "CUDA";
    case ktt::ComputeApi::Vulkan:
        return "Vulkan";
    case ktt::ComputeApi::Cpp:
        return "C++";
    default:
        return "Unknown";
    }
}

BackendSelection SelectCuda()
{
    BackendSelection selection;

#if defined(KTT_API_CUDA)
    try
    {
        const auto devices = ktt::CudaDevice::GetAllDevices();
        if (!devices.empty())
        {
            const auto& device = devices.front();
            const auto info = device.GetInfo();
            selection.api = ktt::ComputeApi::CUDA;
            selection.platformIndex = 0;
            selection.deviceIndex = device.GetIndex();
            selection.platformName = "CUDA";
            selection.deviceName = info.GetName();
            selection.vendorBackend = "NVML";
            selection.kernelRelativePath = "Examples/Nbody/Nbody.cu";
            selection.referenceKernelRelativePath = "Examples/Nbody/NbodyReference.cu";
            selection.valid = true;
        }
    }
    catch (const std::exception&)
    {
    }
#endif

    return selection;
}

BackendSelection SelectOpenCl()
{
    BackendSelection selection;

#if defined(KTT_API_OPENCL)
    try
    {
        const auto platforms = ktt::OpenClPlatform::GetAllPlatforms();

        for (const auto& platform : platforms)
        {
            const auto platformInfo = platform.GetInfo();
            if (!ContainsInsensitive(platformInfo.GetVendor(), "AMD") &&
                !ContainsInsensitive(platformInfo.GetVendor(), "Advanced Micro Devices"))
            {
                continue;
            }

            const auto devices = platform.GetDevices();
            if (devices.empty())
            {
                continue;
            }

            const auto deviceInfo = devices.front().GetInfo();
            selection.api = ktt::ComputeApi::OpenCL;
            selection.platformIndex = platform.GetIndex();
            selection.deviceIndex = devices.front().GetIndex();
            selection.platformName = platformInfo.GetName();
            selection.deviceName = deviceInfo.GetName();
            selection.vendorBackend = "AMD-SMI";
            selection.kernelRelativePath = "Examples/Nbody/Nbody.cl";
            selection.referenceKernelRelativePath = "Examples/Nbody/NbodyReference.cl";
            selection.valid = true;
            return selection;
        }

        for (const auto& platform : platforms)
        {
            const auto platformInfo = platform.GetInfo();
            if (!ContainsInsensitive(platformInfo.GetVendor(), "Intel"))
            {
                continue;
            }

            const auto devices = platform.GetDevices();
            if (devices.empty())
            {
                continue;
            }

            const auto deviceInfo = devices.front().GetInfo();
            selection.api = ktt::ComputeApi::OpenCL;
            selection.platformIndex = platform.GetIndex();
            selection.deviceIndex = devices.front().GetIndex();
            selection.platformName = platformInfo.GetName();
            selection.deviceName = deviceInfo.GetName();
            selection.vendorBackend = "Level Zero Sysman";
            selection.kernelRelativePath = "Examples/Nbody/Nbody.cl";
            selection.referenceKernelRelativePath = "Examples/Nbody/NbodyReference.cl";
            selection.valid = true;
            return selection;
        }
    }
    catch (const std::exception&)
    {
    }
#endif

    return selection;
}

BackendSelection SelectBackend()
{
    const auto cudaSelection = SelectCuda();
    if (cudaSelection.valid)
    {
        return cudaSelection;
    }
    return SelectOpenCl();
}

void PrintBackendDiagnostics()
{
    std::cerr << "Backend diagnostics:" << std::endl;

#if defined(KTT_API_CUDA)
    std::cerr << "  CUDA backend: compiled" << std::endl;

    try
    {
        const auto devices = ktt::CudaDevice::GetAllDevices();
        std::cerr << "  CUDA devices: " << devices.size() << std::endl;

        for (const auto& device : devices)
        {
            std::cerr << "    CUDA device " << device.GetIndex() << ": "
                      << device.GetInfo().GetName() << std::endl;
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "  CUDA enumeration failed: " << error.what() << std::endl;
    }
#else
    std::cerr << "  CUDA backend: NOT compiled (KTT_API_CUDA undefined)" << std::endl;
#endif

#if defined(KTT_API_OPENCL)
    std::cerr << "  OpenCL backend: compiled" << std::endl;

    try
    {
        const auto platforms = ktt::OpenClPlatform::GetAllPlatforms();
        std::cerr << "  OpenCL platforms: " << platforms.size() << std::endl;

        for (const auto& platform : platforms)
        {
            const auto platformInfo = platform.GetInfo();
            std::cerr << "    OpenCL platform " << platform.GetIndex() << ": vendor=\""
                      << platformInfo.GetVendor() << "\" name=\"" << platformInfo.GetName() << "\"" << std::endl;

            for (const auto& device : platform.GetDevices())
            {
                const auto deviceInfo = device.GetInfo();
                std::cerr << "      OpenCL device " << device.GetIndex() << ": "
                          << deviceInfo.GetName() << std::endl;
            }
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "  OpenCL enumeration failed: " << error.what() << std::endl;
    }
#else
    std::cerr << "  OpenCL backend: NOT compiled (KTT_API_OPENCL undefined)" << std::endl;
#endif

    std::cerr << "  Power backends:"
#if defined(KTT_POWER_USAGE_NVML)
              << " NVML"
#endif
#if defined(KTT_POWER_USAGE_ROCM)
              << " AMD-SMI"
#endif
#if defined(KTT_POWER_USAGE_LEVEL_ZERO)
              << " Level-Zero"
#endif
#if defined(KTT_POWER_USAGE_HWMON)
              << " HwMon"
#endif
              << std::endl;

#if !defined(KTT_API_CUDA)
    std::cerr << "  The binary has no CUDA support. On an NVIDIA host, regenerate the build without --no-cuda." << std::endl;
#endif
}

std::filesystem::path FindKernelFile(const std::string& relativePath)
{
    std::error_code error;
    auto directory = std::filesystem::current_path(error);
    while (!directory.empty())
    {
        const auto candidate = directory / relativePath;
        if (std::filesystem::exists(candidate, error) && !error)
        {
            return candidate;
        }

        const auto parent = directory.parent_path();
        if (parent == directory)
        {
            break;
        }
        directory = parent;
    }

    return {};
}

std::string CompilerOptions(const ktt::ComputeApi api)
{
    if (api == ktt::ComputeApi::CUDA)
    {
        return "-use_fast_math";
    }

    return "-cl-fast-relaxed-math";
}

uint64_t EnvironmentUint(const char* name, const uint64_t fallback)
{
    const char* value = std::getenv(name);
    if (value == nullptr)
    {
        return fallback;
    }

    try
    {
        return static_cast<uint64_t>(std::stoull(value));
    }
    catch (const std::exception&)
    {
        return fallback;
    }
}

double EnvironmentDouble(const char* name, const double fallback)
{
    const char* value = std::getenv(name);
    if (value == nullptr)
    {
        return fallback;
    }

    try
    {
        return std::stod(value);
    }
    catch (const std::exception&)
    {
        return fallback;
    }
}

std::string EnvironmentString(const char* name, const std::string& fallback)
{
    const char* value = std::getenv(name);
    return value != nullptr ? std::string(value) : fallback;
}

DeviceMeasurement FromVendor(const ktt::ComputationResult& computation)
{
    DeviceMeasurement measurement;
    measurement.duration = computation.GetDuration();

    if (computation.HasMeasurementWindow())
    {
        measurement.measurementWindow = computation.GetMeasurementWindow();
    }

    if (computation.HasPowerData())
    {
        measurement.power = computation.GetPowerUsage();
    }

    if (computation.HasEnergyData())
    {
        measurement.energy = computation.GetEnergyConsumption();
    }

    const auto energyWindow = measurement.measurementWindow.has_value()
        ? measurement.measurementWindow
        : measurement.duration;

    if (measurement.power.has_value() && energyWindow.has_value())
    {
        measurement.derivedEnergy = static_cast<double>(measurement.power.value()) *
            static_cast<double>(energyWindow.value()) / 1.0e12;
    }

    if (computation.HasTemperatureData())
    {
        measurement.temperature = computation.GetTemperature();
    }

    if (computation.HasSMFrequencyData())
    {
        measurement.smFrequency = computation.GetSMFrequency();
    }

    if (computation.HasMemoryFrequencyData())
    {
        measurement.memoryFrequency = computation.GetMemoryFrequency();
    }

    if (computation.HasFanSpeedData())
    {
        measurement.fanSpeed = computation.GetFanSpeed();
    }

    if (computation.HasFanSpeedPercentData())
    {
        measurement.fanSpeedPercent = computation.GetFanSpeedPercent();
    }

    return measurement;
}

DeviceMeasurement FromHwmon(const ktt::HwmonPowerManager& hwmon, const double windowNs)
{
    DeviceMeasurement measurement;
    measurement.duration = static_cast<ktt::Nanoseconds>(windowNs);

    if (hwmon.HasPowerData())
    {
        measurement.power = hwmon.GetPowerUsage();
    }

    if (hwmon.HasEnergyData())
    {
        measurement.energy = hwmon.GetEnergyConsumption();
    }

    if (measurement.power.has_value())
    {
        measurement.derivedEnergy = static_cast<double>(measurement.power.value()) * windowNs / 1.0e12;
    }

    if (hwmon.HasTemperatureData())
    {
        measurement.temperature = hwmon.GetTemperature();
    }

    const auto smFrequency = hwmon.GetSMFrequency();
    if (smFrequency > 0)
    {
        measurement.smFrequency = smFrequency;
    }

    const auto memoryFrequency = hwmon.GetMemoryFrequency();
    if (memoryFrequency > 0)
    {
        measurement.memoryFrequency = memoryFrequency;
    }

    const auto fanSpeed = hwmon.GetFanSpeed();
    if (fanSpeed >= 0)
    {
        measurement.fanSpeed = fanSpeed;
    }

    measurement.fanSpeedPercent = hwmon.GetFanSpeedPercent();
    return measurement;
}

void AddMeasurement(AggregateData& aggregate, const RunSample& sample)
{
    ++aggregate.runCount;

    if (sample.vendor.duration.has_value())
    {
        aggregate.kernelDurationNs += static_cast<double>(sample.vendor.duration.value());
    }

    const double vendorDurationNs = sample.vendor.measurementWindow.has_value()
        ? static_cast<double>(sample.vendor.measurementWindow.value())
        : (sample.vendor.duration.has_value() ? static_cast<double>(sample.vendor.duration.value()) : 0.0);

    if (sample.vendor.power.has_value() && vendorDurationNs > 0.0)
    {
        aggregate.vendorPowerWeighted += static_cast<double>(sample.vendor.power.value()) * vendorDurationNs;
        aggregate.vendorPowerDurationNs += vendorDurationNs;
    }

    const double hwmonDurationNs = sample.hwmon.duration.has_value()
        ? static_cast<double>(sample.hwmon.duration.value())
        : sample.hwmonWindowNs;

    if (sample.hwmon.power.has_value() && hwmonDurationNs > 0.0)
    {
        aggregate.hwmonPowerWeighted += static_cast<double>(sample.hwmon.power.value()) * hwmonDurationNs;
        aggregate.hwmonPowerDurationNs += hwmonDurationNs;
    }

    if (sample.vendor.energy.has_value())
    {
        aggregate.vendorEnergyDirect += sample.vendor.energy.value();
        aggregate.hasVendorEnergyDirect = true;
    }

    if (sample.vendor.derivedEnergy.has_value())
    {
        aggregate.vendorEnergyDerived += sample.vendor.derivedEnergy.value();
        aggregate.hasVendorEnergyDerived = true;
    }

    if (sample.hwmon.energy.has_value())
    {
        aggregate.hwmonEnergyDirect += sample.hwmon.energy.value();
        aggregate.hasHwmonEnergyDirect = true;
    }

    if (sample.hwmon.derivedEnergy.has_value())
    {
        aggregate.hwmonEnergyDerived += sample.hwmon.derivedEnergy.value();
        aggregate.hasHwmonEnergyDerived = true;
    }

    if (sample.vendor.temperature.has_value())
    {
        aggregate.vendorTemperature += sample.vendor.temperature.value();
        ++aggregate.vendorTemperatureCount;
    }

    if (sample.vendor.smFrequency.has_value())
    {
        aggregate.vendorSmFrequency += sample.vendor.smFrequency.value();
        ++aggregate.vendorSmFrequencyCount;
    }

    if (sample.vendor.memoryFrequency.has_value())
    {
        aggregate.vendorMemoryFrequency += sample.vendor.memoryFrequency.value();
        ++aggregate.vendorMemoryFrequencyCount;
    }

    if (sample.vendor.fanSpeed.has_value())
    {
        aggregate.vendorFanSpeed += sample.vendor.fanSpeed.value();
        ++aggregate.vendorFanSpeedCount;
    }

    if (sample.vendor.fanSpeedPercent.has_value())
    {
        aggregate.vendorFanSpeedPercent += sample.vendor.fanSpeedPercent.value();
        ++aggregate.vendorFanSpeedPercentCount;
    }

    if (sample.hwmon.temperature.has_value())
    {
        aggregate.hwmonTemperature += sample.hwmon.temperature.value();
        ++aggregate.hwmonTemperatureCount;
    }

    if (sample.hwmon.smFrequency.has_value())
    {
        aggregate.hwmonSmFrequency += sample.hwmon.smFrequency.value();
        ++aggregate.hwmonSmFrequencyCount;
    }

    if (sample.hwmon.memoryFrequency.has_value())
    {
        aggregate.hwmonMemoryFrequency += sample.hwmon.memoryFrequency.value();
        ++aggregate.hwmonMemoryFrequencyCount;
    }

    if (sample.hwmon.fanSpeed.has_value())
    {
        aggregate.hwmonFanSpeed += sample.hwmon.fanSpeed.value();
        ++aggregate.hwmonFanSpeedCount;
    }

    if (sample.hwmon.fanSpeedPercent.has_value())
    {
        aggregate.hwmonFanSpeedPercent += sample.hwmon.fanSpeedPercent.value();
        ++aggregate.hwmonFanSpeedPercentCount;
    }
}

json OptionalMean(const double sum, const uint64_t count)
{
    return count > 0 ? json(sum / static_cast<double>(count)) : json(nullptr);
}

json OptionalSum(const double sum, const bool present)
{
    return present ? json(sum) : json(nullptr);
}

json MakeAggregate(const AggregateData& aggregate)
{
    json output;
    output["run_count"] = aggregate.runCount;
    output["total_kernel_duration_ns"] = aggregate.kernelDurationNs;
    output["total_kernel_duration_s"] = aggregate.kernelDurationNs / 1.0e9;

    output["vendor"]["power_mw_time_weighted"] = aggregate.vendorPowerDurationNs > 0.0
        ? json(aggregate.vendorPowerWeighted / aggregate.vendorPowerDurationNs)
        : json(nullptr);
    output["vendor"]["energy_j_direct_sum"] = OptionalSum(aggregate.vendorEnergyDirect, aggregate.hasVendorEnergyDirect);
    output["vendor"]["energy_j_derived_sum"] = OptionalSum(aggregate.vendorEnergyDerived, aggregate.hasVendorEnergyDerived);
    output["vendor"]["temperature_c_mean"] = OptionalMean(aggregate.vendorTemperature, aggregate.vendorTemperatureCount);
    output["vendor"]["sm_frequency_mhz_mean"] = OptionalMean(aggregate.vendorSmFrequency, aggregate.vendorSmFrequencyCount);
    output["vendor"]["memory_frequency_mhz_mean"] = OptionalMean(aggregate.vendorMemoryFrequency,
        aggregate.vendorMemoryFrequencyCount);
    output["vendor"]["fan_rpm_mean"] = OptionalMean(aggregate.vendorFanSpeed, aggregate.vendorFanSpeedCount);
    output["vendor"]["fan_percent_mean"] = OptionalMean(aggregate.vendorFanSpeedPercent,
        aggregate.vendorFanSpeedPercentCount);

    output["hwmon"]["power_mw_time_weighted"] = aggregate.hwmonPowerDurationNs > 0.0
        ? json(aggregate.hwmonPowerWeighted / aggregate.hwmonPowerDurationNs)
        : json(nullptr);
    output["hwmon"]["energy_j_direct_sum"] = OptionalSum(aggregate.hwmonEnergyDirect, aggregate.hasHwmonEnergyDirect);
    output["hwmon"]["energy_j_derived_sum"] = OptionalSum(aggregate.hwmonEnergyDerived, aggregate.hasHwmonEnergyDerived);
    output["hwmon"]["temperature_c_mean"] = OptionalMean(aggregate.hwmonTemperature, aggregate.hwmonTemperatureCount);
    output["hwmon"]["sm_frequency_mhz_mean"] = OptionalMean(aggregate.hwmonSmFrequency, aggregate.hwmonSmFrequencyCount);
    output["hwmon"]["memory_frequency_mhz_mean"] = OptionalMean(aggregate.hwmonMemoryFrequency,
        aggregate.hwmonMemoryFrequencyCount);
    output["hwmon"]["fan_rpm_mean"] = OptionalMean(aggregate.hwmonFanSpeed, aggregate.hwmonFanSpeedCount);
    output["hwmon"]["fan_percent_mean"] = OptionalMean(aggregate.hwmonFanSpeedPercent,
        aggregate.hwmonFanSpeedPercentCount);

    return output;
}

class HwmonCheckpointResumeSearcher : public ktt::DeterministicSearcher
{
public:
    HwmonCheckpointResumeSearcher(std::unordered_map<std::string, ktt::KernelResult> evaluated,
        std::function<void(const ktt::KernelResult&)> onFreshResult,
        ktt::HwmonPowerManager& hwmon,
        std::function<void(const ktt::KernelResult&, double)> onMeasurement) :
        m_Evaluated(std::move(evaluated)),
        m_OnFreshResult(std::move(onFreshResult)),
        m_Hwmon(hwmon),
        m_OnMeasurement(std::move(onMeasurement))
    {}

    ~HwmonCheckpointResumeSearcher() override
    {
        StopMeasurement();
    }

    void OnInitialize() override
    {
        StopMeasurement();
        ktt::DeterministicSearcher::OnInitialize();
        StartMeasurement();
    }

    void OnReset() override
    {
        StopMeasurement();
        ktt::DeterministicSearcher::OnReset();
    }

    bool CalculateNextConfiguration(const ktt::KernelResult& previousResult) override
    {
        return Advance(previousResult);
    }

    bool CalculateNextConfiguration(const ktt::KernelResult& previousResult, double) override
    {
        return Advance(previousResult);
    }

    void Finish(const ktt::KernelResult* finalResult = nullptr)
    {
        if (!m_Active)
        {
            return;
        }

        if (finalResult != nullptr)
        {
            const std::string config = finalResult->GetConfiguration().GetString();

            if (!m_HasLastRecorded || config != m_LastRecordedConfiguration)
            {
                EndMeasurement(*finalResult);
                return;
            }
        }

        StopMeasurement();
    }

private:
    bool Advance(const ktt::KernelResult& previousResult)
    {
        EndMeasurement(previousResult);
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
                return false;
            }

            const auto it = m_Evaluated.find(config);

            if (it == m_Evaluated.end())
            {
                StartMeasurement();
                return true;
            }

            hasNext = ktt::DeterministicSearcher::CalculateNextConfiguration(it->second);
        }

        return false;
    }

    void StartMeasurement()
    {
        if (m_Active)
        {
            return;
        }

        m_Start = std::chrono::steady_clock::now();
        m_Hwmon.StartCollection();
        m_Active = true;
    }

    void EndMeasurement(const ktt::KernelResult& result)
    {
        if (!m_Active)
        {
            return;
        }

        m_Hwmon.EndCollection();
        m_Active = false;

        const auto end = std::chrono::steady_clock::now();
        const double windowNs = std::chrono::duration<double, std::nano>(end - m_Start).count();
        m_LastRecordedConfiguration = result.GetConfiguration().GetString();
        m_HasLastRecorded = true;
        m_OnMeasurement(result, windowNs);
    }

    void StopMeasurement()
    {
        if (!m_Active)
        {
            return;
        }

        m_Hwmon.EndCollection();
        m_Active = false;
    }

    std::unordered_map<std::string, ktt::KernelResult> m_Evaluated;
    std::function<void(const ktt::KernelResult&)> m_OnFreshResult;
    ktt::HwmonPowerManager& m_Hwmon;
    std::function<void(const ktt::KernelResult&, double)> m_OnMeasurement;
    std::chrono::steady_clock::time_point m_Start;
    std::string m_LastRecordedConfiguration;
    bool m_HasLastRecorded = false;
    bool m_Active = false;
};

}

int main()
{
    const auto selection = SelectBackend();
    if (!selection.valid)
    {
        PrintBackendDiagnostics();
        std::cerr << "No supported GPU backend was found for the power comparison experiment." << std::endl;
        return 1;
    }

    const auto kernelPath = FindKernelFile(selection.kernelRelativePath);
    if (kernelPath.empty())
    {
        std::cerr << "Nbody kernel source was not found." << std::endl;
        return 1;
    }

    const auto referenceKernelPath = FindKernelFile(selection.referenceKernelRelativePath);
    if (referenceKernelPath.empty())
    {
        std::cerr << "Nbody reference kernel source was not found." << std::endl;
        return 1;
    }

    const int numberOfBodies = static_cast<int>(EnvironmentUint("KTT_POWER_COMPARE_BODIES", 128 * 1024));
    const double tuningSeconds = EnvironmentDouble("KTT_POWER_COMPARE_TUNING_SECONDS", 1800.0);
    const uint64_t configurationCount = EnvironmentUint("KTT_POWER_COMPARE_CONFIGURATION_COUNT", 1500);
    const std::string checkpointPath = EnvironmentString("KTT_POWER_COMPARE_CHECKPOINT", "nbody_power_results");
    const std::string outputPrefix = EnvironmentString("KTT_POWER_COMPARE_OUTPUT_PREFIX", "NbodyPowerOutput");
    const std::string outputPath = EnvironmentString("KTT_POWER_COMPARE_OUTPUT", "power_backend_comparison.json");

    if (numberOfBodies <= 0)
    {
        std::cerr << "Nbody body count must be positive." << std::endl;
        return 1;
    }

    if (tuningSeconds <= 0.0 || configurationCount == 0)
    {
        std::cerr << "Nbody tuning duration and configuration count must be positive." << std::endl;
        return 1;
    }

    const ktt::DimensionVector ndRangeDimensions(numberOfBodies, 1);
    const ktt::DimensionVector workGroupDimensions(1, 1);
    const ktt::DimensionVector referenceWorkGroupDimensions(64);

    const float timeDelta = 0.001f;
    const float damping = 0.5f;
    const float softeningSqr = 0.1f * 0.1f;

    std::vector<float> oldBodyInfo(static_cast<size_t>(numberOfBodies) * 4);
    std::vector<float> oldPosX(static_cast<size_t>(numberOfBodies));
    std::vector<float> oldPosY(static_cast<size_t>(numberOfBodies));
    std::vector<float> oldPosZ(static_cast<size_t>(numberOfBodies));
    std::vector<float> bodyMass(static_cast<size_t>(numberOfBodies));
    std::vector<float> newBodyInfo(static_cast<size_t>(numberOfBodies) * 4, 0.0f);
    std::vector<float> oldBodyVel(static_cast<size_t>(numberOfBodies) * 4);
    std::vector<float> newBodyVel(static_cast<size_t>(numberOfBodies) * 4);
    std::vector<float> oldVelX(static_cast<size_t>(numberOfBodies));
    std::vector<float> oldVelY(static_cast<size_t>(numberOfBodies));
    std::vector<float> oldVelZ(static_cast<size_t>(numberOfBodies));

    std::random_device randomDevice;
    std::default_random_engine randomEngine(randomDevice());
    std::uniform_real_distribution<float> distribution(0.0f, 20.0f);

    for (int index = 0; index < numberOfBodies; ++index)
    {
        oldPosX[static_cast<size_t>(index)] = distribution(randomEngine);
        oldPosY[static_cast<size_t>(index)] = distribution(randomEngine);
        oldPosZ[static_cast<size_t>(index)] = distribution(randomEngine);
        bodyMass[static_cast<size_t>(index)] = distribution(randomEngine);

        oldVelX[static_cast<size_t>(index)] = distribution(randomEngine);
        oldVelY[static_cast<size_t>(index)] = distribution(randomEngine);
        oldVelZ[static_cast<size_t>(index)] = distribution(randomEngine);

        const size_t offset = static_cast<size_t>(index) * 4;
        oldBodyInfo[offset] = oldPosX[static_cast<size_t>(index)];
        oldBodyInfo[offset + 1] = oldPosY[static_cast<size_t>(index)];
        oldBodyInfo[offset + 2] = oldPosZ[static_cast<size_t>(index)];
        oldBodyInfo[offset + 3] = bodyMass[static_cast<size_t>(index)];

        oldBodyVel[offset] = oldVelX[static_cast<size_t>(index)];
        oldBodyVel[offset + 1] = oldVelY[static_cast<size_t>(index)];
        oldBodyVel[offset + 2] = oldVelZ[static_cast<size_t>(index)];
        oldBodyVel[offset + 3] = 0.0f;
    }

    std::unique_ptr<ktt::HwmonPowerManager> hwmon;
    try
    {
        const auto hwmonIndex = static_cast<ktt::DeviceIndex>(EnvironmentUint("KTT_POWER_COMPARE_HWMON_INDEX",
            selection.deviceIndex));
        hwmon = std::make_unique<ktt::HwmonPowerManager>(hwmonIndex, "/sys", 100);
    }
    catch (const std::exception& exception)
    {
        std::cerr << "HwMon power manager could not be initialized: " << exception.what() << std::endl;
        return 1;
    }

    ktt::Tuner tuner(selection.platformIndex, selection.deviceIndex, selection.api);
    tuner.SetGlobalSizeType(ktt::GlobalSizeType::OpenCL);
    tuner.SetTimeUnit(ktt::TimeUnit::Microseconds);
    tuner.SetCompilerOptions(CompilerOptions(selection.api));

    const auto definition = tuner.AddKernelDefinitionFromFile("nbody_kernel", kernelPath.string(),
        ndRangeDimensions, workGroupDimensions);
    const auto referenceDefinition = tuner.AddKernelDefinitionFromFile("nbody_kernel_reference",
        referenceKernelPath.string(), ndRangeDimensions, referenceWorkGroupDimensions);

    if (definition == ktt::InvalidKernelDefinitionId || referenceDefinition == ktt::InvalidKernelDefinitionId)
    {
        std::cerr << "Nbody kernel definitions could not be created." << std::endl;
        return 1;
    }

    const auto kernel = tuner.CreateSimpleKernel("Nbody", definition);
    const auto referenceKernel = tuner.CreateSimpleKernel("NbodyReference", referenceDefinition);

    if (kernel == ktt::InvalidKernelId || referenceKernel == ktt::InvalidKernelId)
    {
        std::cerr << "Nbody kernels could not be created." << std::endl;
        return 1;
    }

    tuner.AddParameter(kernel, "WORK_GROUP_SIZE_X", std::vector<uint64_t>{16, 32, 64, 128, 256, 512});
    tuner.AddThreadModifier(kernel, {definition}, ktt::ModifierType::Local, ktt::ModifierDimension::X,
        "WORK_GROUP_SIZE_X", ktt::ModifierAction::Multiply);

    tuner.AddParameter(kernel, "WORK_GROUP_SIZE_Y", std::vector<uint64_t>{1, 2, 4, 8, 16});
    tuner.AddThreadModifier(kernel, {definition}, ktt::ModifierType::Local, ktt::ModifierDimension::Y,
        "WORK_GROUP_SIZE_Y", ktt::ModifierAction::Multiply);
    tuner.AddThreadModifier(kernel, {definition}, ktt::ModifierType::Global, ktt::ModifierDimension::Y,
        "WORK_GROUP_SIZE_Y", ktt::ModifierAction::Multiply);

    tuner.AddParameter(kernel, "OUTER_UNROLL_FACTOR", std::vector<uint64_t>{1, 2, 4, 8});
    tuner.AddThreadModifier(kernel, {definition}, ktt::ModifierType::Global, ktt::ModifierDimension::X,
        "OUTER_UNROLL_FACTOR", ktt::ModifierAction::Divide);

    tuner.AddParameter(kernel, "INNER_UNROLL_FACTOR1", std::vector<uint64_t>{0, 1, 2, 4, 8, 16, 32});
    tuner.AddParameter(kernel, "INNER_UNROLL_FACTOR2", std::vector<uint64_t>{0, 1, 2, 4, 8, 16, 32});
    tuner.AddParameter(kernel, "USE_SOA", std::vector<uint64_t>{0, 1});
    tuner.AddParameter(kernel, "LOCAL_MEM", std::vector<uint64_t>{0, 1});
    tuner.AddParameter(kernel, "USE_CONSTANT_MEMORY", std::vector<uint64_t>{0});

    if (selection.api == ktt::ComputeApi::OpenCL)
    {
        tuner.AddParameter(kernel, "VECTOR_TYPE", std::vector<uint64_t>{1, 2, 4, 8, 16});
    }
    else
    {
        tuner.AddParameter(kernel, "VECTOR_TYPE", std::vector<uint64_t>{1, 2, 4});
    }

    const auto oldBodyInfoId = tuner.AddArgumentVector(oldBodyInfo, ktt::ArgumentAccessType::ReadOnly);
    const auto oldPosXId = tuner.AddArgumentVector(oldPosX, ktt::ArgumentAccessType::ReadOnly);
    const auto oldPosYId = tuner.AddArgumentVector(oldPosY, ktt::ArgumentAccessType::ReadOnly);
    const auto oldPosZId = tuner.AddArgumentVector(oldPosZ, ktt::ArgumentAccessType::ReadOnly);
    const auto massId = tuner.AddArgumentVector(bodyMass, ktt::ArgumentAccessType::ReadOnly);
    const auto newBodyInfoId = tuner.AddArgumentVector(newBodyInfo, ktt::ArgumentAccessType::WriteOnly);

    const auto oldVelId = tuner.AddArgumentVector(oldBodyVel, ktt::ArgumentAccessType::ReadOnly);
    const auto oldVelXId = tuner.AddArgumentVector(oldVelX, ktt::ArgumentAccessType::ReadOnly);
    const auto oldVelYId = tuner.AddArgumentVector(oldVelY, ktt::ArgumentAccessType::ReadOnly);
    const auto oldVelZId = tuner.AddArgumentVector(oldVelZ, ktt::ArgumentAccessType::ReadOnly);
    const auto newBodyVelId = tuner.AddArgumentVector(newBodyVel, ktt::ArgumentAccessType::WriteOnly);

    const auto deltaTimeId = tuner.AddArgumentScalar(timeDelta);
    const auto dampingId = tuner.AddArgumentScalar(damping);
    const auto softeningSqrId = tuner.AddArgumentScalar(softeningSqr);
    const auto numberOfBodiesId = tuner.AddArgumentScalar(numberOfBodies);

    auto lteq = [](const std::vector<uint64_t>& vector) { return vector.at(0) <= vector.at(1); };
    tuner.AddConstraint(kernel, {"INNER_UNROLL_FACTOR2", "OUTER_UNROLL_FACTOR"}, lteq);

    auto lteq256 = [](const std::vector<uint64_t>& vector)
    {
        return vector.at(0) * vector.at(1) <= 256;
    };
    tuner.AddConstraint(kernel, {"INNER_UNROLL_FACTOR1", "INNER_UNROLL_FACTOR2"}, lteq256);

    auto vectorizedSoA = [](const std::vector<uint64_t>& vector)
    {
        return (vector.at(0) == 1 && vector.at(1) == 0) || (vector.at(1) == 1);
    };
    tuner.AddConstraint(kernel, std::vector<std::string>{"VECTOR_TYPE", "USE_SOA"}, vectorizedSoA);

    auto blockSize = [](const std::vector<uint64_t>& vector)
    {
        return (vector.at(0) * vector.at(1) >= 64) && (vector.at(0) * vector.at(1) <= 1024);
    };
    tuner.AddConstraint(kernel, std::vector<std::string>{"WORK_GROUP_SIZE_X", "WORK_GROUP_SIZE_Y"}, blockSize);

    tuner.SetArguments(definition, std::vector<ktt::ArgumentId>{deltaTimeId,
        oldBodyInfoId, oldPosXId, oldPosYId, oldPosZId, massId, newBodyInfoId,
        oldVelId, oldVelXId, oldVelYId, oldVelZId, newBodyVelId,
        dampingId, softeningSqrId, numberOfBodiesId});
    tuner.SetArguments(referenceDefinition, std::vector<ktt::ArgumentId>{deltaTimeId, oldBodyInfoId, newBodyInfoId,
        oldVelId, newBodyVelId, dampingId, softeningSqrId});

    tuner.SetValidationMethod(ktt::ValidationMethod::SideBySideComparison, 0.001);
    tuner.SetReferenceKernel(newBodyVelId, referenceKernel, ktt::KernelConfiguration());
    tuner.SetReferenceKernel(newBodyInfoId, referenceKernel, ktt::KernelConfiguration());

    const std::optional<ktt::PreciseMeasurementParameters> preciseParams =
        ktt::PreciseMeasurementParameters(2000, 20000, 0.005, ktt::DurationCalculationMethod::Minimum);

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
        tuner.SetPerformanceEnergyWeights(kernel, 0.5, 0.5, referenceDuration, referenceEnergy);
        std::cout << "Using WeightedEnergyPerformance objective with refs duration=" << referenceDuration
                  << " ns energy=" << referenceEnergy << " J and weights perf=0.5 energy=0.5" << std::endl;
    }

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
            std::cout << "Warning: checkpoint " << reason << " failed (" << error.what() << ")" << std::endl;
        }
    };

    const auto onFreshResult = [&](const ktt::KernelResult& fresh)
    {
        sessionResults.push_back(fresh);
        saveCheckpoint("update");
    };

    std::vector<RunSample> samples;
    AggregateData aggregate;

    const auto onMeasurement = [&](const ktt::KernelResult& result, const double windowNs)
    {
        RunSample sample;
        sample.configuration = result.GetConfiguration().GetString();
        sample.status = result.GetStatus() == ktt::ResultStatus::Ok ? "ok" : "failed";
        sample.hwmonWindowNs = windowNs;

        if (result.HasObjectiveMetadata())
        {
            sample.objective = result.GetObjectiveMetadata().score;
        }

        if (!result.GetResults().empty())
        {
            sample.vendor = FromVendor(result.GetResults().front());
        }

        sample.hwmon = FromHwmon(*hwmon, windowNs);
        AddMeasurement(aggregate, sample);
        samples.push_back(sample);

        if (samples.size() % 10 == 0)
        {
            std::cout << "Power comparison: " << samples.size() << " configurations recorded" << std::endl;
        }
    };

    auto searcher = std::make_unique<HwmonCheckpointResumeSearcher>(evaluated, onFreshResult, *hwmon, onMeasurement);
    auto* const searcherPointer = searcher.get();
    tuner.SetSearcher(kernel, std::move(searcher));

    std::vector<std::shared_ptr<ktt::StopCondition>> stopConditions;
    stopConditions.emplace_back(std::make_shared<ktt::TuningDuration>(tuningSeconds));
    stopConditions.emplace_back(std::make_shared<ktt::ConfigurationCount>(configurationCount));
    auto stopCondition = std::make_unique<ktt::UnionCondition>(stopConditions);

    const auto tuningStart = std::chrono::steady_clock::now();
    std::vector<ktt::KernelResult> freshResults;

    try
    {
        freshResults = tuner.Tune(kernel, std::move(stopCondition), preciseParams);
    }
    catch (...)
    {
        searcherPointer->Finish();
        throw;
    }

    searcherPointer->Finish(freshResults.empty() ? nullptr : &freshResults.back());
    const auto tuningEnd = std::chrono::steady_clock::now();
    const double measuredSeconds = std::chrono::duration<double>(tuningEnd - tuningStart).count();

    for (const auto& fresh : freshResults)
    {
        const auto config = fresh.GetConfiguration().GetString();
        const bool alreadyStored = std::any_of(sessionResults.begin(), sessionResults.end(),
            [&config](const ktt::KernelResult& result)
            {
                return result.GetConfiguration().GetString() == config;
            });

        if (!alreadyStored)
        {
            sessionResults.push_back(fresh);
        }
    }

    saveCheckpoint("final");

    const std::vector<ktt::KernelResult> results = buildMergedResults();
    tuner.SaveResults(results, outputPrefix, ktt::OutputFormat::JSON);
    tuner.SaveResults(results, outputPrefix + "_T4", ktt::OutputFormat::JSON_T4);
    tuner.SaveResults(results, outputPrefix, ktt::OutputFormat::XML);

    double bestDuration = std::numeric_limits<double>::max();
    double bestScore = std::numeric_limits<double>::max();
    std::string bestConfig;
    const ktt::KernelResult* bestResult = nullptr;

    for (const auto& result : results)
    {
        const double duration = static_cast<double>(result.GetTotalDuration());
        const std::string config = result.GetConfiguration().GetString();

        std::cout << "Configuration: " << config << " -> Duration: " << duration << " ns";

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

    const RunSample* bestSample = nullptr;
    for (const auto& sample : samples)
    {
        if (sample.configuration == bestConfig)
        {
            bestSample = &sample;
        }
    }

    json output;
    output["status"] = "ok";
    output["timestamp_unix"] = static_cast<int64_t>(std::time(nullptr));
    output["compute_api"] = ComputeApiName(selection.api);
    output["platform"] = selection.platformName;
    output["device"] = selection.deviceName;
    output["device_index"] = selection.deviceIndex;
    output["vendor_backend"] = selection.vendorBackend;
    output["hwmon_backend"] = "HwMon";
    output["hwmon_index"] = EnvironmentUint("KTT_POWER_COMPARE_HWMON_INDEX", selection.deviceIndex);
    output["kernel"] = "nbody_kernel";
    output["kernel_source"] = kernelPath.string();
    output["reference_kernel_source"] = referenceKernelPath.string();
    output["checkpoint"] = checkpointPath;
    output["output_prefix"] = outputPrefix;

    output["workload"]["number_of_bodies"] = numberOfBodies;
    output["workload"]["global_size"] = {numberOfBodies, 1};
    output["workload"]["local_size_base"] = {1, 1};
    output["workload"]["reference_work_group_size"] = 64;
    output["workload"]["time_delta"] = timeDelta;
    output["workload"]["damping"] = damping;
    output["workload"]["softening_sqr"] = softeningSqr;

    output["tuning"]["tuning_duration_s"] = tuningSeconds;
    output["tuning"]["configuration_count"] = configurationCount;
    output["tuning"]["measured_seconds"] = measuredSeconds;
    output["tuning"]["fresh_result_count"] = sessionResults.size();
    output["tuning"]["sample_count"] = samples.size();
    output["tuning"]["total_result_count"] = results.size();
    output["tuning"]["checkpoint_resumed_count"] = evaluated.size();
    output["tuning"]["precise_measurement_min_ms"] = 2000;
    output["tuning"]["precise_measurement_max_ms"] = 20000;
    output["tuning"]["precise_measurement_tolerance"] = 0.005;
    output["tuning"]["validation"] = "side_by_side_0.001";
    output["tuning"]["energy_objective"] = baselineUsable;

    output["runs"] = json::array();
    uint64_t runIndex = 0;

    for (const auto& sample : samples)
    {
        json runJson;
        runJson["index"] = runIndex++;
        runJson["configuration"] = sample.configuration;
        runJson["status"] = sample.status;
        runJson["objective"] = OptionalToJson(sample.objective);
        runJson["hwmon_window_ns"] = sample.hwmonWindowNs;
        runJson["vendor"] = MeasurementToJson(sample.vendor);
        runJson["hwmon"] = MeasurementToJson(sample.hwmon);
        output["runs"].push_back(std::move(runJson));
    }

    output["best"]["configuration"] = bestConfig;
    output["best"]["duration_ns"] = bestResult != nullptr ? bestDuration : 0.0;

    if (bestResult != nullptr && bestResult->HasObjectiveMetadata())
    {
        output["best"]["objective_name"] = bestResult->GetObjectiveMetadata().name;
        output["best"]["objective_score"] = bestResult->GetObjectiveMetadata().score;
    }
    else
    {
        output["best"]["objective_name"] = nullptr;
        output["best"]["objective_score"] = nullptr;
    }

    if (bestSample != nullptr)
    {
        output["best"]["vendor"] = MeasurementToJson(bestSample->vendor);
        output["best"]["hwmon"] = MeasurementToJson(bestSample->hwmon);
    }
    else
    {
        output["best"]["vendor"] = nullptr;
        output["best"]["hwmon"] = nullptr;
    }

    output["aggregate"] = MakeAggregate(aggregate);

    std::ofstream outputFile(outputPath);
    if (!outputFile.is_open())
    {
        std::cerr << "Power comparison output file could not be opened: " << outputPath << std::endl;
        return 1;
    }

    outputFile << output.dump(2) << std::endl;
    std::cout << "Power comparison results written to " << outputPath << std::endl;
    return 0;
}

#else

#include <iostream>

int main()
{
    std::cerr << "PowerBackendComparison requires KTT_POWER_USAGE_HWMON." << std::endl;
    return 1;
}

#endif
