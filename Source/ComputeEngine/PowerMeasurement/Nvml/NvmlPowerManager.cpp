#if defined(KTT_POWER_USAGE_NVML)

#include <algorithm>
#include <chrono>
#include <numeric>
#include <thread>

#include <Api/KttException.h>
#include <ComputeEngine/PowerMeasurement/Nvml/NvmlPowerManager.h>
#include <ComputeEngine/Cuda/CudaContext.h>
#include <ComputeEngine/Cuda/CudaUtility.h>
#include <Utility/Logger/Logger.h>

namespace ktt
{

namespace
{
bool IsUnsupported(const nvmlReturn_t status)
{
    return status == NVML_ERROR_NOT_SUPPORTED;
}

template <typename T>
double Average(const std::vector<T>& samples)
{
    if (samples.empty())
    {
        return 0.0;
    }

    return static_cast<double>(std::accumulate(samples.cbegin(), samples.cend(), uint64_t(0))) /
        static_cast<double>(samples.size());
}
} // namespace

NvmlPowerManager::NvmlPowerManager(const CudaContext& context, const DeviceIndex device, const uint32_t samplingFrequency,
    const DeviceIdentity& identity) :
    m_Context(context),
    m_Pool(1),
    m_StopFlag(true),
    m_SamplingInterval(static_cast<Nanoseconds>(1.0 / static_cast<double>(samplingFrequency) * 1'000'000'000.0)),
    m_EnergyCounterAvailable(false)
{
    if (samplingFrequency == 0)
    {
        throw KttException("NVML sampling frequency must be greater than zero");
    }

    CheckError(nvmlInit_v2(), "nvmlInit_v2");

    bool deviceSelected = false;

    if (identity.HasPciBdf())
    {
        const auto status = nvmlDeviceGetHandleByPciBusId_v2(identity.pciBdf.c_str(), &m_Device);

        if (status == NVML_SUCCESS)
        {
            deviceSelected = true;
        }
        else
        {
            Logger::LogWarning("NVML: no device matched PCI BDF '" + identity.pciBdf
                + "'; falling back to device index " + std::to_string(device));
        }
    }

    if (!deviceSelected)
    {
        CheckError(nvmlDeviceGetHandleByIndex(device, &m_Device), "nvmlDeviceGetHandleByIndex");
    }

    unsigned long long energy = 0;
    const auto energyStatus = nvmlDeviceGetTotalEnergyConsumption(m_Device, &energy);
    if (energyStatus == NVML_SUCCESS)
    {
        m_EnergyCounterAvailable = true;
    }
    else if (energyStatus != NVML_ERROR_NOT_SUPPORTED)
    {
        CheckError(energyStatus, "nvmlDeviceGetTotalEnergyConsumption");
    }

    m_PowerSamples.reserve(samplingFrequency);
    m_TempSamples.reserve(samplingFrequency);
    m_SMFreqSamples.reserve(samplingFrequency);
    m_MemFreqSamples.reserve(samplingFrequency);
    m_FanSpeedSamples.reserve(samplingFrequency);
    m_FanSpeedPercentSamples.reserve(samplingFrequency);
}

NvmlPowerManager::~NvmlPowerManager()
{
    m_StopFlag = true;

    if (m_Future.valid())
    {
        try
        {
            m_Future.get();
        }
        catch (const std::exception&)
        {
        }
    }

    try
    {
        CheckError(nvmlShutdown(), "nvmlShutdown");
    }
    catch (const std::exception&)
    {
    }
}

void NvmlPowerManager::StartCollectionImpl()
{
    m_Context.Synchronize();

    m_EnergyStart.reset();
    m_EnergyEnd.reset();

    if (m_EnergyCounterAvailable)
    {
        try
        {
            m_EnergyStart = GetTotalDeviceEnergy();
        }
        catch (const std::exception& exception)
        {
            Logger::LogWarning(std::string("NVML could not read the starting energy counter: ") + exception.what());
        }
    }

    m_PowerSamples.clear();
    m_TempSamples.clear();
    m_SMFreqSamples.clear();
    m_MemFreqSamples.clear();
    m_FanSpeedSamples.clear();
    m_FanSpeedPercentSamples.clear();
    m_StopFlag = false;

    m_Future = m_Pool.push([this]()
    {
        CollectPowerSamples();
    });
}

void NvmlPowerManager::EndCollectionImpl()
{
    m_Context.Synchronize();

    m_StopFlag = true;

    if (m_Future.valid())
    {
        m_Future.get();
        m_Future = std::future<void>();
    }

    if (m_EnergyCounterAvailable)
    {
        try
        {
            m_EnergyEnd = GetTotalDeviceEnergy();
        }
        catch (const std::exception& exception)
        {
            Logger::LogWarning(std::string("NVML could not read the ending energy counter: ") + exception.what());
        }
    }
}

uint32_t NvmlPowerManager::GetPowerUsage() const
{
    Logger::LogDebug("Generating average power usage from number of samples: " + std::to_string(m_PowerSamples.size()));

    if (m_PowerSamples.empty())
    {
        return 0;
    }

    const uint64_t sum = std::accumulate(m_PowerSamples.cbegin(), m_PowerSamples.cend(), uint64_t(0));
    return static_cast<uint32_t>(sum / m_PowerSamples.size());
}

uint64_t NvmlPowerManager::GetTotalDeviceEnergy() const
{
    m_Context.Synchronize();
    unsigned long long energy = 0;
    CheckError(nvmlDeviceGetTotalEnergyConsumption(m_Device, &energy), "nvmlDeviceGetTotalEnergyConsumption");
    return energy;
}

bool NvmlPowerManager::HasPowerData() const
{
    return !m_PowerSamples.empty();
}

bool NvmlPowerManager::HasTemperatureData() const
{
    return !m_TempSamples.empty();
}

bool NvmlPowerManager::HasSMFrequencyData() const
{
    return !m_SMFreqSamples.empty();
}

bool NvmlPowerManager::HasMemoryFrequencyData() const
{
    return !m_MemFreqSamples.empty();
}

bool NvmlPowerManager::HasFanSpeedData() const
{
    for (const auto sample : m_FanSpeedSamples)
    {
        if (sample >= 0)
        {
            return true;
        }
    }

    return false;
}

bool NvmlPowerManager::HasEnergyCounter() const
{
    return m_EnergyCounterAvailable;
}

bool NvmlPowerManager::HasFunctionalSensors() const
{
    return m_HasFunctionalSensor || m_EnergyCounterAvailable;
}

std::optional<double> NvmlPowerManager::GetEnergyConsumption() const
{
    if (!m_EnergyStart.has_value() || !m_EnergyEnd.has_value() || m_EnergyEnd.value() <= m_EnergyStart.value())
    {
        return std::nullopt;
    }

    return static_cast<double>(m_EnergyEnd.value() - m_EnergyStart.value()) / 1'000.0;
}

double NvmlPowerManager::GetTemperature() const
{
    Logger::LogDebug("Generating average temperatures from number of samples: " + std::to_string(m_TempSamples.size()));
    return Average(m_TempSamples);
}

uint32_t NvmlPowerManager::GetSMFrequency() const
{
    Logger::LogDebug("Generating average SM frequency from number of samples: " + std::to_string(m_SMFreqSamples.size()));
    return static_cast<uint32_t>(Average(m_SMFreqSamples));
}

uint32_t NvmlPowerManager::GetMemoryFrequency() const
{
    Logger::LogDebug("Generating average memory frequency from number of samples: " + std::to_string(m_MemFreqSamples.size()));
    return static_cast<uint32_t>(Average(m_MemFreqSamples));
}

int32_t NvmlPowerManager::GetFanSpeed() const
{
    Logger::LogDebug("Generating average fan speed from number of samples: " + std::to_string(m_FanSpeedSamples.size()));

    int64_t sum = 0;
    size_t count = 0;

    for (const auto sample : m_FanSpeedSamples)
    {
        if (sample >= 0)
        {
            sum += sample;
            ++count;
        }
    }

    if (count == 0)
    {
        return -1;
    }

    return static_cast<int32_t>(sum / static_cast<int64_t>(count));
}

std::optional<double> NvmlPowerManager::GetFanSpeedPercent() const
{
    if (m_FanSpeedPercentSamples.empty())
    {
        return std::nullopt;
    }

    return Average(m_FanSpeedPercentSamples);
}

void NvmlPowerManager::CollectPowerSamples()
{
    auto nextDeadline = std::chrono::steady_clock::now();

    while (!m_StopFlag.load())
    {
        CollectSample();
        nextDeadline += std::chrono::nanoseconds(m_SamplingInterval);

        const auto now = std::chrono::steady_clock::now();
        if (nextDeadline < now)
        {
            nextDeadline = now + std::chrono::nanoseconds(m_SamplingInterval);
        }

        std::this_thread::sleep_until(nextDeadline);
    }
}

void NvmlPowerManager::CollectSample()
{
    uint32_t power = 0;
    auto status = nvmlDeviceGetPowerUsage(m_Device, &power);

    if (status == NVML_SUCCESS)
    {
        m_PowerSamples.push_back(power);
        m_HasFunctionalSensor = true;
    }
    else if (!IsUnsupported(status))
    {
        Logger::LogDebug("nvmlDeviceGetPowerUsage failed with status " +
            std::to_string(static_cast<int>(status)) + "; skipping the sample");
    }

    uint32_t temperature = 0;
    status = nvmlDeviceGetTemperature(m_Device, NVML_TEMPERATURE_GPU, &temperature);
    if (status == NVML_SUCCESS)
    {
        m_TempSamples.push_back(temperature);
    }
    else if (!IsUnsupported(status))
    {
        Logger::LogDebug("nvmlDeviceGetTemperature failed with status " +
            std::to_string(static_cast<int>(status)) + "; skipping the sample");
    }

    uint32_t clock = 0;
    status = nvmlDeviceGetClockInfo(m_Device, NVML_CLOCK_SM, &clock);
    if (status == NVML_SUCCESS)
    {
        m_SMFreqSamples.push_back(clock);
    }
    else if (!IsUnsupported(status))
    {
        Logger::LogDebug("nvmlDeviceGetClockInfo(SM) failed with status " +
            std::to_string(static_cast<int>(status)) + "; skipping the sample");
    }

    status = nvmlDeviceGetClockInfo(m_Device, NVML_CLOCK_MEM, &clock);
    if (status == NVML_SUCCESS)
    {
        m_MemFreqSamples.push_back(clock);
    }
    else if (!IsUnsupported(status))
    {
        Logger::LogDebug("nvmlDeviceGetClockInfo(MEM) failed with status " +
            std::to_string(static_cast<int>(status)) + "; skipping the sample");
    }

    uint32_t fanPercent = 0;
    status = nvmlDeviceGetFanSpeed(m_Device, &fanPercent);
    if (status == NVML_SUCCESS)
    {
        m_FanSpeedPercentSamples.push_back(static_cast<double>(fanPercent));
    }
    else if (!IsUnsupported(status))
    {
        Logger::LogDebug("nvmlDeviceGetFanSpeed failed with status " +
            std::to_string(static_cast<int>(status)) + "; skipping the sample");
    }

    nvmlFanSpeedInfo_t fanInfo = {};
    fanInfo.version = nvmlFanSpeedInfo_v1;
    fanInfo.fan = 0;
    status = nvmlDeviceGetFanSpeedRPM(m_Device, &fanInfo);
    if (status == NVML_SUCCESS)
    {
        m_FanSpeedSamples.push_back(static_cast<int32_t>(fanInfo.speed));
    }
    else if (!IsUnsupported(status))
    {
        Logger::LogDebug("nvmlDeviceGetFanSpeedRPM failed with status " +
            std::to_string(static_cast<int>(status)) + "; skipping the sample");
    }
}

} // namespace ktt

#endif // KTT_POWER_USAGE_NVML
