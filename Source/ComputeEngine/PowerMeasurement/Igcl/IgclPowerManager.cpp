#if defined(KTT_POWER_USAGE_IGCL)

#include <limits>
#include <numeric>
#include <string>

#include <Api/KttException.h>
#include <ComputeEngine/PowerMeasurement/Igcl/IgclPowerManager.h>
#include <Utility/Logger/Logger.h>
#include <Utility/Timer/Timer.h>

namespace ktt
{
namespace
{
void CheckSysmanStatus(const ze_result_t status, const std::string& function)
{
    if (status != ZE_RESULT_SUCCESS)
    {
        throw KttException(function + " failed with Level Zero Sysman status " +
            std::to_string(static_cast<uint32_t>(status)));
    }
}

bool IsUnsupported(const ze_result_t status)
{
    return status == ZE_RESULT_ERROR_UNSUPPORTED_FEATURE || status == ZE_RESULT_ERROR_UNSUPPORTED_ENUMERATION;
}

Nanoseconds CalculateSamplingInterval(const uint32_t samplingFrequency)
{
    if (samplingFrequency == 0)
    {
        throw KttException("Level Zero Sysman sampling frequency must be greater than zero");
    }
    return static_cast<Nanoseconds>(1.0 / static_cast<double>(samplingFrequency) * 1'000'000'000.0);
}

template <typename Handle>
std::vector<Handle> Enumerate(const zes_device_handle_t device,
    ze_result_t (*enumerate)(zes_device_handle_t, uint32_t*, Handle*), const std::string& function)
{
    uint32_t count = 0;
    CheckSysmanStatus(enumerate(device, &count, nullptr), function);
    std::vector<Handle> handles(count);
    if (count > 0)
    {
        CheckSysmanStatus(enumerate(device, &count, handles.data()), function);
        handles.resize(count);
    }
    return handles;
}
} // namespace

IgclPowerManager::IgclPowerManager(const OpenClContext&, const DeviceIndex device, const uint32_t samplingFrequency) :
    m_Device(nullptr),
    m_PowerDomain(nullptr),
    m_TemperatureSensor(nullptr),
    m_GpuFrequencyDomain(nullptr),
    m_MemoryFrequencyDomain(nullptr),
    m_Fan(nullptr),
    m_Pool(1),
    m_StopFlag(true),
    m_SamplingInterval(CalculateSamplingInterval(samplingFrequency)),
    m_EnergyCounterAvailable(false)
{
    // NOTE: GPU drivers are required here; VPU_ONLY would skip them and fail
    // with UNINITIALIZED on GPU-only systems.
    // TODO: validate live readings against Intel hardware with working Sysman
    // power domains; so far only the graceful-failure path has been exercised.
    CheckSysmanStatus(zeInit(ZE_INIT_FLAG_GPU_ONLY), "zeInit");
    CheckSysmanStatus(zesInit(ZE_INIT_FLAG_GPU_ONLY), "zesInit");

    uint32_t driverCount = 0;
    CheckSysmanStatus(zesDriverGet(&driverCount, nullptr), "zesDriverGet");

    std::vector<zes_device_handle_t> devices;
    for (uint32_t driverIndex = 0; driverIndex < driverCount; ++driverIndex)
    {
        std::vector<zes_driver_handle_t> drivers(driverCount);
        CheckSysmanStatus(zesDriverGet(&driverCount, drivers.data()), "zesDriverGet");

        uint32_t deviceCount = 0;
        CheckSysmanStatus(zesDeviceGet(drivers[driverIndex], &deviceCount, nullptr), "zesDeviceGet");
        std::vector<zes_device_handle_t> driverDevices(deviceCount);
        if (deviceCount > 0)
        {
            CheckSysmanStatus(zesDeviceGet(drivers[driverIndex], &deviceCount, driverDevices.data()), "zesDeviceGet");
            driverDevices.resize(deviceCount);
            devices.insert(devices.end(), driverDevices.begin(), driverDevices.end());
        }
    }

    if (device >= devices.size())
    {
        throw KttException("Level Zero Sysman device index is out of range");
    }
    m_Device = devices[device];

    const auto powerDomains = Enumerate(m_Device, zesDeviceEnumPowerDomains, "zesDeviceEnumPowerDomains");
    if (!powerDomains.empty())
    {
        m_PowerDomain = powerDomains.front();
        zes_power_energy_counter_t energy = {};
        const auto energyStatus = zesPowerGetEnergyCounter(m_PowerDomain, &energy);
        if (energyStatus == ZE_RESULT_SUCCESS)
        {
            m_EnergyCounterAvailable = true;
        }
        else if (!IsUnsupported(energyStatus))
        {
            CheckSysmanStatus(energyStatus, "zesPowerGetEnergyCounter");
        }
    }

    const auto temperatureSensors = Enumerate(m_Device, zesDeviceEnumTemperatureSensors, "zesDeviceEnumTemperatureSensors");
    for (const auto sensor : temperatureSensors)
    {
        zes_temp_properties_t properties = {};
        properties.stype = ZES_STRUCTURE_TYPE_TEMP_PROPERTIES;
        CheckSysmanStatus(zesTemperatureGetProperties(sensor, &properties), "zesTemperatureGetProperties");
        if (properties.type == ZES_TEMP_SENSORS_GPU || properties.type == ZES_TEMP_SENSORS_GLOBAL)
        {
            m_TemperatureSensor = sensor;
            break;
        }
    }

    const auto frequencyDomains = Enumerate(m_Device, zesDeviceEnumFrequencyDomains, "zesDeviceEnumFrequencyDomains");
    for (const auto frequencyDomain : frequencyDomains)
    {
        zes_freq_properties_t properties = {};
        properties.stype = ZES_STRUCTURE_TYPE_FREQ_PROPERTIES;
        CheckSysmanStatus(zesFrequencyGetProperties(frequencyDomain, &properties), "zesFrequencyGetProperties");
        if (properties.type == ZES_FREQ_DOMAIN_GPU)
        {
            m_GpuFrequencyDomain = frequencyDomain;
        }
        else if (properties.type == ZES_FREQ_DOMAIN_MEMORY)
        {
            m_MemoryFrequencyDomain = frequencyDomain;
        }
    }

    const auto fans = Enumerate(m_Device, zesDeviceEnumFans, "zesDeviceEnumFans");
    if (!fans.empty())
    {
        m_Fan = fans.front();
    }

    m_PowerSamples.reserve(samplingFrequency);
    m_TempSamples.reserve(samplingFrequency);
    m_SMFreqSamples.reserve(samplingFrequency);
    m_MemFreqSamples.reserve(samplingFrequency);
    m_FanSpeedSamples.reserve(samplingFrequency);
}

IgclPowerManager::~IgclPowerManager()
{
    if (m_Future.valid())
    {
        m_StopFlag = true;
        m_Future.wait();
    }
}

void IgclPowerManager::StartCollection()
{
    if (m_Future.valid())
    {
        throw KttException("Level Zero Sysman power collection is already running");
    }

    m_EnergyStart = m_EnergyCounterAvailable ? std::optional<uint64_t>(GetTotalDeviceEnergy()) : std::nullopt;
    m_EnergyEnd.reset();
    m_PreviousEnergyCounter.reset();
    m_PowerSamples.clear();
    m_TempSamples.clear();
    m_SMFreqSamples.clear();
    m_MemFreqSamples.clear();
    m_FanSpeedSamples.clear();
    m_StopFlag = false;
    m_Future = m_Pool.push([this]() { CollectPowerSamples(); });
}

void IgclPowerManager::EndCollection()
{
    if (!m_Future.valid())
    {
        return;
    }

    m_StopFlag = true;
    m_Future.get();
    m_EnergyEnd = m_EnergyCounterAvailable ? std::optional<uint64_t>(GetTotalDeviceEnergy()) : std::nullopt;
}

uint32_t IgclPowerManager::GetPowerUsage() const
{
    Logger::LogDebug("Generating average power usage from number of samples: " + std::to_string(m_PowerSamples.size()));
    if (m_PowerSamples.empty())
    {
        return 0;
    }
    return static_cast<uint32_t>(std::accumulate(m_PowerSamples.cbegin(), m_PowerSamples.cend(), uint64_t(0)) /
        m_PowerSamples.size());
}

uint64_t IgclPowerManager::GetTotalDeviceEnergy() const
{
    zes_power_energy_counter_t energy = {};
    CheckSysmanStatus(zesPowerGetEnergyCounter(m_PowerDomain, &energy), "zesPowerGetEnergyCounter");
    return energy.energy;
}

double IgclPowerManager::GetTemperature() const
{
    if (m_TempSamples.empty()) return 0.0;
    return static_cast<double>(std::accumulate(m_TempSamples.cbegin(), m_TempSamples.cend(), uint64_t(0))) /
        m_TempSamples.size();
}

uint32_t IgclPowerManager::GetSMFrequency() const
{
    if (m_SMFreqSamples.empty()) return 0;
    return static_cast<uint32_t>(std::accumulate(m_SMFreqSamples.cbegin(), m_SMFreqSamples.cend(), uint64_t(0)) /
        m_SMFreqSamples.size());
}

uint32_t IgclPowerManager::GetMemoryFrequency() const
{
    if (m_MemFreqSamples.empty()) return 0;
    return static_cast<uint32_t>(std::accumulate(m_MemFreqSamples.cbegin(), m_MemFreqSamples.cend(), uint64_t(0)) /
        m_MemFreqSamples.size());
}

int32_t IgclPowerManager::GetFanSpeed() const
{
    if (m_FanSpeedSamples.empty() || m_FanSpeedSamples.front() < 0) return -1;
    return static_cast<int32_t>(std::accumulate(m_FanSpeedSamples.cbegin(), m_FanSpeedSamples.cend(), int64_t(0)) /
        static_cast<int64_t>(m_FanSpeedSamples.size()));
}

bool IgclPowerManager::HasEnergyCounter() const
{
    return m_EnergyCounterAvailable;
}

std::optional<double> IgclPowerManager::GetEnergyConsumption() const
{
    if (!m_EnergyStart.has_value() || !m_EnergyEnd.has_value() || m_EnergyEnd <= m_EnergyStart) return std::nullopt;
    return static_cast<double>(*m_EnergyEnd - *m_EnergyStart) / 1'000'000.0;
}

void IgclPowerManager::CollectPowerSamples()
{
    CollectSample();
    Timer timer;
    timer.Start();
    while (!m_StopFlag.load())
    {
        if (timer.GetCheckpointTime() >= m_SamplingInterval)
        {
            timer.Restart();
            CollectSample();
        }
    }
    timer.Stop();
}

void IgclPowerManager::CollectSample()
{
    if (m_TemperatureSensor != nullptr)
    {
        double temperature = 0.0;
        const auto status = zesTemperatureGetState(m_TemperatureSensor, &temperature);
        if (status == ZE_RESULT_SUCCESS && temperature >= 0.0)
        {
            m_TempSamples.push_back(static_cast<uint32_t>(temperature));
        }
        else if (!IsUnsupported(status))
        {
            CheckSysmanStatus(status, "zesTemperatureGetState");
        }
    }

    const auto collectFrequency = [this](const zes_freq_handle_t domain, std::vector<uint32_t>& samples)
    {
        if (domain == nullptr)
        {
            return;
        }

        zes_freq_state_t state = {};
        state.stype = ZES_STRUCTURE_TYPE_FREQ_STATE;
        const auto status = zesFrequencyGetState(domain, &state);
        if (status == ZE_RESULT_SUCCESS && state.actual >= 0.0)
        {
            samples.push_back(static_cast<uint32_t>(state.actual));
        }
        else if (!IsUnsupported(status))
        {
            CheckSysmanStatus(status, "zesFrequencyGetState");
        }
    };
    collectFrequency(m_GpuFrequencyDomain, m_SMFreqSamples);
    collectFrequency(m_MemoryFrequencyDomain, m_MemFreqSamples);

    if (m_Fan == nullptr)
    {
        m_FanSpeedSamples.push_back(-1);
    }
    else
    {
        int32_t fanSpeed = -1;
        const auto status = zesFanGetState(m_Fan, ZES_FAN_SPEED_UNITS_PERCENT, &fanSpeed);
        if (status == ZE_RESULT_SUCCESS)
        {
            m_FanSpeedSamples.push_back(fanSpeed);
        }
        else if (IsUnsupported(status))
        {
            m_FanSpeedSamples.push_back(-1);
        }
        else
        {
            CheckSysmanStatus(status, "zesFanGetState");
        }
    }

    if (!m_EnergyCounterAvailable) return;

    zes_power_energy_counter_t energy = {};
    CheckSysmanStatus(zesPowerGetEnergyCounter(m_PowerDomain, &energy), "zesPowerGetEnergyCounter");
    if (m_PreviousEnergyCounter.has_value() && energy.timestamp > m_PreviousEnergyCounter->timestamp &&
        energy.energy >= m_PreviousEnergyCounter->energy)
    {
        const uint64_t energyDelta = energy.energy - m_PreviousEnergyCounter->energy;
        const uint64_t timeDelta = energy.timestamp - m_PreviousEnergyCounter->timestamp;
        m_PowerSamples.push_back(static_cast<uint32_t>(energyDelta * 1'000ULL / timeDelta));
    }
    m_PreviousEnergyCounter = energy;
}

} // namespace ktt

#endif // KTT_POWER_USAGE_IGCL
