#if defined(KTT_POWER_USAGE_LEVEL_ZERO)

#include <algorithm>
#include <chrono>
#include <limits>
#include <numeric>
#include <string>
#include <thread>

#include <Api/KttException.h>
#include <ComputeEngine/PowerMeasurement/LevelZero/LevelZeroPowerManager.h>
#include <Utility/Logger/Logger.h>
#include <Utility/Timer/Timer.h>

namespace ktt
{
namespace
{
const char* SysmanStatusName(const ze_result_t status)
{
    switch (status)
    {
        case ZE_RESULT_SUCCESS: return "ZE_RESULT_SUCCESS";
        case ZE_RESULT_ERROR_DEVICE_LOST: return "ZE_RESULT_ERROR_DEVICE_LOST";
        case ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY: return "ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY";
        case ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY: return "ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY";
        case ZE_RESULT_ERROR_DEVICE_REQUIRES_RESET: return "ZE_RESULT_ERROR_DEVICE_REQUIRES_RESET";
        case ZE_RESULT_ERROR_DEVICE_IN_LOW_POWER_STATE: return "ZE_RESULT_ERROR_DEVICE_IN_LOW_POWER_STATE";
        case ZE_RESULT_ERROR_INSUFFICIENT_PERMISSIONS: return "ZE_RESULT_ERROR_INSUFFICIENT_PERMISSIONS";
        case ZE_RESULT_ERROR_NOT_AVAILABLE: return "ZE_RESULT_ERROR_NOT_AVAILABLE";
        case ZE_RESULT_ERROR_DEPENDENCY_UNAVAILABLE: return "ZE_RESULT_ERROR_DEPENDENCY_UNAVAILABLE";
        case ZE_RESULT_ERROR_UNINITIALIZED: return "ZE_RESULT_ERROR_UNINITIALIZED";
        case ZE_RESULT_ERROR_UNSUPPORTED_VERSION: return "ZE_RESULT_ERROR_UNSUPPORTED_VERSION";
        case ZE_RESULT_ERROR_UNSUPPORTED_FEATURE: return "ZE_RESULT_ERROR_UNSUPPORTED_FEATURE";
        case ZE_RESULT_ERROR_INVALID_ENUMERATION: return "ZE_RESULT_ERROR_INVALID_ENUMERATION";
        case ZE_RESULT_ERROR_UNSUPPORTED_ENUMERATION: return "ZE_RESULT_ERROR_UNSUPPORTED_ENUMERATION";
        case ZE_RESULT_ERROR_UNKNOWN: return "ZE_RESULT_ERROR_UNKNOWN";
        default: return "unknown";
    }
}

void CheckSysmanStatus(const ze_result_t status, const std::string& function)
{
    if (status != ZE_RESULT_SUCCESS)
    {
        throw KttException(function + " failed with Level Zero Sysman status "
            + std::to_string(static_cast<uint32_t>(status)) + " (" + SysmanStatusName(status) + ")");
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

LevelZeroPowerManager::LevelZeroPowerManager(const OpenClContext&, const DeviceIndex device, const uint32_t samplingFrequency,
    const DeviceIdentity& identity) :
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
    // This backend only uses Sysman APIs. zesInit is independent of zeInit, and its
    // flags are currently reserved and must be zero.
    CheckSysmanStatus(zesInit(0), "zesInit");

    uint32_t driverCount = 0;
    CheckSysmanStatus(zesDriverGet(&driverCount, nullptr), "zesDriverGet");
    std::vector<zes_driver_handle_t> drivers(driverCount);
    if (driverCount > 0)
    {
        CheckSysmanStatus(zesDriverGet(&driverCount, drivers.data()), "zesDriverGet");
    }

    std::vector<zes_device_handle_t> devices;
    for (uint32_t driverIndex = 0; driverIndex < driverCount; ++driverIndex)
    {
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

    size_t selectedDevice = static_cast<size_t>(device);
    bool identityMatched = false;

    if (!identity.IsEmpty())
    {
        for (size_t i = 0; i < devices.size(); ++i)
        {
            DeviceIdentity candidate;

            if (identity.HasPciBdf())
            {
                zes_pci_properties_t pciProperties = {};
                pciProperties.stype = ZES_STRUCTURE_TYPE_PCI_PROPERTIES;

                if (zesDevicePciGetProperties(devices[i], &pciProperties) == ZE_RESULT_SUCCESS)
                {
                    candidate.pciBdf = FormatPciBdf(pciProperties.address.domain, pciProperties.address.bus,
                        pciProperties.address.device, pciProperties.address.function);
                }
            }

            if (identity.HasUuid())
            {
                zes_device_ext_properties_t extProperties = {};
                extProperties.stype = ZES_STRUCTURE_TYPE_DEVICE_EXT_PROPERTIES;
                zes_device_properties_t properties = {};
                properties.stype = ZES_STRUCTURE_TYPE_DEVICE_PROPERTIES;
                properties.pNext = &extProperties;

                if (zesDeviceGetProperties(devices[i], &properties) == ZE_RESULT_SUCCESS)
                {
                    candidate.uuid = FormatUuid(extProperties.uuid.id, ZES_MAX_UUID_SIZE);
                }
            }

            if (MatchesDeviceIdentity(identity, candidate))
            {
                selectedDevice = i;
                identityMatched = true;
                break;
            }
        }

        if (!identityMatched)
        {
            Logger::LogWarning("Level Zero Sysman: no device matched BDF '" + identity.pciBdf + "' or UUID '"
                + identity.uuid + "'; falling back to device index " + std::to_string(device));
        }
    }

    if (selectedDevice >= devices.size())
    {
        throw KttException("Level Zero Sysman device index is out of range");
    }
    m_Device = devices[selectedDevice];

    const auto powerDomains = Enumerate(m_Device, zesDeviceEnumPowerDomains, "zesDeviceEnumPowerDomains");
    if (!powerDomains.empty())
    {
        // Prefer a non-subdevice (card-level) power domain that has an energy counter.
        for (const auto domain : powerDomains)
        {
            zes_power_properties_t properties = {};
            properties.stype = ZES_STRUCTURE_TYPE_POWER_PROPERTIES;
            const auto propStatus = zesPowerGetProperties(domain, &properties);
            if (propStatus == ZE_RESULT_SUCCESS && properties.onSubdevice == 0)
            {
                zes_power_energy_counter_t energy = {};
                const auto energyStatus = zesPowerGetEnergyCounter(domain, &energy);
                if (energyStatus == ZE_RESULT_SUCCESS)
                {
                    m_PowerDomain = domain;
                    m_EnergyCounterAvailable = true;
                    break;
                }
            }
        }

        // Fallback: first domain with energy counter.
        if (m_PowerDomain == nullptr)
        {
            for (const auto domain : powerDomains)
            {
                zes_power_energy_counter_t energy = {};
                const auto energyStatus = zesPowerGetEnergyCounter(domain, &energy);
                if (energyStatus == ZE_RESULT_SUCCESS)
                {
                    m_PowerDomain = domain;
                    m_EnergyCounterAvailable = true;
                    break;
                }
            }
        }

        // Last resort: first domain.
        if (m_PowerDomain == nullptr)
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

LevelZeroPowerManager::~LevelZeroPowerManager()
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
}

void LevelZeroPowerManager::StartCollectionImpl()
{
    if (m_Future.valid())
    {
        throw KttException("Level Zero Sysman power collection is already running");
    }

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
            Logger::LogWarning(std::string("Level Zero Sysman could not read the starting energy counter: ")
                + exception.what());
        }
    }
    m_PreviousEnergyCounter.reset();
    m_PowerSamples.clear();
    m_TempSamples.clear();
    m_SMFreqSamples.clear();
    m_MemFreqSamples.clear();
    m_FanSpeedSamples.clear();
    m_FanSpeedPercentSamples.clear();
    m_StopFlag = false;
    m_Future = m_Pool.push([this]() { CollectPowerSamples(); });
}

void LevelZeroPowerManager::EndCollectionImpl()
{
    if (!m_Future.valid())
    {
        return;
    }

    m_StopFlag = true;
    m_Future.get();
    m_Future = std::future<void>();
    if (m_EnergyCounterAvailable)
    {
        try
        {
            m_EnergyEnd = GetTotalDeviceEnergy();
        }
        catch (const std::exception& exception)
        {
            Logger::LogWarning(std::string("Level Zero Sysman could not read the ending energy counter: ")
                + exception.what());
        }
    }
}

uint32_t LevelZeroPowerManager::GetPowerUsage() const
{
    Logger::LogDebug("Generating average power usage from number of samples: " + std::to_string(m_PowerSamples.size()));
    if (m_PowerSamples.empty())
    {
        return 0;
    }
    return static_cast<uint32_t>(std::accumulate(m_PowerSamples.cbegin(), m_PowerSamples.cend(), uint64_t(0)) /
        m_PowerSamples.size());
}

uint64_t LevelZeroPowerManager::GetTotalDeviceEnergy() const
{
    zes_power_energy_counter_t energy = {};
    CheckSysmanStatus(zesPowerGetEnergyCounter(m_PowerDomain, &energy), "zesPowerGetEnergyCounter");
    return energy.energy;
}

double LevelZeroPowerManager::GetTemperature() const
{
    if (m_TempSamples.empty()) return 0.0;
    return static_cast<double>(std::accumulate(m_TempSamples.cbegin(), m_TempSamples.cend(), uint64_t(0))) /
        m_TempSamples.size();
}

uint32_t LevelZeroPowerManager::GetSMFrequency() const
{
    if (m_SMFreqSamples.empty()) return 0;
    return static_cast<uint32_t>(std::accumulate(m_SMFreqSamples.cbegin(), m_SMFreqSamples.cend(), uint64_t(0)) /
        m_SMFreqSamples.size());
}

uint32_t LevelZeroPowerManager::GetMemoryFrequency() const
{
    if (m_MemFreqSamples.empty()) return 0;
    return static_cast<uint32_t>(std::accumulate(m_MemFreqSamples.cbegin(), m_MemFreqSamples.cend(), uint64_t(0)) /
        m_MemFreqSamples.size());
}

int32_t LevelZeroPowerManager::GetFanSpeed() const
{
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

    if (count == 0) return -1;
    return static_cast<int32_t>(sum / static_cast<int64_t>(count));
}

std::optional<double> LevelZeroPowerManager::GetFanSpeedPercent() const
{
    if (m_FanSpeedPercentSamples.empty())
    {
        return std::nullopt;
    }

    const double sum = std::accumulate(m_FanSpeedPercentSamples.cbegin(),
        m_FanSpeedPercentSamples.cend(), 0.0);
    return std::clamp(sum / static_cast<double>(m_FanSpeedPercentSamples.size()), 0.0, 100.0);
}

bool LevelZeroPowerManager::HasPowerData() const
{
    return !m_PowerSamples.empty();
}

bool LevelZeroPowerManager::HasTemperatureData() const
{
    return !m_TempSamples.empty();
}

bool LevelZeroPowerManager::HasSMFrequencyData() const
{
    return !m_SMFreqSamples.empty();
}

bool LevelZeroPowerManager::HasMemoryFrequencyData() const
{
    return !m_MemFreqSamples.empty();
}

bool LevelZeroPowerManager::HasFanSpeedData() const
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

bool LevelZeroPowerManager::HasEnergyCounter() const
{
    return m_EnergyCounterAvailable;
}

bool LevelZeroPowerManager::HasFunctionalSensors() const
{
    return m_HasFunctionalSensor || m_EnergyCounterAvailable;
}

std::optional<double> LevelZeroPowerManager::GetEnergyConsumption() const
{
    if (!m_EnergyStart.has_value() || !m_EnergyEnd.has_value() || m_EnergyEnd <= m_EnergyStart) return std::nullopt;
    return static_cast<double>(*m_EnergyEnd - *m_EnergyStart) / 1'000'000.0;
}

void LevelZeroPowerManager::CollectPowerSamples()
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

void LevelZeroPowerManager::CollectSample()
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
            Logger::LogDebug("zesTemperatureGetState failed with status " +
                std::to_string(static_cast<uint32_t>(status)) + "; skipping the sample");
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
            Logger::LogDebug("zesFrequencyGetState failed with status " +
                std::to_string(static_cast<uint32_t>(status)) + "; skipping the sample");
        }
    };
    collectFrequency(m_GpuFrequencyDomain, m_SMFreqSamples);
    collectFrequency(m_MemoryFrequencyDomain, m_MemFreqSamples);

    if (m_Fan != nullptr)
    {
        int32_t fanPercent = -1;
        const auto percentStatus = zesFanGetState(m_Fan, ZES_FAN_SPEED_UNITS_PERCENT, &fanPercent);
        if (percentStatus == ZE_RESULT_SUCCESS && fanPercent >= 0)
        {
            m_FanSpeedPercentSamples.push_back(std::clamp(static_cast<double>(fanPercent), 0.0, 100.0));
        }
        else if (IsUnsupported(percentStatus))
        {
            Logger::LogDebug("zesFanGetState (percent) unsupported on this device; fan percentage unavailable");
        }
        else if (percentStatus != ZE_RESULT_SUCCESS)
        {
            Logger::LogDebug("zesFanGetState (percent) failed with status " +
                std::to_string(static_cast<uint32_t>(percentStatus)) + "; skipping the sample");
        }

        int32_t fanRpm = -1;
        const auto rpmStatus = zesFanGetState(m_Fan, ZES_FAN_SPEED_UNITS_RPM, &fanRpm);
        if (rpmStatus == ZE_RESULT_SUCCESS && fanRpm >= 0)
        {
            m_FanSpeedSamples.push_back(fanRpm);
        }
        else if (IsUnsupported(rpmStatus))
        {
            Logger::LogDebug("zesFanGetState (RPM) unsupported on this device; fan RPM unavailable");
        }
        else if (rpmStatus != ZE_RESULT_SUCCESS)
        {
            Logger::LogDebug("zesFanGetState (RPM) failed with status " +
                std::to_string(static_cast<uint32_t>(rpmStatus)) + "; skipping the sample");
        }
    }

    if (!m_EnergyCounterAvailable) return;

    zes_power_energy_counter_t energy = {};
    const auto status = zesPowerGetEnergyCounter(m_PowerDomain, &energy);
    if (status != ZE_RESULT_SUCCESS)
    {
        if (!IsUnsupported(status))
        {
            Logger::LogDebug("zesPowerGetEnergyCounter failed with status " +
                std::to_string(static_cast<uint32_t>(status)) + "; skipping the sample");
        }
        return;
    }

    if (m_PreviousEnergyCounter.has_value())
    {
        const auto& previous = m_PreviousEnergyCounter.value();
        const bool timestampWrapped = energy.timestamp < previous.timestamp;
        const bool energyReset = energy.energy < previous.energy;
        const uint64_t timeDelta = energy.timestamp - previous.timestamp;

        if (!timestampWrapped && !energyReset && timeDelta > 0)
        {
            const double powerMilliwatts = static_cast<double>(energy.energy - previous.energy) *
                1'000.0 / static_cast<double>(timeDelta);

            if (powerMilliwatts >= 0.0 &&
                powerMilliwatts <= static_cast<double>(std::numeric_limits<uint32_t>::max()))
            {
                m_PowerSamples.push_back(static_cast<uint32_t>(powerMilliwatts));
                m_HasFunctionalSensor = true;
            }
        }
        else if (timestampWrapped || energyReset)
        {
            Logger::LogDebug("Level Zero energy counter discontinuity detected; restarting the interval");
        }
    }

    m_PreviousEnergyCounter = energy;
}

} // namespace ktt

#endif // KTT_POWER_USAGE_LEVEL_ZERO
