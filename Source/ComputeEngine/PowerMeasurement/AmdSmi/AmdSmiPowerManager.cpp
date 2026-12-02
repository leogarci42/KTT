#if defined(KTT_POWER_USAGE_ROCM)

#include <algorithm>
#include <chrono>
#include <iterator>
#include <limits>
#include <numeric>
#include <string>
#include <thread>

#include <Api/KttException.h>
#include <ComputeEngine/PowerMeasurement/AmdSmi/AmdSmiPowerManager.h>
#include <Utility/Logger/Logger.h>

namespace ktt
{
namespace
{
void CheckAmdSmiStatus(const amdsmi_status_t status, const std::string& function)
{
        if (status != AMDSMI_STATUS_SUCCESS)
        {
                throw KttException(function + " failed with AMD-SMI status " + std::to_string(static_cast<int>(status)));
        }
}

bool IsUnsupported(const amdsmi_status_t status)
{
        return status == AMDSMI_STATUS_NOT_SUPPORTED;
}

Nanoseconds CalculateSamplingInterval(const uint32_t samplingFrequency)
{
        if (samplingFrequency == 0)
        {
                throw KttException("AMD-SMI sampling frequency must be greater than zero");
        }
        return static_cast<Nanoseconds>(1.0 / static_cast<double>(samplingFrequency) * 1'000'000'000.0);
}

std::optional<uint32_t> ReadPowerMilliwatts(const amdsmi_power_info_t& powerInfo)
{
        constexpr uint64_t maxWatts = 2000;
        uint64_t watts = 0;

        if (powerInfo.average_socket_power != 0 &&
                powerInfo.average_socket_power != std::numeric_limits<decltype(powerInfo.average_socket_power)>::max())
        {
                watts = powerInfo.average_socket_power;
        }
        else if (powerInfo.current_socket_power != 0 &&
                powerInfo.current_socket_power != std::numeric_limits<decltype(powerInfo.current_socket_power)>::max())
        {
                watts = powerInfo.current_socket_power;
        }
        else if (powerInfo.socket_power != 0 &&
                powerInfo.socket_power != std::numeric_limits<decltype(powerInfo.socket_power)>::max() &&
                powerInfo.socket_power <= maxWatts)
        {
                watts = powerInfo.socket_power;
        }

        if (watts == 0 || watts > maxWatts)
        {
                return std::nullopt;
        }

        return static_cast<uint32_t>(watts * 1000);
}

std::optional<uint32_t> ReadTemperatureCelsius(const int64_t rawTemperature)
{
        if (rawTemperature <= 0)
        {
                return std::nullopt;
        }

        const auto celsius = rawTemperature > 1000 ? rawTemperature / 1000 : rawTemperature;
        if (celsius <= 0 || celsius > 150)
        {
                return std::nullopt;
        }

        return static_cast<uint32_t>(celsius);
}

std::optional<uint32_t> ReadClockMhz(const amdsmi_frequencies_t& frequencies)
{
        if (frequencies.num_supported == 0 || frequencies.current >= frequencies.num_supported ||
                frequencies.current >= std::size(frequencies.frequency))
        {
                return std::nullopt;
        }

        const auto rawFrequency = frequencies.frequency[frequencies.current];
        if (rawFrequency == 0)
        {
                return std::nullopt;
        }

        const double clockMhz = rawFrequency > 1'000'000 ? static_cast<double>(rawFrequency) / 1'000'000.0 :
                static_cast<double>(rawFrequency);
        if (clockMhz <= 0.0 || clockMhz > 100'000.0)
        {
                return std::nullopt;
        }

        return static_cast<uint32_t>(clockMhz);
}

std::optional<double> CalculateFanPercent(const std::vector<int32_t>& levels, const uint64_t maxSpeed)
{
        int64_t sum = 0;
        size_t count = 0;
        for (const auto level : levels)
        {
                if (level >= 0)
                {
                        sum += level;
                        ++count;
                }
        }

        if (count == 0 || maxSpeed == 0)
        {
                return std::nullopt;
        }

        const double percent = static_cast<double>(sum) / static_cast<double>(count) /
                static_cast<double>(maxSpeed) * 100.0;
        return std::clamp(percent, 0.0, 100.0);
}
}

RocmPowerManager::RocmPowerManager(const OpenClContext& context, const DeviceIndex device, const uint32_t samplingFrequency,
        const DeviceIdentity& identity) :
        m_context(context),
        m_Device(nullptr),
        m_Pool(1),
        m_StopFlag(true),
        m_SamplingInterval(CalculateSamplingInterval(samplingFrequency)),
        m_EnergyCounterResolution(0.0f),
        m_FanSpeedMax(AMDSMI_MAX_FAN_SPEED),
        m_EnergyCounterAvailable(false),
        m_Initialized(false)
{
        CheckAmdSmiStatus(amdsmi_init(AMDSMI_INIT_AMD_GPUS), "amdsmi_init");
        m_Initialized = true;
        struct ShutdownGuard
        {
                bool active = true;

                ~ShutdownGuard()
                {
                        if (active)
                                amdsmi_shut_down();
                }
        } shutdownGuard;

        uint32_t socketCount = 0;
        CheckAmdSmiStatus(amdsmi_get_socket_handles(&socketCount, nullptr), "amdsmi_get_socket_handles");
        std::vector<amdsmi_socket_handle> sockets(socketCount);
        CheckAmdSmiStatus(amdsmi_get_socket_handles(&socketCount, sockets.data()), "amdsmi_get_socket_handles");

        uint32_t currentDevice = 0;
        bool deviceFound = false;
        bool identityMatched = false;
        amdsmi_processor_handle indexedDevice = nullptr;
        const bool hasIdentity = !identity.IsEmpty();

        for (const auto socket : sockets)
        {
                uint32_t processorCount = 0;
                CheckAmdSmiStatus(amdsmi_get_processor_handles(socket, &processorCount, nullptr), "amdsmi_get_processor_handles");
                std::vector<amdsmi_processor_handle> processors(processorCount);
                CheckAmdSmiStatus(amdsmi_get_processor_handles(socket, &processorCount, processors.data()), "amdsmi_get_processor_handles");

                for (const auto processor : processors)
                {
                        processor_type_t processorType;
                        const auto typeStatus = amdsmi_get_processor_type(processor, &processorType);
                        if (typeStatus != AMDSMI_STATUS_SUCCESS || processorType != AMDSMI_PROCESSOR_TYPE_AMD_GPU)
                        {
                                continue;
                        }

                        if (device == currentDevice)
                        {
                                indexedDevice = processor;
                        }

                        if (hasIdentity)
                        {
                                DeviceIdentity candidate;

                                if (identity.HasPciBdf())
                                {
                                        amdsmi_bdf_t bdf = {};
                                        if (amdsmi_get_gpu_device_bdf(processor, &bdf) == AMDSMI_STATUS_SUCCESS)
                                        {
                                                candidate.pciBdf = FormatPciBdf(
                                                        static_cast<uint32_t>(bdf.domain_number),
                                                        static_cast<uint32_t>(bdf.bus_number),
                                                        static_cast<uint32_t>(bdf.device_number),
                                                        static_cast<uint32_t>(bdf.function_number));
                                        }
                                }

                                if (identity.HasUuid())
                                {
                                        char uuid[AMDSMI_GPU_UUID_SIZE] = {};
                                        unsigned int uuidLength = AMDSMI_GPU_UUID_SIZE;
                                        if (amdsmi_get_gpu_device_uuid(processor, &uuidLength, uuid) == AMDSMI_STATUS_SUCCESS)
                                        {
                                                candidate.uuid = NormalizeUuid(uuid);
                                        }
                                }

                                if (MatchesDeviceIdentity(identity, candidate))
                                {
                                        m_Device = processor;
                                        deviceFound = true;
                                        identityMatched = true;
                                        break;
                                }
                        }
                        else if (device == currentDevice)
                        {
                                m_Device = processor;
                                deviceFound = true;
                                break;
                        }

                        ++currentDevice;
                }

                if (deviceFound)
                {
                        break;
                }
        }

        if (!deviceFound && hasIdentity && indexedDevice != nullptr)
        {
                Logger::LogWarning("AMD-SMI: no device matched BDF '" + identity.pciBdf + "' or UUID '"
                        + identity.uuid + "'; falling back to device index " + std::to_string(device));
                m_Device = indexedDevice;
                deviceFound = true;
        }

        if (!deviceFound)
        {
                throw KttException("AMD-SMI device index is out of range");
        }
        (void)identityMatched;

        uint64_t energy = 0;
        float resolution = 0.0f;
        uint64_t timestamp = 0;
        const auto energyStatus = amdsmi_get_energy_count(m_Device, &energy, &resolution, &timestamp);
        if (energyStatus == AMDSMI_STATUS_SUCCESS && resolution > 0.0f)
        {
                m_EnergyCounterAvailable = true;
                m_EnergyCounterResolution = resolution;
        }
        else if (energyStatus != AMDSMI_STATUS_SUCCESS && !IsUnsupported(energyStatus))
        {
                CheckAmdSmiStatus(energyStatus, "amdsmi_get_energy_count");
        }

        uint64_t fanSpeedMax = 0;
        if (amdsmi_get_gpu_fan_speed_max(m_Device, 0, &fanSpeedMax) == AMDSMI_STATUS_SUCCESS && fanSpeedMax > 0)
        {
                m_FanSpeedMax = fanSpeedMax;
        }

        m_PowerSamples.reserve(samplingFrequency);
        m_TempSamples.reserve(samplingFrequency);
        m_SMFreqSamples.reserve(samplingFrequency);
        m_MemFreqSamples.reserve(samplingFrequency);
        m_FanSpeedSamples.reserve(samplingFrequency);
        m_FanSpeedLevelSamples.reserve(samplingFrequency);
        shutdownGuard.active = false;
}

RocmPowerManager::~RocmPowerManager()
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

        if (m_Initialized)
        {
                amdsmi_shut_down();
        }
}

void RocmPowerManager::StartCollectionImpl()
{
        if (m_Future.valid())
        {
                throw KttException("AMD-SMI power collection is already running");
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
                        Logger::LogWarning(std::string("AMD-SMI could not read the starting energy counter: ")
                                + exception.what());
                }
        }

        m_PowerSamples.clear();
        m_TempSamples.clear();
        m_SMFreqSamples.clear();
        m_MemFreqSamples.clear();
        m_FanSpeedSamples.clear();
        m_FanSpeedLevelSamples.clear();
        m_StopFlag = false;
        m_Future = m_Pool.push([this]() { CollectPowerSamples(); });
}

void RocmPowerManager::EndCollectionImpl()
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
                        Logger::LogWarning(std::string("AMD-SMI could not read the ending energy counter: ")
                                + exception.what());
                }
        }
}

uint32_t RocmPowerManager::GetPowerUsage() const
{
        if (m_PowerSamples.empty())
        {
                return 0;
        }
        return static_cast<uint32_t>(std::accumulate(m_PowerSamples.cbegin(), m_PowerSamples.cend(), uint64_t(0)) /
                m_PowerSamples.size());
}

uint64_t RocmPowerManager::GetTotalDeviceEnergy() const
{
        uint64_t energy = 0;
        float resolution = 0.0f;
        uint64_t timestamp = 0;
        CheckAmdSmiStatus(amdsmi_get_energy_count(m_Device, &energy, &resolution, &timestamp), "amdsmi_get_energy_count");
        return energy;
}

double RocmPowerManager::GetTemperature() const
{
        if (m_TempSamples.empty())
        {
                return 0.0;
        }
        return static_cast<double>(std::accumulate(m_TempSamples.cbegin(), m_TempSamples.cend(), uint64_t(0))) /
                static_cast<double>(m_TempSamples.size());
}

uint32_t RocmPowerManager::GetSMFrequency() const
{
        if (m_SMFreqSamples.empty())
        {
                return 0;
        }
        return static_cast<uint32_t>(std::accumulate(m_SMFreqSamples.cbegin(), m_SMFreqSamples.cend(), uint64_t(0)) /
                m_SMFreqSamples.size());
}

uint32_t RocmPowerManager::GetMemoryFrequency() const
{
        if (m_MemFreqSamples.empty())
        {
                return 0;
        }
        return static_cast<uint32_t>(std::accumulate(m_MemFreqSamples.cbegin(), m_MemFreqSamples.cend(), uint64_t(0)) /
                m_MemFreqSamples.size());
}

int32_t RocmPowerManager::GetFanSpeed() const
{
        int64_t sum = 0;
        size_t count = 0;
        for (const auto fanSpeed : m_FanSpeedSamples)
        {
                if (fanSpeed >= 0)
                {
                        sum += fanSpeed;
                        ++count;
                }
        }

        if (count == 0)
        {
                return -1;
        }

        return static_cast<int32_t>(sum / static_cast<int64_t>(count));
}

std::optional<double> RocmPowerManager::GetFanSpeedPercent() const
{
        return CalculateFanPercent(m_FanSpeedLevelSamples, m_FanSpeedMax);
}

bool RocmPowerManager::HasPowerData() const
{
        return !m_PowerSamples.empty();
}

bool RocmPowerManager::HasTemperatureData() const
{
        return !m_TempSamples.empty();
}

bool RocmPowerManager::HasSMFrequencyData() const
{
        return !m_SMFreqSamples.empty();
}

bool RocmPowerManager::HasMemoryFrequencyData() const
{
        return !m_MemFreqSamples.empty();
}

bool RocmPowerManager::HasFanSpeedData() const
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

bool RocmPowerManager::HasEnergyCounter() const
{
        return m_EnergyCounterAvailable;
}

bool RocmPowerManager::HasFunctionalSensors() const
{
        // Only power samples and a working energy counter count: temperature,
        // clocks and fan may answer on GPUs whose power queries are unsupported
        // (e.g. Vega answering thermal but NOT_SUPPORTED on power), and those
        // must still fall back instead of green-lighting empty power data.
        // Counter availability alone counts so idle GPUs are not misjudged.
        return m_HasFunctionalSensor || m_EnergyCounterAvailable;
}

std::optional<double> RocmPowerManager::GetEnergyConsumption() const
{
        if (!m_EnergyStart.has_value() || !m_EnergyEnd.has_value() || m_EnergyEnd.value() <= m_EnergyStart.value())
        {
                return std::nullopt;
        }
        return static_cast<double>(m_EnergyEnd.value() - m_EnergyStart.value()) * m_EnergyCounterResolution / 1'000'000.0;
}

void RocmPowerManager::CollectPowerSamples()
{
        auto nextDeadline = std::chrono::steady_clock::now();

        while (!m_StopFlag.load())
        {
                amdsmi_power_info_t powerInfo = {};
                auto status = amdsmi_get_power_info(m_Device, &powerInfo);
                if (status == AMDSMI_STATUS_SUCCESS)
                {
                        const auto powerMilliwatts = ReadPowerMilliwatts(powerInfo);
                        if (powerMilliwatts.has_value())
                        {
                                m_PowerSamples.push_back(powerMilliwatts.value());
                                m_HasFunctionalSensor = true;
                        }
                }
                else if (!IsUnsupported(status))
                {
                        Logger::LogDebug("amdsmi_get_power_info failed with status " +
                                std::to_string(static_cast<int>(status)) + "; skipping the sample");
                }

                int64_t temperature = 0;
                status = amdsmi_get_temp_metric(m_Device, AMDSMI_TEMPERATURE_TYPE_JUNCTION, AMDSMI_TEMP_CURRENT, &temperature);
                if (status == AMDSMI_STATUS_NOT_SUPPORTED)
                {
                        status = amdsmi_get_temp_metric(m_Device, AMDSMI_TEMPERATURE_TYPE_EDGE, AMDSMI_TEMP_CURRENT, &temperature);
                }
                if (status == AMDSMI_STATUS_SUCCESS)
                {
                        const auto temperatureCelsius = ReadTemperatureCelsius(temperature);
                        if (temperatureCelsius.has_value())
                        {
                                m_TempSamples.push_back(temperatureCelsius.value());
                        }
                }
                else if (!IsUnsupported(status))
                {
                        Logger::LogDebug("amdsmi_get_temp_metric failed with status " +
                                std::to_string(static_cast<int>(status)) + "; skipping the sample");
                }

                amdsmi_frequencies_t frequencies = {};
                status = amdsmi_get_clk_freq(m_Device, AMDSMI_CLK_TYPE_GFX, &frequencies);
                if (status == AMDSMI_STATUS_SUCCESS)
                {
                        const auto clockMhz = ReadClockMhz(frequencies);
                        if (clockMhz.has_value())
                        {
                                m_SMFreqSamples.push_back(clockMhz.value());
                        }
                }
                else if (!IsUnsupported(status))
                {
                        Logger::LogDebug("amdsmi_get_clk_freq(GFX) failed with status " +
                                std::to_string(static_cast<int>(status)) + "; skipping the sample");
                }

                frequencies = {};
                status = amdsmi_get_clk_freq(m_Device, AMDSMI_CLK_TYPE_MEM, &frequencies);
                if (status == AMDSMI_STATUS_SUCCESS)
                {
                        const auto clockMhz = ReadClockMhz(frequencies);
                        if (clockMhz.has_value())
                        {
                                m_MemFreqSamples.push_back(clockMhz.value());
                        }
                }
                else if (!IsUnsupported(status))
                {
                        Logger::LogDebug("amdsmi_get_clk_freq(MEM) failed with status " +
                                std::to_string(static_cast<int>(status)) + "; skipping the sample");
                }

                int64_t fanSpeed = 0;
                status = amdsmi_get_gpu_fan_rpms(m_Device, 0, &fanSpeed);
                if (status == AMDSMI_STATUS_SUCCESS)
                {
                        if (fanSpeed >= 0)
                        {
                                m_FanSpeedSamples.push_back(static_cast<int32_t>(fanSpeed));
                        }
                }
                else if (!IsUnsupported(status))
                {
                        Logger::LogDebug("amdsmi_get_gpu_fan_rpms failed with status " +
                                std::to_string(static_cast<int>(status)) + "; skipping the sample");
                }

                int64_t fanLevel = 0;
                status = amdsmi_get_gpu_fan_speed(m_Device, 0, &fanLevel);
                if (status == AMDSMI_STATUS_SUCCESS)
                {
                        if (fanLevel >= 0)
                        {
                                m_FanSpeedLevelSamples.push_back(static_cast<int32_t>(fanLevel));
                        }
                }
                else if (!IsUnsupported(status))
                {
                        Logger::LogDebug("amdsmi_get_gpu_fan_speed failed with status " +
                                std::to_string(static_cast<int>(status)) + "; skipping the sample");
                }

                nextDeadline += std::chrono::nanoseconds(m_SamplingInterval);
                const auto now = std::chrono::steady_clock::now();
                if (nextDeadline < now)
                {
                        nextDeadline = now + std::chrono::nanoseconds(m_SamplingInterval);
                }

                std::this_thread::sleep_until(nextDeadline);
        }
}

}

#endif // KTT_POWER_USAGE_ROCM
