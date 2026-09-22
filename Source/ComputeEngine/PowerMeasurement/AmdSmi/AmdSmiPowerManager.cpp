#if defined(KTT_POWER_USAGE_ROCM)

#include <numeric>
#include <string>

#include <Api/KttException.h>
#include <ComputeEngine/PowerMeasurement/AmdSmi/AmdSmiPowerManager.h>
#include <Utility/Timer/Timer.h>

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
}

RocmPowerManager::RocmPowerManager(const OpenClContext& context, const DeviceIndex device, const uint32_t samplingFrequency) :
        m_context(context),
        m_Pool(1),
        m_StopFlag(true),
        m_SamplingInterval(CalculateSamplingInterval(samplingFrequency)),
        m_EnergyCounterResolution(0.0f),
        m_EnergyCounterAvailable(false),
        m_Initialized(false)
{
        // TODO: validate on real AMD hardware (device enumeration, power and
        // energy counter reads); so far only compile-tested, never executed.
        CheckAmdSmiStatus(amdsmi_init(AMDSMI_INIT_AMD_GPUS), "amdsmi_init");
        m_Initialized = true;
        struct ShutdownGuard
        {
                bool active = true;

                ~ShutdownGuard()
                {
                        if (active)
                        {
                                amdsmi_shut_down();
                        }
                }
        } shutdownGuard;

        uint32_t socketCount = 0;
        CheckAmdSmiStatus(amdsmi_get_socket_handles(&socketCount, nullptr), "amdsmi_get_socket_handles");
        std::vector<amdsmi_socket_handle> sockets(socketCount);
        CheckAmdSmiStatus(amdsmi_get_socket_handles(&socketCount, sockets.data()), "amdsmi_get_socket_handles");

        uint32_t currentDevice = 0;
        bool deviceFound = false;
        for (const auto socket : sockets)
        {
                uint32_t processorCount = 0;
                CheckAmdSmiStatus(amdsmi_get_processor_handles(socket, &processorCount, nullptr), "amdsmi_get_processor_handles");
                std::vector<amdsmi_processor_handle> processors(processorCount);
                CheckAmdSmiStatus(amdsmi_get_processor_handles(socket, &processorCount, processors.data()), "amdsmi_get_processor_handles");

                if (device < currentDevice + processorCount)
                {
                        m_Device = processors[device - currentDevice];
                        deviceFound = true;
                        break;
                }
                currentDevice += processorCount;
        }

        if (!deviceFound)
        {
                throw KttException("AMD-SMI device index is out of range");
        }

        uint64_t energy = 0;
        float resolution = 0.0f;
        uint64_t timestamp = 0;
        const auto energyStatus = amdsmi_get_energy_count(m_Device, &energy, &resolution, &timestamp);
        if (energyStatus == AMDSMI_STATUS_SUCCESS)
        {
                m_EnergyCounterAvailable = true;
                m_EnergyCounterResolution = resolution;
        }
        else if (!IsUnsupported(energyStatus))
        {
                CheckAmdSmiStatus(energyStatus, "amdsmi_get_energy_count");
        }

        m_PowerSamples.reserve(samplingFrequency);
        m_TempSamples.reserve(samplingFrequency);
        m_SMFreqSamples.reserve(samplingFrequency);
        m_MemFreqSamples.reserve(samplingFrequency);
        m_FanSpeedSamples.reserve(samplingFrequency);
        shutdownGuard.active = false;
}

RocmPowerManager::~RocmPowerManager()
{
        if (m_Future.valid())
        {
                m_StopFlag = true;
                m_Future.wait();
        }
        if (m_Initialized)
        {
                amdsmi_shut_down();
        }
}

void RocmPowerManager::StartCollection()
{
        if (m_Future.valid())
        {
                throw KttException("AMD-SMI power collection is already running");
        }

        m_EnergyStart.reset();
        m_EnergyEnd.reset();
        if (m_EnergyCounterAvailable)
        {
                m_EnergyStart = GetTotalDeviceEnergy();
        }

        m_PowerSamples.clear();
        m_TempSamples.clear();
        m_SMFreqSamples.clear();
        m_MemFreqSamples.clear();
        m_FanSpeedSamples.clear();
        m_StopFlag = false;
        m_Future = m_Pool.push([this]() { CollectPowerSamples(); });
}

void RocmPowerManager::EndCollection()
{
        if (!m_Future.valid())
        {
                return;
        }

        m_StopFlag = true;
        m_Future.get();
        if (m_EnergyCounterAvailable)
        {
                m_EnergyEnd = GetTotalDeviceEnergy();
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
        if (m_FanSpeedSamples.empty() || m_FanSpeedSamples.front() < 0)
        {
                return -1;
        }
        return static_cast<int32_t>(std::accumulate(m_FanSpeedSamples.cbegin(), m_FanSpeedSamples.cend(), int64_t(0)) /
                static_cast<int64_t>(m_FanSpeedSamples.size()));
}

bool RocmPowerManager::HasEnergyCounter() const
{
        return m_EnergyCounterAvailable;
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
        Timer timer;
        timer.Start();

        while (!m_StopFlag.load())
        {
                if (timer.GetCheckpointTime() < m_SamplingInterval)
                {
                        continue;
                }
                timer.Restart();

                amdsmi_power_info_t powerInfo = {};
                auto status = amdsmi_get_power_info(m_Device, &powerInfo);
                if (!IsUnsupported(status))
                {
                        CheckAmdSmiStatus(status, "amdsmi_get_power_info");
                        m_PowerSamples.push_back(powerInfo.current_socket_power);
                }

                int64_t temperature = 0;
                status = amdsmi_get_temp_metric(m_Device, AMDSMI_TEMPERATURE_TYPE_JUNCTION, AMDSMI_TEMP_CURRENT, &temperature);
                if (!IsUnsupported(status))
                {
                        CheckAmdSmiStatus(status, "amdsmi_get_temp_metric");
                        m_TempSamples.push_back(static_cast<uint32_t>(temperature / 1000));
                }

                amdsmi_frequencies_t frequencies = {};
                status = amdsmi_get_clk_freq(m_Device, AMDSMI_CLK_TYPE_GFX, &frequencies);
                if (!IsUnsupported(status))
                {
                        CheckAmdSmiStatus(status, "amdsmi_get_clk_freq");
                        m_SMFreqSamples.push_back(static_cast<uint32_t>(frequencies.current / 1'000'000));
                }
                status = amdsmi_get_clk_freq(m_Device, AMDSMI_CLK_TYPE_MEM, &frequencies);
                if (!IsUnsupported(status))
                {
                        CheckAmdSmiStatus(status, "amdsmi_get_clk_freq");
                        m_MemFreqSamples.push_back(static_cast<uint32_t>(frequencies.current / 1'000'000));
                }

                int64_t fanSpeed = 0;
                status = amdsmi_get_gpu_fan_speed(m_Device, 0, &fanSpeed);
                if (IsUnsupported(status))
                {
                        m_FanSpeedSamples.push_back(-1);
                }
                else
                {
                        CheckAmdSmiStatus(status, "amdsmi_get_gpu_fan_speed");
                        m_FanSpeedSamples.push_back(static_cast<int32_t>(fanSpeed));
                }
        }
        timer.Stop();
}

}

#endif // KTT_POWER_USAGE_ROCM
