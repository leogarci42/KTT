#pragma once

#if defined(KTT_POWER_USAGE_IGCL)

#include <atomic>
#include <cstdint>
#include <future>
#include <optional>
#include <vector>

#include <ctpl_stl.h>
#include <level_zero/zes_api.h>

#include <ComputeEngine/Power/EnergyTracker.h>
#include <KttTypes.h>

namespace ktt
{

class OpenClContext;

class IgclPowerManager final : public EnergyTracker
{
public:
    explicit IgclPowerManager(const OpenClContext& context, DeviceIndex device, uint32_t samplingFrequency = 100);
    ~IgclPowerManager();

    void StartCollection() override;
    void EndCollection() override;
    uint32_t GetPowerUsage() const override;
    uint64_t GetTotalDeviceEnergy() const;
    double GetTemperature() const override;
    uint32_t GetSMFrequency() const override;
    uint32_t GetMemoryFrequency() const override;
    int32_t GetFanSpeed() const override;
    bool HasEnergyCounter() const override;
    std::optional<double> GetEnergyConsumption() const override;

private:
    zes_device_handle_t m_Device;
    zes_pwr_handle_t m_PowerDomain;
    zes_temp_handle_t m_TemperatureSensor;
    zes_freq_handle_t m_GpuFrequencyDomain;
    zes_freq_handle_t m_MemoryFrequencyDomain;
    zes_fan_handle_t m_Fan;
    ctpl::thread_pool m_Pool;
    std::future<void> m_Future;
    std::atomic<bool> m_StopFlag;
    std::vector<uint32_t> m_PowerSamples;
    std::vector<uint32_t> m_TempSamples;
    std::vector<uint32_t> m_SMFreqSamples;
    std::vector<uint32_t> m_MemFreqSamples;
    std::vector<int32_t> m_FanSpeedSamples;
    Nanoseconds m_SamplingInterval;
    std::optional<uint64_t> m_EnergyStart;
    std::optional<uint64_t> m_EnergyEnd;
    std::optional<zes_power_energy_counter_t> m_PreviousEnergyCounter;
    bool m_EnergyCounterAvailable;

    void CollectPowerSamples();
    void CollectSample();
};

} // namespace ktt

#endif // KTT_POWER_USAGE_IGCL
