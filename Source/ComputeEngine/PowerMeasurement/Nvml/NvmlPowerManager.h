#pragma once

#if defined(KTT_POWER_USAGE_NVML)

#include <atomic>
#include <cstdint>
#include <optional>
#include <vector>
#include <ctpl_stl.h>
#include <nvml.h>

#include <ComputeEngine/Power/EnergyTracker.h>
#include <KttTypes.h>

namespace ktt
{

class CudaContext;

class NvmlPowerManager final : public EnergyTracker
{
public:
    explicit NvmlPowerManager(const CudaContext& context, const DeviceIndex device, const uint32_t samplingFrequency = 100);
    ~NvmlPowerManager();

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
    const CudaContext& m_Context;
    nvmlDevice_t m_Device;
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
    bool m_EnergyCounterAvailable;

    void CollectPowerSamples();
};

} // namespace ktt

#endif // KTT_POWER_USAGE_NVML
