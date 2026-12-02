/** @file NvmlPowerManager.h
  * Internal Nvidia power backend based on NVML. Samples power, energy counters, temperature, frequencies
  * and fan in a worker thread. Requires KTT_POWER_USAGE_NVML. Not public API.
  */
#pragma once

#if defined(KTT_POWER_USAGE_NVML)

#include <atomic>
#include <cstdint>
#include <optional>
#include <vector>
#include <ctpl_stl.h>
#include <nvml.h>

#include <ComputeEngine/Power/DeviceIdentity.h>
#include <ComputeEngine/Power/EnergyTracker.h>
#include <KttTypes.h>

namespace ktt
{

class CudaContext;

/** @class NvmlPowerManager
  * Internal Nvidia power backend based on NVML. Energy comes from the device energy counter when
  * available (see GetTotalDeviceEnergy for the raw counter); otherwise power samples are integrated.
  * Readouts follow the EnergyTracker contract (mW, joules, Celsius, MHz, RPM).
  */
class NvmlPowerManager final : public EnergyTracker
{
public:
    /** @fn explicit NvmlPowerManager(const CudaContext& context, const DeviceIndex device,
      * const uint32_t samplingFrequency = 100)
      * @param context CUDA context of the tuned device.
      * @param device Index of the tuned device.
      * @param samplingFrequency Sampling rate in Hz (default 100).
      * @param identity Optional compute-api device identity; PCI BDF matching takes precedence over the index.
      */
    explicit NvmlPowerManager(const CudaContext& context, const DeviceIndex device, const uint32_t samplingFrequency = 100,
        const DeviceIdentity& identity = {});
    ~NvmlPowerManager();

    uint32_t GetPowerUsage() const override;
    /** @fn uint64_t GetTotalDeviceEnergy() const
      * @return Raw cumulative device energy counter in millijoules. Valid only with an energy counter.
      */
    uint64_t GetTotalDeviceEnergy() const;
    double GetTemperature() const override;
    uint32_t GetSMFrequency() const override;
    uint32_t GetMemoryFrequency() const override;
    int32_t GetFanSpeed() const override;
    std::optional<double> GetFanSpeedPercent() const override;
    bool HasPowerData() const override;
    bool HasTemperatureData() const override;
    bool HasSMFrequencyData() const override;
    bool HasMemoryFrequencyData() const override;
    bool HasFanSpeedData() const override;
    bool HasEnergyCounter() const override;
    std::optional<double> GetEnergyConsumption() const override;
    bool HasFunctionalSensors() const override;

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
    std::vector<double> m_FanSpeedPercentSamples;
    Nanoseconds m_SamplingInterval;
    std::optional<uint64_t> m_EnergyStart;
    std::optional<uint64_t> m_EnergyEnd;
    bool m_EnergyCounterAvailable;
    // Set on the first successful power sample. Only power samples and the
    // energy counter count toward functional status: temperature, clocks and
    // fan readings alone must not green-light a backend with no power data.
    bool m_HasFunctionalSensor = false;

    void StartCollectionImpl() override;
    void EndCollectionImpl() override;

    void CollectPowerSamples();
    void CollectSample();
};

} // namespace ktt

#endif // KTT_POWER_USAGE_NVML
