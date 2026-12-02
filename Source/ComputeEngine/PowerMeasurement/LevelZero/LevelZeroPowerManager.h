/** @file LevelZeroPowerManager.h
  * Internal Intel power backend based on Level Zero Sysman. Samples power, energy counters, temperature,
  * frequencies and fan in a worker thread. Requires KTT_POWER_USAGE_LEVEL_ZERO. Not public API.
  */
#pragma once

#if defined(KTT_POWER_USAGE_LEVEL_ZERO)

#include <atomic>
#include <cstdint>
#include <future>
#include <optional>
#include <vector>

#include <ctpl_stl.h>
#include <level_zero/zes_api.h>

#include <ComputeEngine/Power/DeviceIdentity.h>
#include <ComputeEngine/Power/EnergyTracker.h>
#include <KttTypes.h>

namespace ktt
{

class OpenClContext;

/** @class LevelZeroPowerManager
  * Internal Intel power backend based on Level Zero Sysman. Energy comes from the device energy counter
  * when available (see GetTotalDeviceEnergy for the raw counter); otherwise power samples are integrated.
  * Readouts follow the EnergyTracker contract (mW, joules, Celsius, MHz, RPM).
  */
class LevelZeroPowerManager final : public EnergyTracker
{
public:
    /** @fn explicit LevelZeroPowerManager(const OpenClContext& context, DeviceIndex device,
      * uint32_t samplingFrequency = 100)
      * @param context OpenCL context of the tuned device.
      * @param device Index of the tuned device.
      * @param samplingFrequency Sampling rate in Hz (default 100).
      * @param identity Optional compute-api device identity; BDF/UUID matching takes precedence over the index.
      */
    explicit LevelZeroPowerManager(const OpenClContext& context, DeviceIndex device, uint32_t samplingFrequency = 100,
        const DeviceIdentity& identity = {});
    ~LevelZeroPowerManager();

    uint32_t GetPowerUsage() const override;
    /** @fn uint64_t GetTotalDeviceEnergy() const
      * @return Raw cumulative device energy counter in microjoules. Valid only with an energy counter.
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
    std::vector<double> m_FanSpeedPercentSamples;
    Nanoseconds m_SamplingInterval;
    std::optional<uint64_t> m_EnergyStart;
    std::optional<uint64_t> m_EnergyEnd;
    std::optional<zes_power_energy_counter_t> m_PreviousEnergyCounter;
    bool m_EnergyCounterAvailable;
    bool m_HasFunctionalSensor = false;

    void StartCollectionImpl() override;
    void EndCollectionImpl() override;

    void CollectPowerSamples();
    void CollectSample();
};

} // namespace ktt

#endif // KTT_POWER_USAGE_LEVEL_ZERO
