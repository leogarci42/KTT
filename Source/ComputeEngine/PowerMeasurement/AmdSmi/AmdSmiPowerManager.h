/** @file AmdSmiPowerManager.h
  * Internal AMD power backend based on AMD-SMI. Samples power, energy counters, temperature, frequencies
  * and fan in a worker thread. Requires KTT_POWER_USAGE_ROCM. Not public API.
  */
#pragma once

#if defined(KTT_POWER_USAGE_ROCM)

#include <amd_smi/amdsmi.h>
#include <ctpl_stl.h>
#include <atomic>
#include <cstdint>
#include <future>
#include <optional>
#include <vector>

#include <ComputeEngine/Power/DeviceIdentity.h>
#include <ComputeEngine/Power/EnergyTracker.h>
#include <KttTypes.h>

namespace ktt
{

class OpenClContext;

/** @class RocmPowerManager
  * Internal AMD power backend based on AMD-SMI. Energy comes from the device energy counter when
  * available (see GetTotalDeviceEnergy for the raw counter); otherwise power samples are integrated.
  * Readouts follow the EnergyTracker contract (mW, joules, Celsius, MHz, RPM).
  */
class RocmPowerManager final: public EnergyTracker
{
public:
        /** @fn explicit RocmPowerManager(const OpenClContext& context, const DeviceIndex device,
          * const uint32_t samplingFrequency = 100)
          * @param context OpenCL context of the tuned device.
          * @param device Index of the tuned device.
          * @param samplingFrequency Sampling rate in Hz (default 100).
          * @param identity Optional compute-api device identity; BDF/UUID matching takes precedence over the index.
          */
        explicit RocmPowerManager(const OpenClContext& context, const DeviceIndex device, const uint32_t samplingFrequency = 100,
                const DeviceIdentity& identity = {});
        ~RocmPowerManager();
        
        uint32_t GetPowerUsage() const override;
        /** @fn uint64_t GetTotalDeviceEnergy() const
          * @return Raw cumulative device energy counter in counter ticks (scaled by the counter
          * resolution to joules). Valid only with an energy counter.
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
        const OpenClContext& m_context;
        amdsmi_processor_handle m_Device;
        ctpl::thread_pool m_Pool;
        std::future<void> m_Future;
        std::atomic<bool> m_StopFlag;
        std::vector<uint32_t> m_PowerSamples;
        std::vector<uint32_t> m_TempSamples;
        std::vector<uint32_t> m_SMFreqSamples;
        std::vector<uint32_t> m_MemFreqSamples;
        std::vector<int32_t> m_FanSpeedSamples;
        std::vector<int32_t> m_FanSpeedLevelSamples;
        Nanoseconds m_SamplingInterval;
        std::optional<uint64_t> m_EnergyStart;
        std::optional<uint64_t> m_EnergyEnd;
        float m_EnergyCounterResolution;
        uint64_t m_FanSpeedMax;
        bool m_EnergyCounterAvailable;
        bool m_Initialized;
        bool m_HasFunctionalSensor = false;

        void StartCollectionImpl() override;
        void EndCollectionImpl() override;

    void CollectPowerSamples();
};

} // namespace ktt

#endif //KTT_POWER_USAGE_ROCM
