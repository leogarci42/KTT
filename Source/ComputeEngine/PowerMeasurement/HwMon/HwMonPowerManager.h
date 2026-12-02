/** @file HwMonPowerManager.h
  * Internal unified Linux fallback backend reading sysfs hwmon sensors (power, energy, temperature, fan).
  * Used for APUs and integrated GPUs and whenever no vendor backend applies. Requires
  * KTT_POWER_USAGE_HWMON. Not public API.
  */
#pragma once

#if defined(KTT_POWER_USAGE_HWMON)

#include <array>
#include <atomic>
#include <cstdint>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <ComputeEngine/Power/DeviceIdentity.h>
#include <ComputeEngine/Power/EnergyTracker.h>
#include <KttTypes.h>

namespace ktt
{


// unified fallback for linux OpenCl backend
/** @class HwmonPowerManager
  * Internal unified Linux fallback backend reading sysfs hwmon sensors. Supports AMD and Intel driver
  * layouts (see DriverKind); on APUs and integrated GPUs readings may include SoC-shared power domains.
  * Readouts follow the EnergyTracker contract (mW, joules, Celsius, MHz, RPM).
  */
class HwmonPowerManager final : public EnergyTracker
{
public:
    /** @fn explicit HwmonPowerManager(const DeviceIndex deviceIndex, const std::string& sysfsRoot = "/sys",
      * const uint32_t samplingFrequency = 20)
      * @param deviceIndex Index of the tuned device, matched against the DRM card backing the hwmon tree.
      * @param sysfsRoot Sysfs root, overridable for tests with a fake tree.
      * @param samplingFrequency Sampling rate in Hz (default 20).
      * @param identity Optional compute-api device identity; when its BDF is set it takes precedence over
      * the DRM card index for matching the hwmon node.
      */
    explicit HwmonPowerManager(const DeviceIndex deviceIndex, const std::string& sysfsRoot = "/sys",
        const uint32_t samplingFrequency = 20, const DeviceIdentity& identity = {});
    ~HwmonPowerManager();

    HwmonPowerManager(const HwmonPowerManager&) = delete;
    HwmonPowerManager& operator=(const HwmonPowerManager&) = delete;

    uint32_t GetPowerUsage() const override;
    double GetTemperature() const override;
    uint32_t GetSMFrequency() const override;
    uint32_t GetMemoryFrequency() const override;
    int32_t GetFanSpeed() const override;
    std::optional<double> GetFanSpeedPercent() const override;
    bool HasEnergyCounter() const override;
    std::optional<double> GetEnergyConsumption() const override;

    /** @fn bool HasPowerData() const
      * @return True when at least one power sample was collected. False otherwise.
      */
    bool HasPowerData() const override;
    /** @fn bool HasTemperatureData() const
      * @return True when at least one temperature sample was collected. False otherwise.
      */
    bool HasTemperatureData() const override;
    /** @fn bool HasSMFrequencyData() const
      * @return True when at least one SM/GPU frequency sample was collected.
      */
    bool HasSMFrequencyData() const override;
    /** @fn bool HasMemoryFrequencyData() const
      * @return True when at least one memory frequency sample was collected.
      */
    bool HasMemoryFrequencyData() const override;
    /** @fn bool HasFanSpeedData() const
      * @return True when at least one fan speed sample was collected.
      */
    bool HasFanSpeedData() const override;
    /** @fn bool HasEnergyData() const
      * @return True when usable energy data (counter or integrated samples) exists. False otherwise.
      */
    bool HasEnergyData() const;

    /** @fn std::optional<uint32_t> ReadPowerMilliwatts() const
      * Reads the current sysfs power value without starting the sampling worker.
      * @return Instantaneous power in milliwatts, or std::nullopt when no valid reading is available.
      */
    std::optional<uint32_t> ReadPowerMilliwatts() const;
    /** @fn std::optional<uint32_t> ReadTemperatureCelsius() const
      * Reads the current sysfs temperature value without starting the sampling worker.
      * @return Instantaneous temperature in degrees of Celsius, or std::nullopt when unavailable.
      */
    std::optional<uint32_t> ReadTemperatureCelsius() const;
    /** @fn std::optional<uint32_t> ReadSMFrequencyMhz() const
      * Reads the current sysfs SM/GPU frequency without starting the sampling worker.
      * @return Instantaneous frequency in MHz, or std::nullopt when unavailable.
      */
    std::optional<uint32_t> ReadSMFrequencyMhz() const;
    /** @fn std::optional<uint32_t> ReadMemoryFrequencyMhz() const
      * Reads the current sysfs memory frequency without starting the sampling worker.
      * @return Instantaneous frequency in MHz, or std::nullopt when unavailable.
      */
    std::optional<uint32_t> ReadMemoryFrequencyMhz() const;
    /** @fn std::optional<int32_t> ReadFanSpeedRpm() const
      * Reads the current sysfs fan speed without starting the sampling worker.
      * @return Instantaneous fan speed in RPM, or std::nullopt when unavailable.
      */
    std::optional<int32_t> ReadFanSpeedRpm() const;

private:
    enum class DriverKind
    {
        Amd,
        Intel
    };

    enum class Metric
    {
        Power,
        Temperature,
        SmFrequency,
        MemoryFrequency,
        Fan,
        Energy,
        Count
    };

    struct HwmonPaths
    {
        std::string powerInput;
        std::string powerAverage;
        std::string energyInput;
        std::string tempInput;
        std::string fanInput;
        std::string fanMaxInput;
        std::string fanEnable;
        std::string freqSmInput;
        std::string freqMemInput;
        std::string freqSmDrm;
        std::string freqMemDrm;
    };

    void StartCollectionImpl() override;
    void EndCollectionImpl() override;

    void CollectSamples();
    static std::optional<long long> ReadInteger(const std::string& path);
    void LogMetricIssue(const Metric metric, const std::string& message);

    const DeviceIndex m_DeviceIndex;
    const std::string m_SysfsRoot;
    const Nanoseconds m_SamplingInterval;

    DriverKind m_Driver = DriverKind::Amd;
    HwmonPaths m_Paths;
    std::string m_Description;
    bool m_HasFan = false;

    std::thread m_Worker;
    std::atomic<bool> m_StopFlag{false};
    std::atomic<bool> m_Running{false};
    std::vector<uint32_t> m_PowerSamples;
    std::vector<uint32_t> m_TempSamples;
    std::vector<uint32_t> m_SMFreqSamples;
    std::vector<uint32_t> m_MemFreqSamples;
    std::vector<int32_t> m_FanSpeedSamples;
    std::optional<double> m_FanSpeedPercent;
    std::optional<double> m_EnergyJoules;
    std::optional<uint64_t> m_EnergyStartUj;
    std::optional<uint64_t> m_EnergyEndUj;
    bool m_EnergyCounterAvailable;
    bool m_EnergyCounterDiscontinuity = false;
    std::array<bool, static_cast<size_t>(Metric::Count)> m_MetricFailureReported{};
};

} // namespace ktt

#endif // KTT_POWER_USAGE_HWMON
