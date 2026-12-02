/** @file EnergyTracker.h
  * Internal engine interface for device power sampling. Backends (NVML, AMD-SMI, Level Zero Sysman,
  * Linux hwmon) implement this to collect power data around kernel launches. Not part of the public
  * API; power results surface through ComputationResult. Tuning continues without power data when no
  * backend initializes (fail-soft).
  */
#pragma once

#include <chrono>
#include <cstdint>
#include <optional>

#include <KttTypes.h>

namespace ktt
{

/** @class EnergyTracker
  * Internal engine interface for device power sampling. Implementations sample in a worker thread
  * between StartCollection() and EndCollection(), which must pair around each measured launch.
  * Readouts are only valid after EndCollection(). Units: power in milliwatts, temperature in degrees
  * of Celsius, frequencies in MHz, fan speed in RPM (-1 when unsupported), energy in joules.
  */
class EnergyTracker
{
public:
    virtual ~EnergyTracker() = default;

    using MeasurementClock = std::chrono::steady_clock;

    /** @fn void StartCollection()
      * Begins a sampling window. Must pair with EndCollection(). Records a steady-clock
      * window around the backend start hook so energy and power share one time base.
      */
    void StartCollection();
    /** @fn void EndCollection()
      * Ends the sampling window and joins the sampler. Readouts are valid after this returns.
      * The steady-clock window is finalized even when the backend end hook throws.
      */
    void EndCollection();

    /** @fn bool HasMeasurementWindow() const
      * @return True when the last collection produced a positive steady-clock measurement window.
      */
    bool HasMeasurementWindow() const;
    /** @fn Nanoseconds GetMeasurementWindow() const
      * @return Duration of the last collection window in nanoseconds, or 0 when unavailable.
      */
    Nanoseconds GetMeasurementWindow() const;

    /** @fn virtual uint32_t GetPowerUsage() const = 0
      * @return Average power over the last window in milliwatts, or 0 when no power samples exist.
      */
    virtual uint32_t GetPowerUsage() const = 0;
    /** @fn virtual double GetTemperature() const = 0
      * @return Average temperature in degrees of Celsius, or 0.0 without temperature samples.
      */
    virtual double GetTemperature() const = 0;
    /** @fn virtual uint32_t GetSMFrequency() const = 0
      * @return Average SM/GPU frequency in MHz, or 0 without samples.
      */
    virtual uint32_t GetSMFrequency() const = 0;
    /** @fn virtual uint32_t GetMemoryFrequency() const = 0
      * @return Average memory frequency in MHz, or 0 without samples.
      */
    virtual uint32_t GetMemoryFrequency() const = 0;
    /** @fn virtual int32_t GetFanSpeed() const = 0
      * @return Average fan speed in RPM, or -1 when unsupported or without samples.
      */
    virtual int32_t GetFanSpeed() const = 0;
    /** @fn virtual std::optional<double> GetFanSpeedPercent() const
      * @return Average fan speed as a percentage in the range 0 to 100, or std::nullopt when unavailable.
      */
    virtual std::optional<double> GetFanSpeedPercent() const { return std::nullopt; }

    /** @fn virtual bool HasPowerData() const
      * @return True when at least one usable power sample exists. Defaults to a positive averaged value.
      */
    virtual bool HasPowerData() const { return GetPowerUsage() > 0; }
    /** @fn virtual bool HasTemperatureData() const
      * @return True when at least one usable temperature sample exists.
      */
    virtual bool HasTemperatureData() const { return GetTemperature() > 0.0; }
    /** @fn virtual bool HasSMFrequencyData() const
      * @return True when at least one usable SM/GPU frequency sample exists.
      */
    virtual bool HasSMFrequencyData() const { return GetSMFrequency() > 0; }
    /** @fn virtual bool HasMemoryFrequencyData() const
      * @return True when at least one usable memory frequency sample exists.
      */
    virtual bool HasMemoryFrequencyData() const { return GetMemoryFrequency() > 0; }
    /** @fn virtual bool HasFanSpeedData() const
      * @return True when at least one usable fan speed sample exists.
      */
    virtual bool HasFanSpeedData() const { return GetFanSpeed() >= 0; }

    /** @fn virtual bool HasEnergyCounter() const = 0
      * @return True when the backend exposes a cumulative energy counter. False otherwise.
      */
    virtual bool HasEnergyCounter() const = 0;
    /** @fn virtual std::optional<double> GetEnergyConsumption() const = 0
      * @return Energy consumed during the last window in joules, or std::nullopt without counter data.
      */
    virtual std::optional<double> GetEnergyConsumption() const = 0;

    /** @fn virtual bool HasFunctionalSensors() const
      * Reports whether the backend ever produced usable power or energy data.
      * Clocks and fan readings alone do not count: they may work on GPUs whose
      * power queries are unsupported. Defaults to true so backends without
      * sensor-level tracking keep prior behavior.
      * @return True when at least one power sample or energy counter read succeeded. False otherwise.
      */
    virtual bool HasFunctionalSensors() const { return true; }

protected:
    /** @fn virtual void StartCollectionImpl() = 0
      * Backend hook invoked after the measurement window has started.
      */
    virtual void StartCollectionImpl() = 0;
    /** @fn virtual void EndCollectionImpl() = 0
      * Backend hook invoked before the measurement window is finalized.
      */
    virtual void EndCollectionImpl() = 0;

private:
    void FinishMeasurementWindow();

    MeasurementClock::time_point m_WindowStart;
    std::optional<Nanoseconds> m_MeasurementWindow;
    bool m_WindowActive = false;
};

inline void EnergyTracker::StartCollection()
{
    m_WindowStart = MeasurementClock::now();
    m_WindowActive = true;
    m_MeasurementWindow.reset();

    try
    {
        StartCollectionImpl();
    }
    catch (...)
    {
        m_WindowActive = false;
        throw;
    }
}

inline void EnergyTracker::EndCollection()
{
    try
    {
        EndCollectionImpl();
    }
    catch (...)
    {
        FinishMeasurementWindow();
        throw;
    }

    FinishMeasurementWindow();
}

inline bool EnergyTracker::HasMeasurementWindow() const
{
    return m_MeasurementWindow.has_value() && m_MeasurementWindow.value() > 0;
}

inline Nanoseconds EnergyTracker::GetMeasurementWindow() const
{
    return m_MeasurementWindow.value_or(0);
}

inline void EnergyTracker::FinishMeasurementWindow()
{
    if (!m_WindowActive)
    {
        return;
    }

    m_WindowActive = false;
    const auto elapsed = MeasurementClock::now() - m_WindowStart;
    const auto elapsedNs = std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();

    if (elapsedNs > 0)
    {
        m_MeasurementWindow = static_cast<Nanoseconds>(elapsedNs);
    }
    else
    {
        m_MeasurementWindow.reset();
    }
}

} // namespace ktt
