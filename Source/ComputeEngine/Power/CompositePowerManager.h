/** @file CompositePowerManager.h
 * Internal decorator combining two power backends. Primary supplies each metric when it has
 * data; secondary fills in metrics the primary lacks (e.g. hwmon temperature/fan for
 * Level Zero Sysman on Intel). Not public API.
 */
#pragma once

#include <exception>
#include <memory>

#include <ComputeEngine/Power/EnergyTracker.h>

namespace ktt
{

/** @class CompositePowerManager
 * Combines two EnergyTracker implementations. For each metric the primary backend
 * is queried first; if it reports no data, the secondary backend is used.
 * StartCollection/EndCollection forward to both, with exception safety.
 */
class CompositePowerManager final : public EnergyTracker
{
public:
    /** @fn explicit CompositePowerManager(std::unique_ptr<EnergyTracker> primary,
     * std::unique_ptr<EnergyTracker> secondary)
     * @param primary First backend, preferred for overlapping metrics.
     * @param secondary Fallback backend for metrics the primary cannot provide.
     */
    explicit CompositePowerManager(std::unique_ptr<EnergyTracker> primary,
        std::unique_ptr<EnergyTracker> secondary)
        : m_Primary(std::move(primary)), m_Secondary(std::move(secondary))
    {}

    uint32_t GetPowerUsage() const override
    {
        if (m_Primary->HasPowerData())
        {
            return m_Primary->GetPowerUsage();
        }
        if (m_Secondary->HasPowerData())
        {
            return m_Secondary->GetPowerUsage();
        }
        return 0;
    }

    double GetTemperature() const override
    {
        if (m_Primary->HasTemperatureData())
        {
            return m_Primary->GetTemperature();
        }
        if (m_Secondary->HasTemperatureData())
        {
            return m_Secondary->GetTemperature();
        }
        return 0.0;
    }

    uint32_t GetSMFrequency() const override
    {
        if (m_Primary->HasSMFrequencyData())
        {
            return m_Primary->GetSMFrequency();
        }
        if (m_Secondary->HasSMFrequencyData())
        {
            return m_Secondary->GetSMFrequency();
        }
        return 0;
    }

    uint32_t GetMemoryFrequency() const override
    {
        if (m_Primary->HasMemoryFrequencyData())
        {
            return m_Primary->GetMemoryFrequency();
        }
        if (m_Secondary->HasMemoryFrequencyData())
        {
            return m_Secondary->GetMemoryFrequency();
        }
        return 0;
    }

    int32_t GetFanSpeed() const override
    {
        if (m_Primary->HasFanSpeedData())
        {
            return m_Primary->GetFanSpeed();
        }
        if (m_Secondary->HasFanSpeedData())
        {
            return m_Secondary->GetFanSpeed();
        }
        return -1;
    }

    std::optional<double> GetFanSpeedPercent() const override
    {
        if (auto value = m_Primary->GetFanSpeedPercent(); value.has_value())
        {
            return value;
        }
        return m_Secondary->GetFanSpeedPercent();
    }

    bool HasPowerData() const override
    {
        return m_Primary->HasPowerData() || m_Secondary->HasPowerData();
    }

    bool HasTemperatureData() const override
    {
        return m_Primary->HasTemperatureData() || m_Secondary->HasTemperatureData();
    }

    bool HasSMFrequencyData() const override
    {
        return m_Primary->HasSMFrequencyData() || m_Secondary->HasSMFrequencyData();
    }

    bool HasMemoryFrequencyData() const override
    {
        return m_Primary->HasMemoryFrequencyData() || m_Secondary->HasMemoryFrequencyData();
    }

    bool HasFanSpeedData() const override
    {
        return m_Primary->HasFanSpeedData() || m_Secondary->HasFanSpeedData();
    }

    bool HasEnergyCounter() const override
    {
        return m_Primary->HasEnergyCounter() || m_Secondary->HasEnergyCounter();
    }

    std::optional<double> GetEnergyConsumption() const override
    {
        if (auto energy = m_Primary->GetEnergyConsumption(); energy.has_value())
        {
            return energy;
        }
        return m_Secondary->GetEnergyConsumption();
    }

    bool HasFunctionalSensors() const override
    {
        return m_Primary->HasFunctionalSensors() || m_Secondary->HasFunctionalSensors();
    }

private:
    void StartCollectionImpl() override
    {
        m_Primary->StartCollection();
        try
        {
            m_Secondary->StartCollection();
        }
        catch (...)
        {
            try { m_Primary->EndCollection(); } catch (...) {}
            throw;
        }
    }

    void EndCollectionImpl() override
    {
        std::exception_ptr firstException;

        try { m_Primary->EndCollection(); }
        catch (...) { firstException = std::current_exception(); }

        try { m_Secondary->EndCollection(); }
        catch (...) { if (!firstException) firstException = std::current_exception(); }

        if (firstException)
        {
            std::rethrow_exception(firstException);
        }
    }

    std::unique_ptr<EnergyTracker> m_Primary;
    std::unique_ptr<EnergyTracker> m_Secondary;
};

} // namespace ktt