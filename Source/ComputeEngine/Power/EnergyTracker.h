#pragma once

#include <cstdint>
#include <optional>

#include <KttTypes.h>

namespace ktt
{

class EnergyTracker
{
public:
    virtual ~EnergyTracker() = default;

    virtual void StartCollection() = 0;
    virtual void EndCollection() = 0;

    virtual uint32_t GetPowerUsage() const = 0;
    virtual double GetTemperature() const = 0;
    virtual uint32_t GetSMFrequency() const = 0;
    virtual uint32_t GetMemoryFrequency() const = 0;
    virtual int32_t GetFanSpeed() const = 0;

    virtual bool HasEnergyCounter() const = 0;
    virtual std::optional<double> GetEnergyConsumption() const = 0;
};

} // namespace ktt
