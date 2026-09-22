#pragma once

#include <cmath>
#include <limits>
#include <string>

#include <Api/KttException.h>
#include <Api/Output/KernelResult.h>
#include <Api/Output/ObjectiveMetadata.h>
#include <KttPlatform.h>

namespace ktt
{

class KTT_API TuningObjective
{
public:
    virtual ~TuningObjective() = default;

    virtual bool CanEvaluate(const KernelResult& result) const = 0;
    virtual double Evaluate(const KernelResult& result) const = 0;
    virtual std::string GetName() const = 0;

    /** Builds metadata for a scored result. Lower score is better. */
    virtual ObjectiveMetadata CreateMetadata(const double score) const
    {
        ObjectiveMetadata metadata;
        metadata.name = GetName();
        metadata.score = score;
        return metadata;
    }
};

class KTT_API DurationObjective final : public TuningObjective
{
public:
    bool CanEvaluate(const KernelResult& result) const override
    {
        return result.IsValid();
    }

    double Evaluate(const KernelResult& result) const override
    {
        if (!CanEvaluate(result))
        {
            throw KttException("Duration objective cannot evaluate an invalid kernel result");
        }

        return static_cast<double>(result.GetTotalDuration());
    }

    std::string GetName() const override
    {
        return "Duration";
    }
};

class KTT_API WeightedEnergyPerformanceObjective final : public TuningObjective
{
public:
    WeightedEnergyPerformanceObjective(double performanceWeight, double energyWeight,
        double referenceDuration, double referenceEnergy) :
        m_PerformanceWeight(performanceWeight),
        m_EnergyWeight(energyWeight),
        m_ReferenceDuration(referenceDuration),
        m_ReferenceEnergy(referenceEnergy)
    {
        if (!std::isfinite(m_PerformanceWeight) || !std::isfinite(m_EnergyWeight)
            || m_PerformanceWeight < 0.0 || m_EnergyWeight < 0.0
            || m_PerformanceWeight + m_EnergyWeight <= 0.0)
        {
            throw KttException("Objective weights must be finite, non-negative, and have a positive sum");
        }

        const double weightSum = m_PerformanceWeight + m_EnergyWeight;
        m_PerformanceWeight /= weightSum;
        m_EnergyWeight /= weightSum;

        ValidateReference(m_ReferenceDuration, "Reference duration");
        ValidateReference(m_ReferenceEnergy, "Reference energy");
    }

    bool CanEvaluate(const KernelResult& result) const override
    {
        return result.IsValid() && std::isfinite(GetEnergy(result));
    }

    double Evaluate(const KernelResult& result) const override
    {
        if (!result.IsValid())
        {
            throw KttException("Energy-performance objective cannot evaluate an invalid kernel result");
        }

        const double energy = GetEnergy(result);

        if (!std::isfinite(energy))
        {
            throw KttException("Energy-performance objective requires power data for every computation result");
        }

        const double duration = static_cast<double>(result.GetTotalDuration());
        return m_PerformanceWeight * duration / m_ReferenceDuration
            + m_EnergyWeight * energy / m_ReferenceEnergy;
    }

    std::string GetName() const override
    {
        return "WeightedEnergyPerformance";
    }

    ObjectiveMetadata CreateMetadata(const double score) const override
    {
        ObjectiveMetadata metadata = TuningObjective::CreateMetadata(score);
        metadata.performanceWeight = m_PerformanceWeight;
        metadata.energyWeight = m_EnergyWeight;
        metadata.referenceDuration = m_ReferenceDuration;
        metadata.referenceEnergy = m_ReferenceEnergy;
        return metadata;
    }

    double GetPerformanceWeight() const
    {
        return m_PerformanceWeight;
    }

    double GetEnergyWeight() const
    {
        return m_EnergyWeight;
    }

    double GetReferenceDuration() const
    {
        return m_ReferenceDuration;
    }

    double GetReferenceEnergy() const
    {
        return m_ReferenceEnergy;
    }

private:
    static double GetEnergy(const KernelResult& result)
    {
        const auto& computations = result.GetResults();

        if (computations.empty())
        {
            return std::numeric_limits<double>::quiet_NaN();
        }

        double energy = 0.0;

        for (const auto& computation : computations)
        {
            if (!computation.HasEnergyData() && !computation.HasPowerData())
            {
                return std::numeric_limits<double>::quiet_NaN();
            }

            energy += computation.GetEnergyConsumption();
        }

        return energy;
    }

    static void ValidateReference(const double value, const char* name)
    {
        if (!std::isfinite(value) || value <= 0.0)
        {
            throw KttException(std::string(name) + " must be finite and greater than zero");
        }
    }

    double m_PerformanceWeight;
    double m_EnergyWeight;
    double m_ReferenceDuration;
    double m_ReferenceEnergy;
};

} // namespace ktt
