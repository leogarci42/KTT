#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

#include <Api/KttException.h>
#include <Api/Output/KernelResult.h>
#include <Api/Output/ObjectiveMetadata.h>
#include <KttPlatform.h>

namespace ktt
{

/** @class TuningObjective
  * Policy interface that scores a tuned kernel result. Lower scores are better. The tuner evaluates the objective
  * after each configuration and keeps the best-scoring valid result. See Pareto.h for enumerating the true
  * time-vs-energy trade-off instead of collapsing it to a single score.
  */
class KTT_API TuningObjective
{
public:
    virtual ~TuningObjective() = default;

    /** @fn virtual bool CanEvaluate(const KernelResult& result) const = 0
      * Checks whether the result carries the data this objective needs.
      * @param result Kernel result to check.
      * @return True when Evaluate() can be called on the result. False otherwise.
      */
    virtual bool CanEvaluate(const KernelResult& result) const = 0;
    /** @fn virtual double Evaluate(const KernelResult& result) const = 0
      * Scores the result; lower is better. Fail-closed: throws on results that CanEvaluate() rejects.
      * @param result Kernel result to score.
      * @return Objective score (lower is better).
      */
    virtual double Evaluate(const KernelResult& result) const = 0;
    /** @fn virtual std::string GetName() const = 0
      * @return Name of the objective, stored in the result metadata.
      */
    virtual std::string GetName() const = 0;

    /** @fn virtual ObjectiveMetadata CreateMetadata(const double score) const
      * Packages a score with this objective's name.
      * @param score Objective score to store.
      * @return Metadata with name set and the given score.
      */
    virtual ObjectiveMetadata CreateMetadata(const double score) const
    {
        ObjectiveMetadata metadata;
        metadata.name = GetName();
        metadata.score = score;
        return metadata;
    }
};

/** @class DurationObjective
  * Default objective: scores a result by its total duration in nanoseconds. Evaluable for every valid result.
  */
class KTT_API DurationObjective final : public TuningObjective
{
public:
    /** @fn bool CanEvaluate(const KernelResult& result) const override
      * @param result Kernel result to check.
      * @return True for every valid result. False otherwise.
      */
    bool CanEvaluate(const KernelResult& result) const override
    {
        return result.IsValid();
    }

    /** @fn double Evaluate(const KernelResult& result) const override
      * Scores the result by total duration; throws on invalid results.
      * @param result Kernel result to score.
      * @return Total duration in nanoseconds (lower is better).
      */
    double Evaluate(const KernelResult& result) const override
    {
        if (!CanEvaluate(result))
        {
            throw KttException("Duration objective cannot evaluate an invalid kernel result");
        }

        return static_cast<double>(result.GetTotalDuration());
    }

    /** @fn std::string GetName() const override
      * @return Objective name "Duration".
      */
    std::string GetName() const override
    {
        return "Duration";
    }
};

/** @class WeightedEnergyPerformanceObjective
  * Scalarized time-vs-energy objective: score = performanceWeight * duration / referenceDuration +
  * energyWeight * energy / referenceEnergy. Weights are normalized to sum to one. Energy distributes
  * GetTotalDuration overhead across computations pro-rata (unlike the plain Pareto sum, so the two
  * rankings can differ). Requires power or energy data for every computation when the energy weight
  * is non-zero; evaluation is fail-closed and throws otherwise.
  */
class KTT_API WeightedEnergyPerformanceObjective final : public TuningObjective
{
public:
    /** @fn WeightedEnergyPerformanceObjective(double performanceWeight, double energyWeight,
      * double referenceDuration, double referenceEnergy)
      * @param performanceWeight Non-negative duration weight (normalized with energyWeight to sum to one).
      * @param energyWeight Non-negative energy weight (normalized with performanceWeight to sum to one).
      * @param referenceDuration Reference duration in nanoseconds, must be finite and positive when the
      * performance weight is non-zero.
      * @param referenceEnergy Reference energy in joules, must be finite and positive when the energy weight
      * is non-zero.
      */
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

        if (m_PerformanceWeight > 0.0)
        {
            ValidateReference(m_ReferenceDuration, "Reference duration");
        }

        if (m_EnergyWeight > 0.0)
        {
            ValidateReference(m_ReferenceEnergy, "Reference energy");
        }
    }

    /** @fn bool CanEvaluate(const KernelResult& result) const override
      * @param result Kernel result to check.
      * @return True for valid results with finite total energy. False otherwise.
      */
    bool CanEvaluate(const KernelResult& result) const override
    {
        return result.IsValid() && std::isfinite(GetEnergy(result));
    }

    /** @fn double Evaluate(const KernelResult& result) const override
      * Scores the normalized duration-energy blend; throws on invalid results or missing energy data.
      * @param result Kernel result to score.
      * @return Weighted score (lower is better).
      */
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

    /** @fn std::string GetName() const override
      * @return Objective name "WeightedEnergyPerformance".
      */
    std::string GetName() const override
    {
        return "WeightedEnergyPerformance";
    }

    /** @fn ObjectiveMetadata CreateMetadata(const double score) const override
      * Packages a score with this objective's name, normalized weights, and references.
      * @param score Objective score to store.
      * @return Metadata with name, weights, and references set.
      */
    ObjectiveMetadata CreateMetadata(const double score) const override
    {
        ObjectiveMetadata metadata = TuningObjective::CreateMetadata(score);
        metadata.performanceWeight = m_PerformanceWeight;
        metadata.energyWeight = m_EnergyWeight;
        metadata.referenceDuration = m_ReferenceDuration;
        metadata.referenceEnergy = m_ReferenceEnergy;
        return metadata;
    }

    /** @fn double GetPerformanceWeight() const
      * @return Normalized duration weight.
      */
    double GetPerformanceWeight() const
    {
        return m_PerformanceWeight;
    }

    /** @fn double GetEnergyWeight() const
      * @return Normalized energy weight.
      */
    double GetEnergyWeight() const
    {
        return m_EnergyWeight;
    }

    /** @fn double GetReferenceDuration() const
      * @return Reference duration in nanoseconds used for normalization.
      */
    double GetReferenceDuration() const
    {
        return m_ReferenceDuration;
    }

    /** @fn double GetReferenceEnergy() const
      * @return Reference energy in joules used for normalization.
      */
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

        for (const auto& computation : computations)
        {
            if (!computation.HasEnergyData() && !computation.HasPowerData())
            {
                return std::numeric_limits<double>::quiet_NaN();
            }
        }

        const auto totalDuration = result.GetTotalDuration();
        uint64_t rawSum = 0;

        for (const auto& computation : computations)
        {
            rawSum += static_cast<uint64_t>(computation.GetDuration());
        }

        const auto rawTotal = static_cast<double>(rawSum);
        const auto total = static_cast<double>(totalDuration);
        const double extra = total > rawTotal ? total - rawTotal : 0.0;
        const double count = static_cast<double>(computations.size());
        double energy = 0.0;

        for (const auto& computation : computations)
        {
            const double raw = static_cast<double>(computation.GetDuration());
            const double share = rawTotal > 0.0 ? raw / rawTotal : 1.0 / count;
            const auto base = static_cast<Nanoseconds>(raw + extra * share);
            energy += computation.GetEnergyConsumption(base);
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
