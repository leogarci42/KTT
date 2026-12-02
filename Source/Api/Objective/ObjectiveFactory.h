#pragma once

#include <memory>

#include <Api/Objective/ObjectiveType.h>
#include <Api/Objective/TuningObjective.h>
#include <KttPlatform.h>

namespace ktt
{

/** @struct ObjectiveSpec
  * Scalarized tuning policy. For the true time-vs-energy trade-off, see Pareto.h:
  * ExtractParetoFrontier() enumerates the non-dominated set, while weighted
  * objectives below collapse it to a single score (unable to express concave regions).
  */
struct ObjectiveSpec
{
    /** Objective kind to create. */
    ObjectiveType type = ObjectiveType::Duration;
    /** Duration weight for weighted objectives (normalized to sum to one). */
    double performanceWeight = 1.0;
    /** Energy weight for weighted objectives (normalized to sum to one). */
    double energyWeight = 0.0;
    /** Reference duration in nanoseconds for normalization. */
    double referenceDuration = 1.0;
    /** Reference energy in joules for normalization. */
    double referenceEnergy = 1.0;
};

/** @fn KTT_API std::unique_ptr<TuningObjective> CreateObjective(const ObjectiveSpec& spec)
  * Creates the tuning objective described by the spec (duration-only by default).
  * @param spec Objective specification with kind, weights, and references.
  * @return Owning pointer to the created objective.
  */
KTT_API std::unique_ptr<TuningObjective> CreateObjective(const ObjectiveSpec& spec);

} // namespace ktt
