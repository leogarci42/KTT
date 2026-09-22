/** @file ObjectiveMetadata.h
  * Metadata describing how a kernel result was scored by a tuning objective.
  */
#pragma once

#include <optional>
#include <string>

#include <KttPlatform.h>

namespace ktt
{

/** @struct ObjectiveMetadata
  * Describes the objective used to score a kernel result. Physical measurements remain separate;
  * this only records the policy and the resulting lower-is-better score.
  */
struct KTT_API ObjectiveMetadata
{
    std::string name;
    double score = 0.0;
    std::optional<double> performanceWeight;
    std::optional<double> energyWeight;
    std::optional<double> referenceDuration;
    std::optional<double> referenceEnergy;
};

} // namespace ktt
