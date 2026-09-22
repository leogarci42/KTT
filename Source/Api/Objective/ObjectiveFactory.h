#pragma once

#include <memory>

#include <Api/Objective/ObjectiveType.h>
#include <Api/Objective/TuningObjective.h>
#include <KttPlatform.h>

namespace ktt
{

struct ObjectiveSpec
{
    ObjectiveType type = ObjectiveType::Duration;
    double performanceWeight = 1.0;
    double energyWeight = 0.0;
    double referenceDuration = 1.0;
    double referenceEnergy = 1.0;
};

KTT_API std::unique_ptr<TuningObjective> CreateObjective(const ObjectiveSpec& spec);

} // namespace ktt
