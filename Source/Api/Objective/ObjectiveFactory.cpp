#include <Api/Objective/ObjectiveFactory.h>
#include <Api/KttException.h>

namespace ktt
{

std::unique_ptr<TuningObjective> CreateObjective(const ObjectiveSpec& spec)
{
    switch (spec.type)
    {
    case ObjectiveType::Duration:
        return std::make_unique<DurationObjective>();
    case ObjectiveType::WeightedEnergyPerformance:
        return std::make_unique<WeightedEnergyPerformanceObjective>(spec.performanceWeight,
            spec.energyWeight, spec.referenceDuration, spec.referenceEnergy);
    default:
        throw KttException("Unhandled tuning objective type");
    }
}

} // namespace ktt
