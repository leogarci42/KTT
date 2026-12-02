/** @file ObjectiveType.h
  * Objective kinds understood by CreateObjective().
  */
#pragma once

namespace ktt
{

/** @enum ObjectiveType
  * Objective kinds understood by CreateObjective().
  */
enum class ObjectiveType
{
    /** Score by total duration only. */
    Duration,
    /** Score by the weighted energy-performance blend. */
    WeightedEnergyPerformance
};

} // namespace ktt
