/** @file Pareto.h
  * Pure-STL Pareto frontier helpers for time vs. energy trade-offs.
  *
  * Dominance: A dominates B iff T_A <= T_B and E_A <= E_B with at least one
  * strict inequality. Entries with missing, non-finite, or non-positive energy
  * reference data are excluded (never silently treated as zero). The filter is
  * O(n^2), which is suitable for offline analysis of explored results (tens of
  * thousands of configurations). Scalarized objectives (alpha * Perf +
  * (1 - alpha) * Energy) cannot express concave front regions; use these helpers
  * to enumerate the true non-dominated set and to archive search progress.
  *
  * Time base note: ComputationResult energy derived from power uses the raw
  * kernel duration (see ComputationResult::GetEnergyConsumption), while the
  * KernelResult overload ranks duration by GetTotalDuration (kernel + extra).
  * Keep both sides in mind when comparing mixed sources. The per-result energy
  * here is a plain sum of computation energies; unlike
  * WeightedEnergyPerformanceObjective, no overhead share is distributed, so the
  * two rankings can differ on results with non-zero overhead.
  */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include <Api/Output/ComputationResult.h>
#include <Api/Output/KernelResult.h>
#include <KttPlatform.h>

namespace ktt
{

/** @struct ParetoPoint
  * Non-dominated trade-off entry. Index refers to the position in the input vector.
  */
struct KTT_API ParetoPoint
{
    /** Kernel duration in nanoseconds (raw duration for computation results, GetTotalDuration for kernel results). */
    double duration = 0.0;
    /** Total energy consumption in joules. */
    double energy = 0.0;
    /** Position of the entry in the input vector passed to the Extract function. */
    size_t index = 0;
};

/** @fn constexpr bool ParetoDominates(const double tA, const double eA, const double tB, const double eB) noexcept
  * Returns true when (tA, eA) strictly dominates (tB, eB). No heap use.
  * @param tA Duration of candidate A in nanoseconds.
  * @param eA Energy of candidate A in joules.
  * @param tB Duration of candidate B in nanoseconds.
  * @param eB Energy of candidate B in joules.
  * @return True when A dominates B (tA <= tB and eA <= eB with at least one strict inequality). False otherwise.
  */
constexpr bool ParetoDominates(const double tA, const double eA, const double tB, const double eB) noexcept
{
    return tA <= tB && eA <= eB && (tA < tB || eA < eB);
}

namespace ParetoDetail
{

/** @fn bool TryPointFromComputation(const ComputationResult& computation, const size_t index, ParetoPoint& out)
  * Implementation detail: converts a single computation result to a Pareto point.
  * @param computation Source computation result. Must carry energy or power data.
  * @param index Position of the result in the input vector, stored in the output point.
  * @param out Destination point, written only when the function returns true.
  * @return True when the result holds finite duration and positive finite energy. False otherwise (missing data,
  * failed energy conversion, non-finite or non-positive energy); out is left untouched.
  */
inline bool TryPointFromComputation(const ComputationResult& computation, const size_t index, ParetoPoint& out)
{
    if (!computation.HasEnergyData() && !computation.HasPowerData())
    {
        return false;
    }

    const double duration = static_cast<double>(computation.GetDuration());
    double energy = 0.0;

    try
    {
        energy = computation.GetEnergyConsumption();
    }
    catch (...)
    {
        return false;
    }

    if (!std::isfinite(duration) || !std::isfinite(energy) || energy <= 0.0)
    {
        return false;
    }

    out.duration = duration;
    out.energy = energy;
    out.index = index;
    return true;
}

/** @fn bool TryPointFromKernelResult(const KernelResult& result, const size_t index, ParetoPoint& out)
  * Implementation detail: converts a single kernel result to a Pareto point by summing computation energies.
  * Unlike WeightedEnergyPerformanceObjective, no overhead share is distributed here.
  * @param result Source kernel result. Must be valid with at least one computation, each carrying energy or power data.
  * @param index Position of the result in the input vector, stored in the output point.
  * @param out Destination point holding summed energy and GetTotalDuration, written only when the function returns true.
  * @return True when all computations hold finite energy and the totals are finite with positive energy. False otherwise;
  * out is left untouched.
  */
inline bool TryPointFromKernelResult(const KernelResult& result, const size_t index, ParetoPoint& out)
{
    if (!result.IsValid() || result.GetResults().empty())
    {
        return false;
    }

    double energy = 0.0;

    for (const auto& computation : result.GetResults())
    {
        if (!computation.HasEnergyData() && !computation.HasPowerData())
        {
            return false;
        }

        double part = 0.0;

        try
        {
            part = computation.GetEnergyConsumption();
        }
        catch (...)
        {
            return false;
        }

        if (!std::isfinite(part))
        {
            return false;
        }

        energy += part;
    }

    const double duration = static_cast<double>(result.GetTotalDuration());

    if (!std::isfinite(duration) || !std::isfinite(energy) || energy <= 0.0)
    {
        return false;
    }

    out.duration = duration;
    out.energy = energy;
    out.index = index;
    return true;
}

/** @fn std::vector<ParetoPoint> FilterNonDominated(std::vector<ParetoPoint> candidates)
  * Implementation detail: keeps the non-dominated subset of candidates (O(n^2) pairwise checks).
  * Tied entries are all kept (dominance requires a strict inequality). Result is sorted by ascending duration,
  * then ascending energy, then ascending index.
  * @param candidates Candidate points; consumed by value.
  * @return Non-dominated points in the sort order above. Empty when the input is empty.
  */
inline std::vector<ParetoPoint> FilterNonDominated(std::vector<ParetoPoint> candidates)
{
    std::vector<ParetoPoint> frontier;
    frontier.reserve(candidates.size());

    for (size_t i = 0; i < candidates.size(); ++i)
    {
        bool dominated = false;

        for (size_t j = 0; j < candidates.size(); ++j)
        {
            if (i == j)
            {
                continue;
            }

            if (ParetoDominates(candidates[j].duration, candidates[j].energy,
                candidates[i].duration, candidates[i].energy))
            {
                dominated = true;
                break;
            }
        }

        if (!dominated)
        {
            frontier.push_back(candidates[i]);
        }
    }

    std::stable_sort(frontier.begin(), frontier.end(), [](const ParetoPoint& a, const ParetoPoint& b)
    {
        if (a.duration != b.duration)
        {
            return a.duration < b.duration;
        }

        if (a.energy != b.energy)
        {
            return a.energy < b.energy;
        }

        return a.index < b.index;
    });

    return frontier;
}

} // namespace ParetoDetail

/** @fn std::vector<ParetoPoint> ExtractParetoFrontier(const std::vector<ComputationResult>& results)
  * Extracts the non-dominated frontier over computation results. Lower is better on both axes.
  * Duration is the raw kernel duration; energy comes from ComputationResult::GetEnergyConsumption.
  * Entries without usable energy data are skipped.
  * @param results Computation results in rank order; point index matches the position in this vector.
  * @return Non-dominated points sorted by ascending duration, then energy, then index. Empty when no entry
  * carries usable energy data.
  */
inline std::vector<ParetoPoint> ExtractParetoFrontier(const std::vector<ComputationResult>& results)
{
    std::vector<ParetoPoint> candidates;
    candidates.reserve(results.size());

    for (size_t i = 0; i < results.size(); ++i)
    {
        ParetoPoint point{};

        if (ParetoDetail::TryPointFromComputation(results[i], i, point))
        {
            candidates.push_back(point);
        }
    }

    return ParetoDetail::FilterNonDominated(std::move(candidates));
}

/** @fn std::vector<ParetoPoint> ExtractParetoFrontierFromKernelResults(const std::vector<KernelResult>& results)
  * Extracts the non-dominated frontier over kernel results (totals). Lower is better on both axes.
  * Duration is GetTotalDuration (kernel + extra); energy is the plain sum of computation energies with no
  * overhead distribution (see file header). Invalid results and entries without usable energy data are skipped.
  * @param results Kernel results in rank order; point index matches the position in this vector.
  * @return Non-dominated points sorted by ascending duration, then energy, then index. Empty when no entry
  * carries usable energy data.
  */
inline std::vector<ParetoPoint> ExtractParetoFrontierFromKernelResults(const std::vector<KernelResult>& results)
{
    std::vector<ParetoPoint> candidates;
    candidates.reserve(results.size());

    for (size_t i = 0; i < results.size(); ++i)
    {
        ParetoPoint point{};

        if (ParetoDetail::TryPointFromKernelResult(results[i], i, point))
        {
            candidates.push_back(point);
        }
    }

    return ParetoDetail::FilterNonDominated(std::move(candidates));
}

} // namespace ktt
