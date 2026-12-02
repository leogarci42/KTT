/** @file McmcSearcher.h
  * Searcher which explores configurations using Markov chain Monte Carlo method.
  */
#pragma once

#include <cstddef>
#include <limits>
#include <random>
#include <set>
#include <vector>

#include <Api/Searcher/Searcher.h>
#include <KttPlatform.h>

namespace ktt
{

/** @class McmcSearcher
  * Searcher which explores configurations using Markov chain Monte Carlo method.
  */
class KTT_API McmcSearcher : public Searcher
{
public:
    /** @fn McmcSearcher(const KernelConfiguration& start = {})
      * Initializes MCMC searcher.
      * @param start Optional parameter which specifies the starting point for MCMC searcher.
      */
    McmcSearcher(const KernelConfiguration& start = {});

    /** @fn McmcSearcher(const std::vector<double>& start)
      * Initializes MCMC searcher.
      * @deprecated Use constructor which accepts kernel configuration.
      * @param start Optional parameter which specifies starting point for MCMC searcher.
      */
    [[deprecated("Use constructor which accepts kernel configuration.")]] McmcSearcher(const std::vector<double>& start);

    void OnInitialize() override;
    void OnReset() override;

    bool CalculateNextConfiguration(const KernelResult& previousResult) override;
    bool CalculateNextConfiguration(const KernelResult& previousResult, double objectiveValue) override;
    KernelConfiguration GetCurrentConfiguration() const override;

    size_t GetMaximumDifferences() const
    {
        return m_MaximumDifferences;
    }

    void SetMaximumDifferences(const size_t differences)
    {
        m_MaximumDifferences = differences;
    }

    size_t GetBootIterations() const
    {
        return m_BootIterations;
    }

    void SetBootIterations(const size_t iterations)
    {
        m_BootIterations = iterations;
    }

    double GetEscapeProbability() const
    {
        return m_EscapeProbability;
    }

    void SetEscapeProbability(const double probability)
    {
        m_EscapeProbability = probability;
    }

    static constexpr size_t DefaultMaximumDifferences = 2;
    static constexpr size_t DefaultBootIterations = 10;
    static constexpr double DefaultEscapeProbability = 0.02;

private:
    uint64_t m_Index;
    size_t m_VisitedStatesCount;
    size_t m_OriginState;
    size_t m_CurrentState;
    size_t m_Boot;
    double m_BestScore;
    double m_LastObjectiveValue;

    KernelConfiguration m_Start;
    std::vector<double> m_Scores;

    std::mt19937_64 m_Generator;
    std::uniform_int_distribution<size_t> m_IntDistribution;
    std::uniform_real_distribution<double> m_ProbabilityDistribution;

    size_t m_MaximumDifferences = DefaultMaximumDifferences;
    size_t m_BootIterations = DefaultBootIterations;
    double m_EscapeProbability = DefaultEscapeProbability;
};

} // namespace ktt
