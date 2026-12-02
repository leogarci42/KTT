#pragma once

#include <set>
#include <utility>
#include <vector>

#include <Api/Configuration/KernelConfiguration.h>
#include <Api/Objective/TuningObjective.h>
#include <Api/Searcher/Searcher.h>
#include <Kernel/Kernel.h>
#include <TuningRunner/ConfigurationForest.h>
#include <Utility/RandomIntGenerator.h>
#include <KttTypes.h>

namespace ktt
{

class ConfigurationData
{
public:
    explicit ConfigurationData(Searcher& searcher, const Kernel& kernel, const TuningObjective& objective,
        const bool isSeparateOptionsGroup = false, const KernelConfiguration& baseConfiguration = KernelConfiguration());
    ~ConfigurationData();

    bool CalculateNextConfiguration(KernelResult& previousResult);
    void ListConfigurations() const;

    KernelConfiguration GetConfigurationForIndex(const uint64_t index) const;
    uint64_t GetIndexForConfiguration(const KernelConfiguration& configuration) const;
    KernelConfiguration GetRandomConfiguration() const;
    std::vector<KernelConfiguration> GetNeighbourConfigurations(const KernelConfiguration& configuration,
        const uint64_t maxDifferences, const size_t maxNeighbours = 3) const;

    uint64_t GetTotalConfigurationsCount() const;
    uint64_t GetExploredConfigurationsCount() const;
    const std::set<uint64_t>& GetExploredConfigurations() const;
    bool IsProcessed() const;
    KernelConfiguration GetCurrentConfiguration() const;
    KernelConfiguration GetBestConfiguration() const;
    bool HasBestConfiguration() const;
    double GetBestObjectiveValue() const;

    bool IsSeparateOptionsGroup() const;

private:
    std::vector<std::unique_ptr<ConfigurationForest>> m_Forests;
    std::set<uint64_t> m_ExploredConfigurations;
    std::pair<KernelConfiguration, double> m_BestConfiguration;
    // Future Pareto archive hook (Step 2): cache non-dominated (duration, energy)
    // points via ExtractParetoFrontierFromKernelResults() on explored results
    // without changing single-objective search decisions yet.
    mutable RandomIntGenerator<uint64_t> m_Generator;
    Searcher& m_Searcher;
    const Kernel& m_Kernel;
    const TuningObjective& m_Objective;
    bool m_SearcherActive;
    bool m_IsSeparateOptionsGroup;
    KernelConfiguration m_BaseConfiguration;

    void InitializeConfigurations();
    void UpdateBestConfiguration(const KernelResult& previousResult, const double objectiveValue);
    const ConfigurationForest& GetLocalForest(const KernelConfiguration& configuration) const;
};

} // namespace ktt
