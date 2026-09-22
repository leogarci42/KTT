#include <string>

#include <Api/Searcher/DeterministicSearcher.h>
#include <Api/KttException.h>
#include <TuningRunner/ConfigurationManager.h>
#include <Utility/ErrorHandling/Assert.h>
#include <Utility/Logger/Logger.h>
#include <Utility/StlHelpers.h>

namespace ktt
{

ConfigurationManager::ConfigurationManager()
{
    Logger::LogDebug("Initializing configuration manager");
}

void ConfigurationManager::SetSearcher(const KernelId id, std::unique_ptr<Searcher> searcher)
{
    if (searcher == nullptr)
    {
        throw KttException("Tuning searcher cannot be null");
    }

    Logger::LogDebug("Adding new searcher for kernel with id " + std::to_string(id));
    ClearData(id);
    m_Searchers[id] = std::move(searcher);
}

void ConfigurationManager::SetTuningObjective(const KernelId id, std::unique_ptr<TuningObjective> objective)
{
    if (objective == nullptr)
    {
        throw KttException("Tuning objective cannot be null");
    }

    std::string details = objective->GetName();
    if (const auto* weighted = dynamic_cast<const WeightedEnergyPerformanceObjective*>(objective.get()))
    {
        details += " (performanceWeight=" + std::to_string(weighted->GetPerformanceWeight())
            + ", energyWeight=" + std::to_string(weighted->GetEnergyWeight())
            + ", referenceDuration=" + std::to_string(weighted->GetReferenceDuration())
            + ", referenceEnergy=" + std::to_string(weighted->GetReferenceEnergy()) + ")";
    }

    Logger::LogInfo("Setting tuning objective for kernel with id " + std::to_string(id) + ": " + details);
    ClearData(id);
    m_Objectives[id] = std::move(objective);
}

void ConfigurationManager::InitializeData(const Kernel& kernel, const bool isSeparateOptionsGroup,
    const KernelConfiguration& baseConfiguration)
{
    const auto id = kernel.GetId();
    Logger::LogDebug("Initializing configuration data for kernel " + kernel.GetName());

    if (!ContainsKey(m_Searchers, id))
    {
        m_Searchers[id] = std::make_unique<DeterministicSearcher>();
    }

    if (!ContainsKey(m_Objectives, id))
    {
        m_Objectives[id] = std::make_unique<DurationObjective>();
    }

    m_ConfigurationData[id] = std::make_unique<ConfigurationData>(*m_Searchers[id], kernel, *m_Objectives[id],
        isSeparateOptionsGroup, baseConfiguration);
}

void ConfigurationManager::ClearData(const KernelId id, const bool clearSearcher)
{
    Logger::LogDebug("Clearing configuration data for kernel with id " + std::to_string(id));
    m_ConfigurationData.erase(id);

    if (clearSearcher)
    {
        m_Searchers.erase(id);
    }
}

bool ConfigurationManager::CalculateNextConfiguration(const KernelId id, KernelResult& previousResult)
{
    KttAssert(HasData(id), "Next configuration can only be calculated for kernels with initialized configuration data");
    return m_ConfigurationData[id]->CalculateNextConfiguration(previousResult);
}

void ConfigurationManager::ListConfigurations(const KernelId id) const
{
    KttAssert(HasData(id), "Configurations can only be listed for kernels with initialized configuration data");
    const auto& data = *m_ConfigurationData.find(id)->second;
    data.ListConfigurations();
}

bool ConfigurationManager::HasData(const KernelId id) const
{
    return ContainsKey(m_ConfigurationData, id) ;
}

bool ConfigurationManager::IsDataProcessed(const KernelId id) const
{
    if (!HasData(id))
    {
        return true;
    }

    return m_ConfigurationData.find(id)->second->IsProcessed();
}

uint64_t ConfigurationManager::GetTotalConfigurationsCount(const KernelId id) const
{
    if (!HasData(id))
    {
        return 0;
    }

    return m_ConfigurationData.find(id)->second->GetTotalConfigurationsCount();
}

uint64_t ConfigurationManager::GetExploredConfigurationsCount(const KernelId id) const
{
    if (!HasData(id))
    {
        return 0;
    }

    return m_ConfigurationData.find(id)->second->GetExploredConfigurationsCount();
}

KernelConfiguration ConfigurationManager::GetCurrentConfiguration(const KernelId id) const
{
    KttAssert(HasData(id), "Current configuration can only be retrieved for kernels with initialized configuration data");
    return m_ConfigurationData.find(id)->second->GetCurrentConfiguration();
}

KernelConfiguration ConfigurationManager::GetBestConfiguration(const KernelId id) const
{
    if (!HasData(id))
    {
        throw KttException("The best configuration can only be retrieved for kernels with initialized configuration data");
    }

    return m_ConfigurationData.find(id)->second->GetBestConfiguration();
}

bool ConfigurationManager::HasBestConfiguration(const KernelId id) const
{
    if (!HasData(id))
    {
        return false;
    }

    return m_ConfigurationData.find(id)->second->HasBestConfiguration();
}

double ConfigurationManager::GetBestObjectiveValue(const KernelId id) const
{
    if (!HasData(id))
    {
        throw KttException("The best objective value can only be retrieved for kernels with initialized configuration data");
    }

    return m_ConfigurationData.find(id)->second->GetBestObjectiveValue();
}

} // namespace ktt
