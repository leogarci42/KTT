#include <chrono>
#include <limits>
#include <string>

#include <Api/KttException.h>
#include <Api/Searcher/McmcSearcher.h>
#include <Utility/Logger/Logger.h>

namespace ktt
{

McmcSearcher::McmcSearcher(const KernelConfiguration& start) :
    Searcher(),
    m_Index(0),
    m_VisitedStatesCount(0),
    m_OriginState(0),
    m_CurrentState(0),
    m_Boot(0),
    m_BestScore(std::numeric_limits<double>::max()),
    m_LastObjectiveValue(std::numeric_limits<double>::infinity()),
    m_Start(start),
    m_Generator(static_cast<std::mt19937_64::result_type>(std::chrono::system_clock::now().time_since_epoch().count())),
    m_ProbabilityDistribution(0.0, 1.0)
{}

McmcSearcher::McmcSearcher([[maybe_unused]] const std::vector<double>& start) :
    McmcSearcher(KernelConfiguration())
{}

void McmcSearcher::OnInitialize()
{
    const uint64_t configurationCount = GetConfigurationsCount();

    if (configurationCount == 0)
    {
        throw KttException("MCMC searcher cannot be initialized with an empty configuration space");
    }

    m_Scores.assign(static_cast<size_t>(configurationCount), std::numeric_limits<double>::max());
    m_IntDistribution = std::uniform_int_distribution<size_t>(0, static_cast<size_t>(configurationCount) - 1);
    size_t initialState = 0;

    if (m_Start.IsValid())
    {
        initialState = GetIndex(m_Start);
    } 
    else
    {
        initialState = m_IntDistribution(m_Generator);
        m_Boot = m_BootIterations;
    }

    m_OriginState = initialState;
    m_CurrentState = initialState;
    m_Index = initialState;
}

void McmcSearcher::OnReset()
{
    m_Index = 0;
    m_VisitedStatesCount = 0;
    m_OriginState = 0;
    m_CurrentState = 0;
    m_Boot = 0;
    m_BestScore = std::numeric_limits<double>::max();
    m_LastObjectiveValue = std::numeric_limits<double>::infinity();
    m_Scores.clear();
}

bool McmcSearcher::CalculateNextConfiguration(const KernelResult& previousResult)
{
    // Invalid results score as infinity, matching the 2-arg overload contract in Searcher.h.
    const double objectiveValue = previousResult.IsValid()
        ? static_cast<double>(previousResult.GetTotalDuration())
        : std::numeric_limits<double>::infinity();
    return CalculateNextConfiguration(previousResult, objectiveValue);
}

bool McmcSearcher::CalculateNextConfiguration([[maybe_unused]] const KernelResult& previousResult,
    const double objectiveValue)
{
    ++m_VisitedStatesCount;

    m_LastObjectiveValue = objectiveValue;
    m_Scores[m_Index] = objectiveValue;

    // boot-up, sweeps randomly across bootIterations states and sets
    // origin of MCMC to the best state
    if (m_Boot > 0) 
    {
        if (m_Scores[m_CurrentState] <= m_Scores[m_OriginState])
        {            
            m_OriginState = m_CurrentState;
            m_BestScore = m_Scores[m_CurrentState];
            Logger::LogDebug("MCMC boot step " + std::to_string(m_VisitedStatesCount) + ", new best score: "
                + std::to_string(m_BestScore));
        }

        --m_Boot;

        if (GetExploredIndices().size() == GetConfigurationsCount())
        {
            return false;
        }

        while (GetExploredIndices().find(m_Index) != GetExploredIndices().cend())
        {
            m_Index = m_IntDistribution(m_Generator);
        }

        m_CurrentState = m_Index;
        return true;
    }

    // acceptation of a new state (unexplored states keep the max sentinel
    // assigned at initialization, so no lookup-or-insert is needed)
    const double currentScore = m_Scores[m_CurrentState];
    const double originScore = m_Scores[m_OriginState];
    const bool randomEscape = m_ProbabilityDistribution(m_Generator) < m_EscapeProbability;

    if (currentScore <= originScore || randomEscape)
    {
        const bool improved = currentScore < m_BestScore;
        m_OriginState = m_CurrentState;

        if (improved)
        {
            m_BestScore = currentScore;
        }

        if (currentScore <= originScore)
        {
            Logger::LogDebug("MCMC step " + std::to_string(m_VisitedStatesCount)
                + ", accepting new state (score improvement)");

            if (improved)
            {
                Logger::LogDebug("MCMC step " + std::to_string(m_VisitedStatesCount) + ", new best score "
                    + std::to_string(m_BestScore));
            }
        }
        else
        {
            Logger::LogDebug("MCMC step " + std::to_string(m_VisitedStatesCount) + ", accepting new state (random escape)");
        }
    }
    else
    {
        Logger::LogDebug("MCMC step " + std::to_string(m_VisitedStatesCount) + ", continuing searching neighbours");
    }

    if (GetExploredIndices().size() == GetConfigurationsCount())
    {
        return false;
    }

    std::vector<KernelConfiguration> neighbourConfigurations = GetNeighbourConfigurations(GetConfiguration(m_OriginState),
        m_MaximumDifferences, std::numeric_limits<size_t>::max());
    std::vector<size_t> neighbours;
    neighbours.reserve(neighbourConfigurations.size());

    for (const auto& neighbour : neighbourConfigurations)
    {
        const size_t index = GetIndex(neighbour);
        neighbours.push_back(index);
    }

    // reset origin position when there are no neighbours
    if (neighbours.empty())
    {
        Logger::LogDebug("MCMC step " + std::to_string(m_VisitedStatesCount) + ", no neighbours, resetting position");
        
        while (GetExploredIndices().find(m_OriginState) != GetExploredIndices().cend())
        {
            m_OriginState = m_IntDistribution(m_Generator);
        }
        
        m_Index = m_OriginState;
        m_CurrentState = m_OriginState;
        return true;
    }

    Logger::LogDebug("MCMC step " + std::to_string(m_VisitedStatesCount) + ", choosing randomly one of "
        + std::to_string(neighbours.size()) + " neighbours");

    std::uniform_int_distribution<size_t> neighbourDistribution(0, neighbours.size() - 1);
    m_CurrentState = neighbours[neighbourDistribution(m_Generator)];
    m_Index = m_CurrentState;
    return true;
}

KernelConfiguration McmcSearcher::GetCurrentConfiguration() const
{
    return GetConfiguration(m_Index);
}

} // namespace ktt
