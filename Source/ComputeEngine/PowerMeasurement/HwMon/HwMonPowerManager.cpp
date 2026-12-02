#if defined(KTT_POWER_USAGE_HWMON)

#include <algorithm>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>

#include <Api/KttException.h>
#include <ComputeEngine/PowerMeasurement/HwMon/HwMonPowerManager.h>
#include <Utility/Logger/Logger.h>

namespace ktt
{

namespace fs = std::filesystem;

namespace
{
std::optional<std::string> ReadFirstLine(const std::string& path)
{
    std::ifstream file(path);
    std::string line;
    if (!(file >> line))
    {
        return std::nullopt;
    }

    return line;
}

std::optional<long long> ReadIntegerFile(const std::string& path)
{
    const auto line = ReadFirstLine(path);

    if (!line.has_value())
    {
        return std::nullopt;
    }

    try
    {
        return std::stoll(line.value());
    }
    catch (const std::exception&)
    {
        return std::nullopt;
    }
}

std::optional<uint32_t> ReadHexFile(const std::string& path)
{
    const auto line = ReadFirstLine(path);

    if (!line.has_value())
    {
        return std::nullopt;
    }

    try
    {
        return static_cast<uint32_t>(std::stoul(line.value(), nullptr, 16));
    }
    catch (const std::exception&)
    {
        return std::nullopt;
    }
}

DeviceIdentity ReadSysfsIdentity(const fs::path& deviceRoot, const std::optional<uint32_t> vendor,
    const std::optional<uint32_t> pciDevice)
{
    DeviceIdentity identity;

    if (vendor.has_value())
    {
        identity.pciVendorId = vendor.value();
    }

    if (pciDevice.has_value())
    {
        identity.pciDeviceId = pciDevice.value();
    }

    std::ifstream uevent((deviceRoot / "uevent").string());
    std::string line;

    while (std::getline(uevent, line))
    {
        constexpr const char* slotName = "PCI_SLOT_NAME=";

        if (line.rfind(slotName, 0) == 0)
        {
            identity.pciBdf = NormalizePciBdf(line.substr(std::char_traits<char>::length(slotName)));
            break;
        }
    }

    if (identity.pciBdf.empty())
    {
        std::error_code error;
        const auto canonical = fs::canonical(deviceRoot, error);

        if (!error)
        {
            identity.pciBdf = NormalizePciBdf(canonical.filename().string());
        }
    }

    if (const auto uniqueId = ReadFirstLine((deviceRoot / "unique_id").string()))
    {
        identity.uuid = NormalizeUuid(uniqueId.value());
    }

    return identity;
}

std::optional<uint32_t> GetPowerMilliwatts(const long long microwatts)
{
    constexpr long long maxMicrowatts = 2'000'000'000;

    if (microwatts <= 0 || microwatts > maxMicrowatts)
    {
        return std::nullopt;
    }

    return static_cast<uint32_t>(microwatts / 1000);
}

std::optional<uint32_t> GetTemperatureCelsius(const long long millidegrees)
{
    if (millidegrees <= 0 || millidegrees > 200000)
    {
        return std::nullopt;
    }

    const uint32_t celsius = static_cast<uint32_t>(millidegrees / 1000);

    if (celsius == 0 || celsius > 200)
    {
        return std::nullopt;
    }

    return celsius;
}

std::optional<uint32_t> GetFrequencyMhz(const long long hertz)
{
    constexpr long long maxHertz = 100'000'000'000LL;

    if (hertz <= 0 || hertz > maxHertz)
    {
        return std::nullopt;
    }

    const uint32_t frequencyMhz = static_cast<uint32_t>(hertz / 1'000'000);

    if (frequencyMhz == 0 || frequencyMhz > 100000)
    {
        return std::nullopt;
    }

    return frequencyMhz;
}

std::optional<uint64_t> GetEnergyCounter(const long long value)
{
    if (value < 0)
    {
        return std::nullopt;
    }

    return static_cast<uint64_t>(value);
}

std::optional<int32_t> GetFanSpeedRpm(const long long rpm)
{
    constexpr long long maxRpm = 100000;

    if (rpm < 0 || rpm > maxRpm)
    {
        return std::nullopt;
    }

    return static_cast<int32_t>(rpm);
}

Nanoseconds CalculateInterval(const uint32_t samplingFrequency)
{
    if (samplingFrequency == 0)
    {
        throw KttException("hwmon sampling frequency must be greater than zero");
    }
    return static_cast<Nanoseconds>(1.0 / static_cast<double>(samplingFrequency) * 1'000'000'000.0);
}

std::optional<int> ParseCardIndex(const std::string& name)
{
    if (name.rfind("card", 0) != 0 || name.size() == 4)
    {
        return std::nullopt;
    }

    for (size_t i = 4; i < name.size(); ++i)
    {
        if (!std::isdigit(static_cast<unsigned char>(name[i])))
        {
            return std::nullopt;
        }
    }

    try
    {
        return std::stoi(name.substr(4));
    }
    catch (const std::exception&)
    {
        return std::nullopt;
    }
}

std::optional<uint64_t> CounterDelta(const uint64_t previous, const uint64_t current)
{
    if (current >= previous)
    {
        return current - previous;
    }

    constexpr uint64_t max32 = std::numeric_limits<uint32_t>::max();

    if (previous > max32 / 2 && current < max32 / 4)
    {
        return (max32 - previous) + current + 1;
    }

    return std::nullopt;
}

std::string FindExistingPath(const fs::path& path)
{
    std::error_code error;
    return fs::exists(path, error) ? path.string() : std::string{};
}

std::vector<fs::path> FindSubdirectories(const fs::path& root, const std::string& prefix)
{
    std::vector<fs::path> result;
    std::error_code error;

    for (const auto& entry : fs::directory_iterator(root, fs::directory_options::skip_permission_denied, error))
    {
        if (error)
        {
            break;
        }

        if (!entry.is_directory(error))
        {
            continue;
        }

        const std::string name = entry.path().filename().string();
        if (name.rfind(prefix, 0) == 0)
        {
            result.push_back(entry.path());
        }
    }

    std::sort(result.begin(), result.end());
    return result;
}

std::string FindIntelDrmFrequency(const fs::path& deviceRoot, const std::string& cardName)
{
    // i915 exposes the current/actual frequency next to the DRM card node, even
    // though the hwmon node lives under the PCI device directory.
    const fs::path drmCardRoot = deviceRoot / "drm" / cardName;

    for (const auto* leaf : {"gt_cur_freq_mhz", "gt_act_freq_mhz"})
    {
        if (const auto path = FindExistingPath(drmCardRoot / leaf); !path.empty())
        {
            return path;
        }
    }

    // Older i915 layouts expose the gt frequency directly under the PCI device.
    for (const auto* leaf : {"gt_cur_freq_mhz", "gt_act_freq_mhz"})
    {
        if (const auto path = FindExistingPath(deviceRoot / leaf); !path.empty())
        {
            return path;
        }
    }

    // xe exposes one frequency node per tile/GT (tile0/gt0/freq0/cur_freq).
    for (const auto& tile : FindSubdirectories(deviceRoot, "tile"))
    {
        for (const auto& gt : FindSubdirectories(tile, "gt"))
        {
            for (const auto& freq : FindSubdirectories(gt, "freq"))
            {
                for (const auto* leaf : {"cur_freq", "act_freq"})
                {
                    if (const auto path = FindExistingPath(freq / leaf); !path.empty())
                    {
                        return path;
                    }
                }
            }
        }
    }

    return {};
}

std::string FindFrequencyInput(const fs::path& hwmonRoot, const std::initializer_list<std::string>& keys)
{
    for (uint32_t index = 1; index <= 16; ++index)
    {
        const auto label = ReadFirstLine((hwmonRoot / ("freq" + std::to_string(index) + "_label")).string());

        if (!label.has_value())
        {
            continue;
        }

        std::string lowered = label.value();
        std::transform(lowered.begin(), lowered.end(), lowered.begin(),
            [](const unsigned char character) { return static_cast<char>(std::tolower(character)); });

        for (const auto& key : keys)
        {
            if (lowered.find(key) == std::string::npos)
            {
                continue;
            }

            const auto input = hwmonRoot / ("freq" + std::to_string(index) + "_input");
            std::error_code error;
            if (fs::exists(input, error))
            {
                return input.string();
            }
        }
    }

    return {};
}

std::optional<uint32_t> ReadDrmFrequencyMhz(const std::string& path)
{
    if (path.empty())
    {
        return std::nullopt;
    }

    std::ifstream file(path);

    if (!file)
    {
        return std::nullopt;
    }

    std::string line;

    const bool dpmFile = path.find("pp_dpm_") != std::string::npos;

    while (std::getline(file, line))
    {
        if (dpmFile && line.find('*') == std::string::npos)
        {
            continue;
        }

        const auto valueStart = dpmFile ? line.find(':') : std::string::npos;
        const auto begin = line.find_first_of("0123456789",
            valueStart == std::string::npos ? 0 : valueStart + 1);

        if (begin == std::string::npos)
        {
            continue;
        }

        size_t end = begin;
        while (end < line.size() && std::isdigit(static_cast<unsigned char>(line[end])))
        {
            ++end;
        }

        try
        {
            const auto mhz = static_cast<uint32_t>(std::stoul(line.substr(begin, end - begin)));
            if (mhz > 0 && mhz <= 100000)
            {
                return mhz;
            }
        }
        catch (const std::exception&)
        {
        }
    }

    return std::nullopt;
}

} // namespace

std::optional<long long> HwmonPowerManager::ReadInteger(const std::string& path)
{
    if (path.empty())
    {
        return std::nullopt;
    }

    return ReadIntegerFile(path);
}

void HwmonPowerManager::LogMetricIssue(const Metric metric, const std::string& message)
{
    const auto index = static_cast<size_t>(metric);

    if (index >= m_MetricFailureReported.size())
    {
        return;
    }

    if (!m_MetricFailureReported[index])
    {
        m_MetricFailureReported[index] = true;
        Logger::LogWarning("hwmon: " + message + "; skipping the invalid sample");
    }
    else
    {
        Logger::LogDebug("hwmon: " + message + "; skipping the invalid sample");
    }
}

HwmonPowerManager::HwmonPowerManager(const DeviceIndex deviceIndex, const std::string& sysfsRoot,
    const uint32_t samplingFrequency, const DeviceIdentity& identity) :
    m_DeviceIndex(deviceIndex),
    m_SysfsRoot(sysfsRoot),
    m_SamplingInterval(CalculateInterval(samplingFrequency)),
    m_EnergyCounterAvailable(false)
{
    struct Candidate
    {
        DriverKind driver;
        HwmonPaths paths;
        std::string description;
        int cardIndex;
        DeviceIdentity identity;
    };

    std::vector<Candidate> candidates;
    std::error_code error;
    const fs::path drmRoot = fs::path(m_SysfsRoot) / "class" / "drm";

    if (!fs::exists(drmRoot, error))
    {
        throw KttException("hwmon fallback: DRM sysfs root " + drmRoot.string() + " is not available");
    }

    for (const auto& card : fs::directory_iterator(drmRoot, error))
    {
        const std::string cardName = card.path().filename().string();
        const auto cardIndex = ParseCardIndex(cardName);

        if (!cardIndex.has_value())
        {
            continue;
        }

        const fs::path deviceRoot = card.path() / "device";
        const auto vendor = ReadHexFile((deviceRoot / "vendor").string());
        const auto pciDevice = ReadHexFile((deviceRoot / "device").string());
        const DeviceIdentity sysfsIdentity = ReadSysfsIdentity(deviceRoot, vendor, pciDevice);

        std::vector<fs::path> hwmonRoots;
        hwmonRoots.push_back(deviceRoot / "hwmon");

        const fs::path cardHwmonRoot = card.path() / "hwmon";
        if (fs::exists(cardHwmonRoot, error))
        {
            hwmonRoots.push_back(cardHwmonRoot);
        }

        for (const auto& hwmonRoot : hwmonRoots)
        {
            if (!fs::exists(hwmonRoot, error))
            {
                continue;
            }

            for (const auto& hwmon : fs::directory_iterator(hwmonRoot, error))
            {
                const std::string name = ReadFirstLine((hwmon.path() / "name").string()).value_or("");

                if (name != "amdgpu" && name != "i915" && name != "xe")
                {
                    continue;
                }

                const bool isAmd = name == "amdgpu";
                const auto fileIfPresent = [&hwmon](const std::string& leaf)
                {
                    const std::string path = (hwmon.path() / leaf).string();
                    std::error_code existsError;
                    return fs::exists(path, existsError) ? path : std::string{};
                };

                HwmonPaths paths;
                paths.powerInput = fileIfPresent("power1_input");
                paths.powerAverage = fileIfPresent("power1_average");
                paths.energyInput = fileIfPresent("energy1_input");
                paths.tempInput = fileIfPresent("temp1_input");
                paths.fanInput = fileIfPresent("fan1_input");
                paths.fanMaxInput = fileIfPresent("fan1_max");
                paths.fanEnable = fileIfPresent("fan1_enable");
                paths.freqSmInput = FindFrequencyInput(hwmon.path(), {"gpu", "sclk", "gt"});

                if (paths.freqSmInput.empty())
                {
                    paths.freqSmInput = fileIfPresent("freq1_input");
                }

                paths.freqMemInput = FindFrequencyInput(hwmon.path(), {"mem", "mclk"});

                if (paths.freqMemInput.empty())
                {
                    paths.freqMemInput = fileIfPresent("freq2_input");
                }

                const auto fileIfPresentAt = [&deviceRoot](const std::string& leaf)
                {
                    const std::string path = (deviceRoot / leaf).string();
                    std::error_code existsError;
                    return fs::exists(path, existsError) ? path : std::string{};
                };

                if (isAmd)
                {
                    paths.freqSmDrm = fileIfPresentAt("pp_dpm_sclk");
                    paths.freqMemDrm = fileIfPresentAt("pp_dpm_mclk");
                }
                else
                {
                    paths.freqSmDrm = FindIntelDrmFrequency(deviceRoot, cardName);
                }

                // Capability gate: a node without direct power or energy is
                // useless as a power fallback (VMs, sensor-less iGPUs).
                const bool usable = !paths.powerInput.empty() || !paths.powerAverage.empty() ||
                    !paths.energyInput.empty();

                if (!usable)
                {
                    continue;
                }

                std::string description = std::string("card ") + cardName;

                if (vendor.has_value() && pciDevice.has_value())
                {
                    std::ostringstream pciId;
                    pciId << std::hex << std::setfill('0') << std::setw(4) << vendor.value()
                          << ':' << std::setw(4) << pciDevice.value();
                    description += " [" + pciId.str() + "]";
                }

                description += " via " + hwmon.path().string();
                candidates.push_back(Candidate{isAmd ? DriverKind::Amd : DriverKind::Intel, paths,
                    std::move(description), cardIndex.value(), sysfsIdentity});
            }
        }
    }

    if (candidates.empty())
    {
        throw KttException("hwmon fallback: no usable hwmon node found for device index "
            + std::to_string(m_DeviceIndex));
    }

    std::sort(candidates.begin(), candidates.end(), [](const Candidate& left, const Candidate& right)
    {
        return left.cardIndex < right.cardIndex;
    });

    size_t selectedIndex = static_cast<size_t>(m_DeviceIndex);
    bool identityMatched = false;

    if (!identity.IsEmpty())
    {
        const auto match = std::find_if(candidates.cbegin(), candidates.cend(),
            [&identity](const Candidate& candidate) { return MatchesDeviceIdentity(identity, candidate.identity); });

        if (match != candidates.cend())
        {
            selectedIndex = static_cast<size_t>(std::distance(candidates.cbegin(), match));
            identityMatched = true;
        }
        else
        {
            Logger::LogWarning("hwmon fallback: no hwmon node matched device identity (BDF '"
                + identity.pciBdf + "', UUID '" + identity.uuid + "'); falling back to DRM card index");
        }
    }

    if (!identityMatched)
    {
        const auto exact = std::find_if(candidates.cbegin(), candidates.cend(), [this](const Candidate& candidate)
        {
            return candidate.cardIndex == static_cast<int>(m_DeviceIndex);
        });

        if (exact != candidates.cend())
        {
            selectedIndex = static_cast<size_t>(std::distance(candidates.cbegin(), exact));
        }
        else if (m_DeviceIndex >= static_cast<DeviceIndex>(candidates.size()))
        {
            throw KttException("hwmon fallback: no usable hwmon node found for device index "
                + std::to_string(m_DeviceIndex));
        }
        else
        {
            Logger::LogWarning("hwmon fallback: no hwmon node matched DRM card index "
                + std::to_string(m_DeviceIndex) + "; falling back to candidate order");
        }
    }

    const Candidate& selected = candidates[selectedIndex];
    m_Driver = selected.driver;
    m_Paths = selected.paths;
    m_Description = selected.description;
    m_HasFan = !selected.paths.fanInput.empty();
    m_EnergyCounterAvailable = !selected.paths.energyInput.empty();

    Logger::LogInfo("hwmon fallback: using " + m_Description
        + ". Note: on integrated GPUs/APUs readings may include SoC-shared domains.");

    if (!m_EnergyCounterAvailable)
    {
        Logger::LogInfo("hwmon fallback: energy counter is unavailable; estimating energy from direct power samples");
    }
}

HwmonPowerManager::~HwmonPowerManager()
{
    if (m_Worker.joinable())
    {
        m_StopFlag = true;
        m_Worker.join();
    }
}

void HwmonPowerManager::StartCollectionImpl()
{
    if (m_Running.load())
    {
        throw KttException("hwmon power collection is already running");
    }

    m_EnergyStartUj = std::nullopt;
    m_EnergyEndUj = std::nullopt;

    if (m_EnergyCounterAvailable)
    {
        if (const auto energy = ReadInteger(m_Paths.energyInput))
        {
            m_EnergyStartUj = GetEnergyCounter(energy.value());

            if (!m_EnergyStartUj.has_value())
            {
                LogMetricIssue(Metric::Energy, "energy1_input returned an invalid starting counter value");
            }
        }
        else
        {
            LogMetricIssue(Metric::Energy, "energy1_input could not be read at collection start");
        }
    }

    m_EnergyJoules = std::nullopt;
    m_EnergyCounterDiscontinuity = false;
    m_FanSpeedPercent.reset();
    m_PowerSamples.clear();
    m_TempSamples.clear();
    m_SMFreqSamples.clear();
    m_MemFreqSamples.clear();
    m_FanSpeedSamples.clear();
    m_PowerSamples.reserve(64);
    m_TempSamples.reserve(64);
    m_SMFreqSamples.reserve(64);
    m_MemFreqSamples.reserve(64);
    m_FanSpeedSamples.reserve(64);
    m_StopFlag = false;
    m_Running = true;

    try
    {
        m_Worker = std::thread([this]() { CollectSamples(); });
    }
    catch (...)
    {
        m_Running = false;
        m_StopFlag = true;
        throw;
    }
}

void HwmonPowerManager::EndCollectionImpl()
{
    if (!m_Running.load())
    {
        return;
    }

    m_StopFlag = true;
    m_Worker.join();
    m_Running = false;

    m_FanSpeedPercent.reset();

    if (!m_FanSpeedSamples.empty())
    {
        double fanRpmSum = 0.0;
        size_t validFanSamples = 0;

        for (const auto sample : m_FanSpeedSamples)
        {
            if (sample >= 0)
            {
                fanRpmSum += static_cast<double>(sample);
                ++validFanSamples;
            }
        }

        const auto fanMaxRpm = ReadInteger(m_Paths.fanMaxInput);

        if (fanMaxRpm.has_value() && fanMaxRpm.value() > 0 && validFanSamples > 0)
        {
            const double averageRpm = fanRpmSum / static_cast<double>(validFanSamples);
            m_FanSpeedPercent = std::clamp(averageRpm / static_cast<double>(fanMaxRpm.value()) * 100.0, 0.0, 100.0);
        }
    }

    if (m_EnergyCounterAvailable)
    {
        if (const auto energy = ReadInteger(m_Paths.energyInput))
        {
            m_EnergyEndUj = GetEnergyCounter(energy.value());

            if (!m_EnergyEndUj.has_value())
            {
                LogMetricIssue(Metric::Energy, "energy1_input returned an invalid ending counter value");
            }
        }
        else
        {
            LogMetricIssue(Metric::Energy, "energy1_input could not be read at collection end");
        }
    }

    if (!m_EnergyCounterDiscontinuity && m_EnergyStartUj.has_value() && m_EnergyEndUj.has_value())
    {
        if (const auto delta = CounterDelta(m_EnergyStartUj.value(), m_EnergyEndUj.value()))
        {
            m_EnergyJoules = static_cast<double>(delta.value()) / 1'000'000.0;
        }
    }
}

uint32_t HwmonPowerManager::GetPowerUsage() const
{
    if (m_PowerSamples.empty())
    {
        return 0;
    }

    return static_cast<uint32_t>(std::accumulate(m_PowerSamples.cbegin(), m_PowerSamples.cend(), uint64_t(0))
            / m_PowerSamples.size());
}

double HwmonPowerManager::GetTemperature() const
{
    if (m_TempSamples.empty())
    {
        return 0.0;
    }

    return static_cast<double>(std::accumulate(m_TempSamples.cbegin(), m_TempSamples.cend(), uint64_t(0)))
            / static_cast<double>(m_TempSamples.size());
}

uint32_t HwmonPowerManager::GetSMFrequency() const
{
    if (m_SMFreqSamples.empty())
    {
        return 0;
    }

    return static_cast<uint32_t>(std::accumulate(m_SMFreqSamples.cbegin(), m_SMFreqSamples.cend(), uint64_t(0))
            / m_SMFreqSamples.size());
}

uint32_t HwmonPowerManager::GetMemoryFrequency() const
{
    if (m_MemFreqSamples.empty())
    {
        return 0;
    }

    return static_cast<uint32_t>(std::accumulate(m_MemFreqSamples.cbegin(), m_MemFreqSamples.cend(), uint64_t(0))
            / m_MemFreqSamples.size());
}

int32_t HwmonPowerManager::GetFanSpeed() const
{
    int64_t fanSpeedSum = 0;
    size_t validSamples = 0;

    for (const auto sample : m_FanSpeedSamples)
    {
        if (sample >= 0)
        {
            fanSpeedSum += sample;
            ++validSamples;
        }
    }

    if (validSamples == 0)
    {
        return -1;
    }

    return static_cast<int32_t>(fanSpeedSum / static_cast<int64_t>(validSamples));
}

std::optional<double> HwmonPowerManager::GetFanSpeedPercent() const
{
    return m_FanSpeedPercent;
}

bool HwmonPowerManager::HasEnergyCounter() const
{
    return m_EnergyCounterAvailable;
}

bool HwmonPowerManager::HasPowerData() const
{
    return !m_PowerSamples.empty();
}

bool HwmonPowerManager::HasTemperatureData() const
{
    return !m_TempSamples.empty();
}

bool HwmonPowerManager::HasSMFrequencyData() const
{
    return !m_SMFreqSamples.empty();
}

bool HwmonPowerManager::HasMemoryFrequencyData() const
{
    return !m_MemFreqSamples.empty();
}

bool HwmonPowerManager::HasFanSpeedData() const
{
    for (const auto sample : m_FanSpeedSamples)
    {
        if (sample >= 0)
        {
            return true;
        }
    }

    return false;
}

bool HwmonPowerManager::HasEnergyData() const
{
    return m_EnergyJoules.has_value();
}

std::optional<uint32_t> HwmonPowerManager::ReadPowerMilliwatts() const
{
    const std::string& powerPath = !m_Paths.powerInput.empty() ? m_Paths.powerInput : m_Paths.powerAverage;

    if (const auto microwatts = ReadInteger(powerPath))
    {
        return GetPowerMilliwatts(microwatts.value());
    }

    return std::nullopt;
}

std::optional<uint32_t> HwmonPowerManager::ReadTemperatureCelsius() const
{
    if (const auto millidegrees = ReadInteger(m_Paths.tempInput))
    {
        return GetTemperatureCelsius(millidegrees.value());
    }

    return std::nullopt;
}

std::optional<uint32_t> HwmonPowerManager::ReadSMFrequencyMhz() const
{
    if (const auto hertz = ReadInteger(m_Paths.freqSmInput))
    {
        if (const auto frequency = GetFrequencyMhz(hertz.value()))
        {
            return frequency;
        }
    }

    return ReadDrmFrequencyMhz(m_Paths.freqSmDrm);
}

std::optional<uint32_t> HwmonPowerManager::ReadMemoryFrequencyMhz() const
{
    if (const auto hertz = ReadInteger(m_Paths.freqMemInput))
    {
        if (const auto frequency = GetFrequencyMhz(hertz.value()))
        {
            return frequency;
        }
    }

    return ReadDrmFrequencyMhz(m_Paths.freqMemDrm);
}

std::optional<int32_t> HwmonPowerManager::ReadFanSpeedRpm() const
{
    if (const auto rpm = ReadInteger(m_Paths.fanInput))
    {
        return GetFanSpeedRpm(rpm.value());
    }

    return std::nullopt;
}

std::optional<double> HwmonPowerManager::GetEnergyConsumption() const
{
    return m_EnergyJoules;
}

void HwmonPowerManager::CollectSamples()
{
    auto previous = std::chrono::steady_clock::now();
    auto nextDeadline = previous + std::chrono::nanoseconds(m_SamplingInterval);
    std::optional<uint64_t> previousEnergyUj;
    const bool useEnergyCounter = m_EnergyCounterAvailable;
    const bool useDirectPower = !m_Paths.powerInput.empty() || !m_Paths.powerAverage.empty();

    if (useEnergyCounter)
    {
        if (const auto energy = ReadInteger(m_Paths.energyInput))
        {
            previousEnergyUj = GetEnergyCounter(energy.value());

            if (!previousEnergyUj.has_value())
            {
                LogMetricIssue(Metric::Energy, "energy1_input returned an invalid initial counter value");
            }
        }
        else
        {
            LogMetricIssue(Metric::Energy, "energy1_input could not be read at sampling start");
        }
    }

    double integratedJoules = 0.0;
    bool hasSamples = false;

    while (!m_StopFlag.load())
    {
        std::this_thread::sleep_until(nextDeadline);

        if (m_StopFlag.load())
        {
            break;
        }

        nextDeadline += std::chrono::nanoseconds(m_SamplingInterval);

        const auto now = std::chrono::steady_clock::now();
        const double deltaSeconds =
            std::chrono::duration_cast<std::chrono::duration<double>>(now - previous).count();
        previous = now;

        if (useDirectPower)
        {
            const std::string& powerPath = !m_Paths.powerInput.empty() ? m_Paths.powerInput : m_Paths.powerAverage;

            if (const auto microwatts = ReadInteger(powerPath))
            {
                if (const auto powerMilliwatts = GetPowerMilliwatts(microwatts.value()))
                {
                    m_PowerSamples.push_back(powerMilliwatts.value());
                    integratedJoules += static_cast<double>(powerMilliwatts.value()) / 1'000.0 * deltaSeconds;
                    hasSamples = true;
                }
                else
                {
                    LogMetricIssue(Metric::Power, "power input returned invalid telemetry");
                }
            }
            else if (!powerPath.empty())
            {
                LogMetricIssue(Metric::Power, "power input could not be read");
            }
        }
        if (useEnergyCounter)
        {
            if (const auto energy = ReadInteger(m_Paths.energyInput))
            {
                const auto current = GetEnergyCounter(energy.value());

                if (!current.has_value())
                {
                    LogMetricIssue(Metric::Energy, "energy1_input returned an invalid counter value");
                    m_EnergyCounterDiscontinuity = true;
                    previousEnergyUj.reset();
                }
                else if (!previousEnergyUj.has_value())
                {
                    previousEnergyUj = current;
                }
                else if (const auto delta = CounterDelta(previousEnergyUj.value(), current.value()))
                {
                    if (deltaSeconds > 0.0)
                    {
                        const double deltaJoules = static_cast<double>(delta.value()) / 1'000'000.0;
                        const double powerMilliwatts = deltaJoules / deltaSeconds * 1'000.0;

                        if (powerMilliwatts <= static_cast<double>(std::numeric_limits<uint32_t>::max()))
                        {
                            m_PowerSamples.push_back(static_cast<uint32_t>(powerMilliwatts));
                        }

                        integratedJoules += deltaJoules;
                        hasSamples = true;
                    }

                    previousEnergyUj = current;
                }
                else
                {
                    m_EnergyCounterDiscontinuity = true;
                    LogMetricIssue(Metric::Energy, "energy1_input decreased unexpectedly; skipping this interval");
                    previousEnergyUj = current;
                }
            }
            else
            {
                LogMetricIssue(Metric::Energy, "energy1_input could not be read mid-stream; skipping this interval");
                m_EnergyCounterDiscontinuity = true;
                previousEnergyUj.reset();
            }
        }

        if (!m_Paths.tempInput.empty())
        {
            if (const auto temperature = ReadInteger(m_Paths.tempInput))
            {
                if (const auto temperatureCelsius = GetTemperatureCelsius(temperature.value()))
                {
                    m_TempSamples.push_back(temperatureCelsius.value());
                }
                else
                {
                    LogMetricIssue(Metric::Temperature, "temp1_input returned invalid telemetry");
                }
            }
            else
            {
                LogMetricIssue(Metric::Temperature, "temp1_input could not be read");
            }
        }

        if (m_HasFan)
        {
            if (const auto fan = ReadInteger(m_Paths.fanInput))
            {
                if (const auto fanRpm = GetFanSpeedRpm(fan.value()))
                {
                    m_FanSpeedSamples.push_back(fanRpm.value());
                }
                else
                {
                    LogMetricIssue(Metric::Fan, "fan1_input returned invalid telemetry");
                    m_FanSpeedSamples.push_back(-1);
                }
            }
            else
            {
                LogMetricIssue(Metric::Fan, "fan1_input could not be read");
                m_FanSpeedSamples.push_back(-1);
            }
        }
        else
        {
            m_FanSpeedSamples.push_back(-1);
        }

        const auto smFrequencyMhz = ReadSMFrequencyMhz();

        if (smFrequencyMhz.has_value())
        {
            m_SMFreqSamples.push_back(smFrequencyMhz.value());
        }
        else if (!m_Paths.freqSmInput.empty() || !m_Paths.freqSmDrm.empty())
        {
            LogMetricIssue(Metric::SmFrequency, "SM frequency input could not be read");
        }

        const auto memoryFrequencyMhz = ReadMemoryFrequencyMhz();

        if (memoryFrequencyMhz.has_value())
        {
            m_MemFreqSamples.push_back(memoryFrequencyMhz.value());
        }
        else if (!m_Paths.freqMemInput.empty() || !m_Paths.freqMemDrm.empty())
        {
            LogMetricIssue(Metric::MemoryFrequency, "memory frequency input could not be read");
        }
    }

    if (!hasSamples)
    {
        return;
    }

    if (!m_EnergyCounterDiscontinuity && m_EnergyStartUj.has_value() && previousEnergyUj.has_value())
    {
        if (const auto delta = CounterDelta(m_EnergyStartUj.value(), previousEnergyUj.value()))
        {
            // Prefer the directly differenced counter over the integrated taps.
            m_EnergyJoules = static_cast<double>(delta.value()) / 1'000'000.0;
        }
        else if (integratedJoules > 0.0)
        {
            m_EnergyJoules = integratedJoules;
        }
    }
    else if (integratedJoules > 0.0)
    {
        m_EnergyJoules = integratedJoules;
    }
}

} // namespace ktt

#endif // KTT_POWER_USAGE_HWMON
