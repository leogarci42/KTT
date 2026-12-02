#include <catch.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>

#include <Api/Output/ComputationResult.h>
#include <Output/JsonConverters.h>
#include <Output/XmlConverters.h>

#if defined(KTT_POWER_USAGE_HWMON)
#include <ComputeEngine/PowerMeasurement/HwMon/HwMonPowerManager.h>
#endif

namespace
{

namespace fs = std::filesystem;
using namespace std::chrono_literals;

class TempSysfs
{
public:
    TempSysfs()
    {
        static uint64_t counter = 0;
        const auto unique = std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()) + "_" + std::to_string(counter++);
        m_Root = fs::temp_directory_path() / ("ktt_power_tests_" + unique);
        fs::create_directories(m_Root / "class" / "drm");
    }

    ~TempSysfs()
    {
        std::error_code error;
        fs::remove_all(m_Root, error);
    }

    const fs::path& GetRoot() const
    {
        return m_Root;
    }

    void Write(const fs::path& path, const std::string& content) const
    {
        fs::create_directories(path.parent_path());
        fs::path temporary = path;
        temporary += ".tmp";
        {
            std::ofstream file(temporary);
            file << content << '\n';
        }
        fs::rename(temporary, path);
    }

    fs::path AddCard(const int index, const std::string& driver, const uint32_t vendorId) const
    {
        const fs::path card = m_Root / "class" / "drm" / ("card" + std::to_string(index));
        const fs::path device = card / "device";
        Write(device / "vendor", vendorId == 0x8086 ? "0x8086" : "0x1002");
        Write(device / "device", "0x1234");
        const fs::path hwmon = device / "hwmon" / "hwmon0";
        Write(hwmon / "name", driver);
        return hwmon;
    }

private:
    fs::path m_Root;
};

#if defined(KTT_POWER_USAGE_HWMON)

fs::path AddAmdCard(const TempSysfs& sysfs, const int index, const uint32_t powerMicrowatts)
{
    const fs::path hwmon = sysfs.AddCard(index, "amdgpu", 0x1002);
    sysfs.Write(hwmon / "power1_input", std::to_string(powerMicrowatts));
    return hwmon;
}

TEST_CASE("Hwmon selects the hwmon node matching the DRM card index", "[power][hwmon]")
{
    TempSysfs sysfs;
    AddAmdCard(sysfs, 0, 5'000'000);
    AddAmdCard(sysfs, 1, 25'000'000);

    ktt::HwmonPowerManager manager(1, sysfs.GetRoot().string(), 100);

    REQUIRE(manager.ReadPowerMilliwatts().has_value());
    REQUIRE(manager.ReadPowerMilliwatts().value() == 25'000);
}

TEST_CASE("Hwmon prefers a matching PCI BDF over the DRM card index", "[power][hwmon]")
{
    TempSysfs sysfs;
    const fs::path first = AddAmdCard(sysfs, 0, 5'000'000);
    const fs::path second = AddAmdCard(sysfs, 1, 25'000'000);
    sysfs.Write(first.parent_path().parent_path() / "uevent", "PCI_SLOT_NAME=0000:00:02.0");
    sysfs.Write(second.parent_path().parent_path() / "uevent", "PCI_SLOT_NAME=0000:01:00.0");

    ktt::DeviceIdentity identity;
    identity.pciBdf = "0000:01:00.0";
    ktt::HwmonPowerManager manager(0, sysfs.GetRoot().string(), 100, identity);

    REQUIRE(manager.ReadPowerMilliwatts().has_value());
    REQUIRE(manager.ReadPowerMilliwatts().value() == 25'000);
}

TEST_CASE("Hwmon matches a UUID when PCI BDF is unavailable", "[power][hwmon]")
{
    TempSysfs sysfs;
    const fs::path first = AddAmdCard(sysfs, 0, 5'000'000);
    const fs::path second = AddAmdCard(sysfs, 1, 25'000'000);
    sysfs.Write(first.parent_path().parent_path() / "unique_id", "1111111111111111");
    sysfs.Write(second.parent_path().parent_path() / "unique_id", "2222222222222222");

    ktt::DeviceIdentity identity;
    identity.uuid = "2222222222222222";
    ktt::HwmonPowerManager manager(0, sysfs.GetRoot().string(), 100, identity);

    REQUIRE(manager.ReadPowerMilliwatts().has_value());
    REQUIRE(manager.ReadPowerMilliwatts().value() == 25'000);
}

TEST_CASE("Hwmon falls back to DRM frequency files when hwmon nodes are absent", "[power][hwmon]")
{
    TempSysfs sysfs;
    const fs::path hwmon = AddAmdCard(sysfs, 0, 10'000'000);
    const fs::path device = hwmon.parent_path().parent_path();

    sysfs.Write(device / "pp_dpm_sclk", "0: 500Mhz\n1: 1200Mhz *");
    sysfs.Write(device / "pp_dpm_mclk", "0: 800Mhz\n1: 1000Mhz *");

    ktt::HwmonPowerManager manager(0, sysfs.GetRoot().string(), 100);

    REQUIRE(manager.ReadSMFrequencyMhz().has_value());
    REQUIRE(manager.ReadSMFrequencyMhz().value() == 1200);
    REQUIRE(manager.ReadMemoryFrequencyMhz().has_value());
    REQUIRE(manager.ReadMemoryFrequencyMhz().value() == 1000);
}

TEST_CASE("Hwmon matches labelled frequency inputs instead of fixed indices", "[power][hwmon]")
{
    TempSysfs sysfs;
    const fs::path hwmon = AddAmdCard(sysfs, 0, 10'000'000);

    sysfs.Write(hwmon / "freq3_label", "mclk");
    sysfs.Write(hwmon / "freq3_input", "900000000");
    sysfs.Write(hwmon / "freq7_label", "sclk");
    sysfs.Write(hwmon / "freq7_input", "1500000000");

    ktt::HwmonPowerManager manager(0, sysfs.GetRoot().string(), 100);

    REQUIRE(manager.ReadSMFrequencyMhz().has_value());
    REQUIRE(manager.ReadSMFrequencyMhz().value() == 1500);
    REQUIRE(manager.ReadMemoryFrequencyMhz().has_value());
    REQUIRE(manager.ReadMemoryFrequencyMhz().value() == 900);
}

TEST_CASE("Hwmon records a measurement window around sampled power", "[power][hwmon]")
{
    TempSysfs sysfs;
    AddAmdCard(sysfs, 0, 10'000'000);

    ktt::HwmonPowerManager manager(0, sysfs.GetRoot().string(), 100);
    manager.StartCollection();
    std::this_thread::sleep_for(60ms);
    manager.EndCollection();

    REQUIRE(manager.HasMeasurementWindow());
    REQUIRE(manager.GetMeasurementWindow() >= static_cast<ktt::Nanoseconds>(std::chrono::nanoseconds(40ms).count()));
    REQUIRE(manager.HasPowerData());
    REQUIRE(manager.GetPowerUsage() == 10'000);
}

TEST_CASE("Hwmon uses the AMD energy counter when available", "[power][hwmon]")
{
    TempSysfs sysfs;
    const fs::path hwmon = AddAmdCard(sysfs, 0, 10'000'000);
    sysfs.Write(hwmon / "energy1_input", "1000000");

    ktt::HwmonPowerManager manager(0, sysfs.GetRoot().string(), 100);
    REQUIRE(manager.HasEnergyCounter());

    manager.StartCollection();
    std::this_thread::sleep_for(40ms);
    sysfs.Write(hwmon / "energy1_input", "3000000");
    std::this_thread::sleep_for(20ms);
    manager.EndCollection();

    REQUIRE(manager.GetEnergyConsumption().has_value());
    REQUIRE(manager.GetEnergyConsumption().value() == Approx(2.0).margin(1e-6));
}

TEST_CASE("Hwmon handles a 32-bit energy counter wrap", "[power][hwmon]")
{
    TempSysfs sysfs;
    const fs::path hwmon = AddAmdCard(sysfs, 0, 10'000'000);
    sysfs.Write(hwmon / "energy1_input", "4294967280");

    ktt::HwmonPowerManager manager(0, sysfs.GetRoot().string(), 1);
    manager.StartCollection();
    sysfs.Write(hwmon / "energy1_input", "16");
    manager.EndCollection();

    REQUIRE(manager.GetEnergyConsumption().has_value());
    REQUIRE(manager.GetEnergyConsumption().value() == Approx(32.0e-6).margin(1e-9));
}

TEST_CASE("Hwmon reads Intel GPU frequency from DRM card directory", "[power][hwmon][intel]")
{
    TempSysfs sysfs;
    const fs::path card = sysfs.GetRoot() / "class" / "drm" / "card0";
    const fs::path device = card / "device";
    sysfs.Write(device / "vendor", "0x8086");
    sysfs.Write(device / "device", "0x56a0");
    const fs::path hwmon = device / "hwmon" / "hwmon0";
    sysfs.Write(hwmon / "name", "i915");
    sysfs.Write(hwmon / "power1_input", "5000000");
    sysfs.Write(hwmon / "energy1_input", "1000000");
    sysfs.Write(hwmon / "temp1_input", "45000");
    sysfs.Write(hwmon / "fan1_input", "1200");
    sysfs.Write(hwmon / "fan1_max", "2500");
    const fs::path drmCard = device / "drm" / "card0";
    sysfs.Write(drmCard / "gt_cur_freq_mhz", "1200");

    ktt::HwmonPowerManager manager(0, sysfs.GetRoot().string(), 100);
    REQUIRE(manager.HasEnergyCounter());
    REQUIRE(manager.ReadSMFrequencyMhz().has_value());
    REQUIRE(manager.ReadSMFrequencyMhz().value() == 1200);
    REQUIRE(manager.ReadTemperatureCelsius().has_value());
    REQUIRE(manager.ReadTemperatureCelsius().value() == 45);
    REQUIRE(manager.ReadFanSpeedRpm().has_value());
    REQUIRE(manager.ReadFanSpeedRpm().value() == 1200);
}

TEST_CASE("Hwmon reads Intel Xe tile frequency from tile/gt/freq hierarchy", "[power][hwmon][intel]")
{
    TempSysfs sysfs;
    const fs::path card = sysfs.GetRoot() / "class" / "drm" / "card0";
    const fs::path device = card / "device";
    sysfs.Write(device / "vendor", "0x8086");
    sysfs.Write(device / "device", "0x56a0");
    const fs::path hwmon = device / "hwmon" / "hwmon0";
    sysfs.Write(hwmon / "name", "xe");
    sysfs.Write(hwmon / "power1_input", "5000000");
    sysfs.Write(hwmon / "energy1_input", "1000000");
    const fs::path xeFreq = device / "tile0" / "gt0" / "freq0" / "cur_freq";
    sysfs.Write(xeFreq, "1500");

    ktt::HwmonPowerManager manager(0, sysfs.GetRoot().string(), 100);
    REQUIRE(manager.HasEnergyCounter());
    REQUIRE(manager.ReadSMFrequencyMhz().has_value());
    REQUIRE(manager.ReadSMFrequencyMhz().value() == 1500);
}

#endif // KTT_POWER_USAGE_HWMON

TEST_CASE("ComputationResult prefers the measurement window for derived energy", "[power][computation]")
{
    ktt::ComputationResult result("kernel");
    result.SetDurationData(32'000'000, 0, 0);
    result.SetPowerUsage(1'000);

    REQUIRE_FALSE(result.HasMeasurementWindow());
    REQUIRE(result.GetEnergyConsumption() == Approx(0.032).margin(1e-9));

    result.SetMeasurementWindow(2'000'000'000);

    REQUIRE(result.HasMeasurementWindow());
    REQUIRE(result.GetMeasurementWindow() == 2'000'000'000);
    REQUIRE(result.GetEnergyConsumption() == Approx(2.0).margin(1e-9));
}

TEST_CASE("ComputationResult only serializes an available measurement window", "[power][computation]")
{
    ktt::ComputationResult result("kernel");
    result.SetDurationData(1'000'000, 0, 0);

    ktt::json withoutWindow = result;
    REQUIRE_FALSE(withoutWindow.contains("MeasurementWindow"));

    result.SetMeasurementWindow(2'000'000);
    ktt::json withWindow = result;
    REQUIRE(withWindow.contains("MeasurementWindow"));

    pugi::xml_document document;
    pugi::xml_node root = document.append_child("Root");
    ktt::AppendComputationResult(root, result);

    const pugi::xml_node node = root.child("ComputationResult");
    REQUIRE_FALSE(node.attribute("MeasurementWindow").empty());

    const ktt::ComputationResult parsed = ktt::ParseComputationResult(node);
    REQUIRE(parsed.HasMeasurementWindow());
    REQUIRE(parsed.GetMeasurementWindow() == 2'000'000);
}

} // namespace

#if defined(KTT_POWER_USAGE_HWMON) && defined(KTT_POWER_USAGE_LEVEL_ZERO)
#include <ComputeEngine/Power/CompositePowerManager.h>

class FakeEnergyTracker final : public ktt::EnergyTracker
{
public:
    explicit FakeEnergyTracker(const bool hasPower, const bool hasTemp, const bool hasFan,
        const uint32_t powerVal, const double tempVal, const int32_t fanVal,
        const bool hasEnergy, const double energyVal)
        : m_HasPower(hasPower), m_HasTemp(hasTemp), m_HasFan(hasFan),
          m_PowerVal(powerVal), m_TempVal(tempVal), m_FanVal(fanVal),
          m_HasEnergy(hasEnergy), m_EnergyVal(energyVal) {}

    void StartCollectionImpl() override {}
    void EndCollectionImpl() override {}

    uint32_t GetPowerUsage() const override { return m_HasPower ? m_PowerVal : 0; }
    double GetTemperature() const override { return m_HasTemp ? m_TempVal : 0.0; }
    uint32_t GetSMFrequency() const override { return 0; }
    uint32_t GetMemoryFrequency() const override { return 0; }
    int32_t GetFanSpeed() const override { return m_HasFan ? m_FanVal : -1; }
    std::optional<double> GetFanSpeedPercent() const override { return std::nullopt; }
    bool HasPowerData() const override { return m_HasPower; }
    bool HasTemperatureData() const override { return m_HasTemp; }
    bool HasSMFrequencyData() const override { return false; }
    bool HasMemoryFrequencyData() const override { return false; }
    bool HasFanSpeedData() const override { return m_HasFan; }
    bool HasEnergyCounter() const override { return m_HasEnergy; }
    std::optional<double> GetEnergyConsumption() const override
    {
        return m_HasEnergy ? std::optional<double>(m_EnergyVal) : std::nullopt;
    }

private:
    const bool m_HasPower, m_HasTemp, m_HasFan;
    const uint32_t m_PowerVal;
    const double m_TempVal;
    const int32_t m_FanVal;
    const bool m_HasEnergy;
    const double m_EnergyVal;
};

TEST_CASE("CompositePowerManager prefers primary metrics and falls back to secondary", "[power][composite]")
{
    auto primary = std::make_unique<FakeEnergyTracker>(true, false, false, 10000, 0.0, -1, true, 2.0);
    auto secondary = std::make_unique<FakeEnergyTracker>(false, true, true, 0, 55.0, 1500, false, 0.0);
    ktt::CompositePowerManager composite(std::move(primary), std::move(secondary));

    REQUIRE(composite.HasPowerData());
    REQUIRE(composite.GetPowerUsage() == 10000);
    REQUIRE(composite.HasTemperatureData());
    REQUIRE(composite.GetTemperature() == 55.0);
    REQUIRE(composite.HasFanSpeedData());
    REQUIRE(composite.GetFanSpeed() == 1500);
    REQUIRE(composite.GetFanSpeed() >= 0);
    REQUIRE(composite.HasEnergyCounter());
    REQUIRE(composite.GetEnergyConsumption().has_value());
    REQUIRE(composite.GetEnergyConsumption().value() == Approx(2.0));
}

TEST_CASE("CompositePowerManager primary missing energy falls back to secondary", "[power][composite]")
{
    auto primary = std::make_unique<FakeEnergyTracker>(true, false, false, 10000, 0.0, -1, false, 0.0);
    auto secondary = std::make_unique<FakeEnergyTracker>(false, false, false, 0, 0.0, -1, true, 3.5);
    ktt::CompositePowerManager composite(std::move(primary), std::move(secondary));

    REQUIRE(composite.HasPowerData());
    REQUIRE(composite.GetPowerUsage() == 10000);
    REQUIRE(composite.HasEnergyCounter());
    REQUIRE(composite.GetEnergyConsumption().has_value());
    REQUIRE(composite.GetEnergyConsumption().value() == Approx(3.5));
}
#endif // KTT_POWER_USAGE_HWMON && KTT_POWER_USAGE_LEVEL_ZERO