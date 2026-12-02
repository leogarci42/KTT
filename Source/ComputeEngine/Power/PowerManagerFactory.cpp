#if defined(KTT_POWER_USAGE_ROCM) || defined(KTT_POWER_USAGE_LEVEL_ZERO) || defined(KTT_POWER_USAGE_NVML) || defined(KTT_POWER_USAGE_HWMON)

#include <memory>
#include <string>
#include <thread>
#include <chrono>
#include <initializer_list>

#include <Api/KttException.h>
#include <ComputeEngine/Power/PowerManagerFactory.h>
#include <Utility/Logger/Logger.h>

#if defined(KTT_POWER_USAGE_ROCM)
#include <ComputeEngine/PowerMeasurement/AmdSmi/AmdSmiPowerManager.h>
#endif

#if defined(KTT_POWER_USAGE_LEVEL_ZERO)
#include <ComputeEngine/PowerMeasurement/LevelZero/LevelZeroPowerManager.h>
#endif

#if defined(KTT_POWER_USAGE_NVML)
#include <ComputeEngine/PowerMeasurement/Nvml/NvmlPowerManager.h>
#endif

#if defined(KTT_POWER_USAGE_HWMON)
#include <ComputeEngine/PowerMeasurement/HwMon/HwMonPowerManager.h>
#endif

#include <ComputeEngine/Power/CompositePowerManager.h>

namespace ktt
{

namespace
{
std::string BackendToString(PowerManagerFactory::Backend backend)
{
    switch (backend)
    {
        case PowerManagerFactory::Backend::Auto: return "Auto";
        case PowerManagerFactory::Backend::AmdSmi: return "AmdSmi";
        case PowerManagerFactory::Backend::LevelZero: return "LevelZero";
        case PowerManagerFactory::Backend::Nvml: return "Nvml";
        case PowerManagerFactory::Backend::Hwmon: return "Hwmon";
        case PowerManagerFactory::Backend::None: return "None";
    }
    return "Unknown";
}

bool ProbeFunctional(EnergyTracker& manager)
{
    try
    {
        manager.StartCollection();
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        manager.EndCollection();
        return manager.HasFunctionalSensors();
    }
    catch (const std::exception&)
    {
        return false;
    }
}
} // namespace

PowerManagerFactory::VendorInfo PowerManagerFactory::DetectVendorInfo(uint32_t pciVendorId, uint32_t pciDeviceId, const std::string& platform)
{
    VendorInfo info;
    info.pciVendorId = pciVendorId;
    info.pciDeviceId = pciDeviceId;

    if (pciVendorId == 0x1002) // AMD
    {
        info.vendorString = "AMD";
        info.platform = "AMD";
    }
    else if (pciVendorId == 0x8086) // Intel
    {
        info.vendorString = "Intel";
        info.platform = "Intel";
    }
    else if (pciVendorId == 0x10DE) // NVIDIA
    {
        info.vendorString = "NVIDIA";
        info.platform = "NVIDIA";
    }
    else
    {
        info.vendorString = "Unknown";
        info.platform = "Unknown";
    }

    info.pciVendorId = pciVendorId;
    info.pciDeviceId = pciDeviceId;
    info.identity.pciVendorId = pciVendorId;
    info.identity.pciDeviceId = pciDeviceId;

    if (!platform.empty())
    {
        info.platform = platform;
    }

    return info;
}

PowerManagerFactory::Backend PowerManagerFactory::DetectBestBackend(const VendorInfo& vendorInfo,
    const std::set<Backend>& allowedBackends)
{
    const auto firstAllowed = [&allowedBackends](std::initializer_list<Backend> candidates)
    {
        for (const Backend backend : candidates)
        {
            if (allowedBackends.find(backend) != allowedBackends.cend())
            {
                return backend;
            }
        }
        return Backend::None;
    };

    // Hwmon fallback for APU / iGPU
    if (vendorInfo.isApu)
    {
        Logger::LogInfo("PowerManagerFactory: APU/integrated GPU detected, using hwmon fallback. "
            "Note: integrated readings may include SoC-shared power domains.");
        return firstAllowed({Backend::Hwmon});
    }

    // NVIDIA -> NVML
    if (vendorInfo.pciVendorId == 0x10DE)
    {
        return firstAllowed({Backend::Nvml, Backend::Hwmon});
    }

    // AMD -> AmdSmi (ROCm)
    if (vendorInfo.pciVendorId == 0x1002)
    {
        return firstAllowed({Backend::AmdSmi, Backend::Hwmon});
    }

    // Intel -> LevelZero (Level Zero Sysman)
    if (vendorInfo.pciVendorId == 0x8086)
    {
        return firstAllowed({Backend::LevelZero, Backend::Hwmon});
    }

    // Unknown vendor -> Hwmon fallback whenever allowed
    if (allowedBackends.find(Backend::Hwmon) != allowedBackends.cend())
    {
        return Backend::Hwmon;
    }

    return Backend::None;
}

std::unique_ptr<EnergyTracker> PowerManagerFactory::Create(
    Backend preferredBackend,
    const VendorInfo& vendorInfo,
    const void* context,
    const DeviceIndex deviceIndex,
    const uint32_t samplingFrequency,
    const std::set<Backend>& allowedBackends)
{
    Backend backend = preferredBackend;

    if (backend == Backend::Auto)
    {
        VendorInfo resolvedInfo;
        resolvedInfo.vendorString = vendorInfo.vendorString;
        resolvedInfo.pciVendorId = vendorInfo.pciVendorId;
        resolvedInfo.pciDeviceId = vendorInfo.pciDeviceId;
        resolvedInfo.isApu = vendorInfo.isApu;
        resolvedInfo.isDiscreteGpu = vendorInfo.isDiscreteGpu;
        resolvedInfo.platform = vendorInfo.platform;
        resolvedInfo.identity = vendorInfo.identity;
        backend = DetectBestBackend(resolvedInfo, allowedBackends);
    }
    else if (allowedBackends.find(backend) == allowedBackends.cend())
    {
        Logger::LogWarning("PowerManagerFactory: explicitly requested backend "
            + BackendToString(backend) + " is not allowed for this compute API, ignoring request");
        return nullptr;
    }

    if (backend == Backend::None)
    {
        Logger::LogInfo("PowerManagerFactory: No suitable power backend for vendor " + std::to_string(vendorInfo.pciVendorId));
        return nullptr;
    }

    Logger::LogInfo("PowerManagerFactory: Creating power manager with backend: " + BackendToString(backend));

    bool hwmonAttempted = false;
    auto createHwmon = [&]() -> std::unique_ptr<EnergyTracker>
    {
        if (hwmonAttempted || allowedBackends.find(Backend::Hwmon) == allowedBackends.cend())
        {
            return nullptr;
        }

        hwmonAttempted = true;
        std::unique_ptr<EnergyTracker> hwmon;

        try
        {
            hwmon = CreateHwmon(context, deviceIndex, samplingFrequency, vendorInfo.identity);
        }
        catch (const KttException& e)
        {
            Logger::LogWarning("PowerManagerFactory: Failed to create Hwmon power manager: " + std::string(e.what()));
            return nullptr;
        }

        if (hwmon == nullptr || !ProbeFunctional(*hwmon))
        {
            Logger::LogInfo("PowerManagerFactory: Hwmon fallback reported no usable sensors");
            return nullptr;
        }

        return hwmon;
    };

    auto tryHwmon = [&]() -> std::unique_ptr<EnergyTracker>
    {
        auto hwmon = createHwmon();
        if (hwmon)
        {
            backend = Backend::Hwmon;
        }
        return hwmon;
    };

    try
    {
        std::unique_ptr<EnergyTracker> manager;

        switch (backend)
        {
#if defined(KTT_POWER_USAGE_ROCM)
            case Backend::AmdSmi:
                manager = CreateAmdSmi(context, deviceIndex, samplingFrequency, vendorInfo.identity);
                break;
#endif
#if defined(KTT_POWER_USAGE_LEVEL_ZERO)
            case Backend::LevelZero:
                manager = CreateLevelZero(context, deviceIndex, samplingFrequency, vendorInfo.identity);
                break;
#endif
#if defined(KTT_POWER_USAGE_NVML)
            case Backend::Nvml:
                manager = CreateNvml(context, deviceIndex, samplingFrequency, vendorInfo.identity);
                break;
#endif
#if defined(KTT_POWER_USAGE_HWMON)
            case Backend::Hwmon:
                manager = CreateHwmon(context, deviceIndex, samplingFrequency, vendorInfo.identity);
                break;
#endif
            default:
                Logger::LogInfo("PowerManagerFactory: backend " + BackendToString(backend)
                    + " is not compiled in, trying Hwmon fallback");
                return tryHwmon();
        }

        if (preferredBackend == Backend::Auto && backend != Backend::Hwmon
            && manager != nullptr)
        {
            if (!ProbeFunctional(*manager))
            {
                Logger::LogInfo("PowerManagerFactory: " + BackendToString(backend)
                    + " reported no usable sensors, falling back to Hwmon");
                manager = createHwmon();
                if (manager)
                {
                    backend = Backend::Hwmon;
                }
            }
            else if (backend == Backend::LevelZero)
            {
                if (auto hwmon = createHwmon())
                {
                    Logger::LogInfo("PowerManagerFactory: combining LevelZero Sysman with hwmon "
                        "to fill telemetry unsupported by Sysman");
                    return std::make_unique<CompositePowerManager>(std::move(manager), std::move(hwmon));
                }
            }
        }

        return manager;
    }
    catch (const KttException& e)
    {
        Logger::LogWarning("PowerManagerFactory: Failed to create power manager (" + BackendToString(backend) + "): " + e.what());

        if (preferredBackend == Backend::Auto)
        {
            return tryHwmon();
        }

        return nullptr;
    }
}

std::unique_ptr<EnergyTracker> PowerManagerFactory::CreateAmdSmi(const void* context, const DeviceIndex deviceIndex,
    const uint32_t samplingFrequency, const DeviceIdentity& identity)
{
#if defined(KTT_POWER_USAGE_ROCM)
    return std::make_unique<RocmPowerManager>(*static_cast<const OpenClContext*>(context), deviceIndex, samplingFrequency, identity);
#else
    (void)context;
    (void)deviceIndex;
    (void)samplingFrequency;
    (void)identity;
    return nullptr;
#endif
}

std::unique_ptr<EnergyTracker> PowerManagerFactory::CreateLevelZero(const void* context, const DeviceIndex deviceIndex,
    const uint32_t samplingFrequency, const DeviceIdentity& identity)
{
#if defined(KTT_POWER_USAGE_LEVEL_ZERO)
    return std::make_unique<LevelZeroPowerManager>(*static_cast<const OpenClContext*>(context), deviceIndex, samplingFrequency, identity);
#else
    (void)context;
    (void)deviceIndex;
    (void)samplingFrequency;
    (void)identity;
    return nullptr;
#endif
}

std::unique_ptr<EnergyTracker> PowerManagerFactory::CreateNvml(const void* context, const DeviceIndex deviceIndex,
    const uint32_t samplingFrequency, const DeviceIdentity& identity)
{
#if defined(KTT_POWER_USAGE_NVML)
    return std::make_unique<NvmlPowerManager>(*static_cast<const CudaContext*>(context), deviceIndex, samplingFrequency, identity);
#else
    (void)context;
    (void)deviceIndex;
    (void)samplingFrequency;
    (void)identity;
    return nullptr;
#endif
}

std::unique_ptr<EnergyTracker> PowerManagerFactory::CreateHwmon(const void* context, const DeviceIndex deviceIndex,
    const uint32_t samplingFrequency, const DeviceIdentity& identity)
{
    (void)context; 
#if defined(KTT_POWER_USAGE_HWMON)
    return std::make_unique<HwmonPowerManager>(deviceIndex, "/sys", samplingFrequency, identity);
#else
    (void)deviceIndex;
    (void)samplingFrequency;
    (void)identity;
    return nullptr;
#endif
}

} // namespace ktt

#endif // KTT_POWER_USAGE_ROCM || KTT_POWER_USAGE_LEVEL_ZERO || KTT_POWER_USAGE_NVML || KTT_POWER_USAGE_HWMON
