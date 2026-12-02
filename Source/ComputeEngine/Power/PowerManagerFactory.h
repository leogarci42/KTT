/** @file PowerManagerFactory.h
  * Internal factory selecting the power-sampling backend for a device. Only backends compiled in
  * via KTT_POWER_USAGE_* build flags are eligible, and only those matching the compute API are
  * attempted (OpenCL context: AMD-SMI, Level Zero, hwmon; CUDA context: NVML). Not public API.
  */
#pragma once

#if defined(KTT_POWER_USAGE_ROCM) || defined(KTT_POWER_USAGE_LEVEL_ZERO) || defined(KTT_POWER_USAGE_NVML) || defined(KTT_POWER_USAGE_HWMON)

#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <string>

#include <ComputeEngine/Power/DeviceIdentity.h>
#include <ComputeEngine/Power/EnergyTracker.h>
#include <KttTypes.h>

namespace ktt
{

class EnergyTracker;
class OpenClContext;
class CudaContext;

/** @class PowerManagerFactory
  * Internal factory selecting the power-sampling backend for a device. Returns nullptr when no
  * eligible backend initializes; callers continue tuning without power data (fail-soft).
  */
class PowerManagerFactory
{
public:
    /** @enum Backend
      * Power-sampling backend. Auto picks the best eligible match; None disables collection.
      */
    enum class Backend
    {
        Auto,
        AmdSmi,
        LevelZero,
        Nvml,
        Hwmon,
        None
    };

    /** @struct VendorInfo
      * Device identity used for backend selection.
      * @var VendorInfo::vendorString Platform vendor string; set from pciVendorId by DetectVendorInfo.
      * @var VendorInfo::pciVendorId PCI vendor id (0x10DE Nvidia, 0x1002 AMD, 0x8086 Intel); selection key,
      * 0 means unknown.
      * @var VendorInfo::pciDeviceId PCI device id, informational.
      * @var VendorInfo::isApu True for APUs and integrated GPUs (e.g. Intel UHD); forces the Hwmon fallback
      * in DetectBestBackend, whose readings may include SoC-shared power domains.
      * @var VendorInfo::isDiscreteGpu True for discrete GPUs; informational.
      * @var VendorInfo::platform Platform label; DetectVendorInfo derives it from pciVendorId unless overridden.
      * @var VendorInfo::identity PCI BDF/UUID identity; BDF is preferred for matching compute-api and sysfs devices.
      */
    struct VendorInfo
    {
        std::string vendorString;
        uint32_t pciVendorId = 0;
        uint32_t pciDeviceId = 0;
        bool isApu = false;
        bool isDiscreteGpu = false;
        std::string platform;
        DeviceIdentity identity;
    };

    /** @fn static std::unique_ptr<EnergyTracker> Create(Backend preferredBackend, const VendorInfo& vendorInfo,
      * const void* context, const DeviceIndex deviceIndex, const uint32_t samplingFrequency,
      * const std::set<Backend>& allowedBackends)
      * Creates the backend for a device. The context must match the backend family: OpenClContext* for
      * AmdSmi, LevelZero and Hwmon; CudaContext* for Nvml (Hwmon ignores it and reads sysfs instead).
      * @param preferredBackend Backend to use, or Auto for best eligible match with a functional probe
      * (about 100 ms sampling window) and Hwmon fallback; None returns nullptr. Explicit backends are
      * used as-is when allowed, without probing or fallback.
      * @param vendorInfo Device identity; selection matches on pciVendorId (0 selects Hwmon fallback only).
      * @param context Device context of the matching family (see above); mismatched types return nullptr.
      * @param deviceIndex Index of the tuned device.
      * @param samplingFrequency Sampling rate in Hz.
      * @param allowedBackends Backends compiled in and permitted by the engine; others are never attempted.
      * @return Owning pointer to the backend, or nullptr when none applies or initialization fails.
      */
    static std::unique_ptr<EnergyTracker> Create(
        Backend preferredBackend,
        const VendorInfo& vendorInfo,
        const void* context,  // OpenClContext* or CudaContext*, matching the allowed backends
        const DeviceIndex deviceIndex,
        const uint32_t samplingFrequency,
        const std::set<Backend>& allowedBackends);

    /** @fn static Backend DetectBestBackend(const VendorInfo& vendorInfo, const std::set<Backend>& allowedBackends)
      * Picks the preferred eligible backend: APUs and integrated GPUs always yield Hwmon; Nvidia prefers
      * Nvml then Hwmon; AMD prefers AmdSmi then Hwmon; Intel prefers LevelZero then Hwmon; unknown vendors
      * yield Hwmon when allowed, else None.
      * @param vendorInfo Device identity; matching uses isApu first, then pciVendorId.
      * @param allowedBackends Eligible backends; empty set yields None.
      * @return Best eligible backend, or None when nothing applies.
      */
    static Backend DetectBestBackend(const VendorInfo& vendorInfo, const std::set<Backend>& allowedBackends);

    /** @fn static VendorInfo DetectVendorInfo(uint32_t pciVendorId, uint32_t pciDeviceId, const std::string& platform = "")
      * Builds device identity from PCI ids with a platform label.
      * @param pciVendorId PCI vendor id.
      * @param pciDeviceId PCI device id.
      * @param platform Platform label, stored verbatim.
      * @return Populated vendor info.
      */
    static VendorInfo DetectVendorInfo(uint32_t pciVendorId, uint32_t pciDeviceId, const std::string& platform = "");

private:
    static std::unique_ptr<EnergyTracker> CreateAmdSmi(const void* context, const DeviceIndex deviceIndex,
        const uint32_t samplingFrequency, const DeviceIdentity& identity);
    static std::unique_ptr<EnergyTracker> CreateLevelZero(const void* context, const DeviceIndex deviceIndex,
        const uint32_t samplingFrequency, const DeviceIdentity& identity);
    static std::unique_ptr<EnergyTracker> CreateNvml(const void* context, const DeviceIndex deviceIndex,
        const uint32_t samplingFrequency, const DeviceIdentity& identity);
    static std::unique_ptr<EnergyTracker> CreateHwmon(const void* context, const DeviceIndex deviceIndex,
        const uint32_t samplingFrequency, const DeviceIdentity& identity);
};

} // namespace ktt

#endif // KTT_POWER_USAGE_ROCM || KTT_POWER_USAGE_LEVEL_ZERO || KTT_POWER_USAGE_NVML || KTT_POWER_USAGE_HWMON
