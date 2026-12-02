/** @file DeviceIdentity.h
  * Internal device identity used to correlate compute-api devices with power backends and sysfs
  * hwmon nodes. BDF is the primary key; UUID is used when no PCI address is available. Not public API.
  */
#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <string>

namespace ktt
{

/** @struct DeviceIdentity
  * Portable device identity. PCI BDF is normalized to lower-case "dddd:bb:dd.f"; UUID is normalized
  * by removing braces and dashes and lower-casing hexadecimal digits.
  */
struct DeviceIdentity
{
    std::string pciBdf;
    std::string uuid;
    uint32_t pciVendorId = 0;
    uint32_t pciDeviceId = 0;

    bool HasPciBdf() const
    {
        return !pciBdf.empty();
    }

    bool HasUuid() const
    {
        return !uuid.empty();
    }

    bool IsEmpty() const
    {
        return pciBdf.empty() && uuid.empty() && pciVendorId == 0 && pciDeviceId == 0;
    }
};

inline std::string Trim(const std::string& value)
{
    const auto begin = value.find_first_not_of(" \t\r\n");

    if (begin == std::string::npos)
    {
        return {};
    }

    const auto end = value.find_last_not_of(" \t\r\n");
    return value.substr(begin, end - begin + 1);
}

inline std::string ToLowerAscii(std::string value)
{
    std::transform(value.begin(), value.end(), value.begin(),
        [](const unsigned char character) { return static_cast<char>(std::tolower(character)); });
    return value;
}

inline std::string NormalizePciBdf(const std::string& value)
{
    std::string normalized = ToLowerAscii(Trim(value));

    if (normalized.empty())
    {
        return {};
    }

    if (std::count(normalized.begin(), normalized.end(), ':') == 1)
    {
        normalized = "0000:" + normalized;
    }

    if (normalized.find(':') == std::string::npos || normalized.find('.') == std::string::npos)
    {
        return {};
    }

    return normalized;
}

inline std::string NormalizeUuid(const std::string& value)
{
    std::string normalized;

    for (const char character : Trim(value))
    {
        if (character == '{' || character == '}' || character == '-')
        {
            continue;
        }

        if (std::isxdigit(static_cast<unsigned char>(character)))
        {
            normalized.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(character))));
        }
    }

    return normalized;
}

inline std::string FormatPciBdf(const uint32_t domain, const uint32_t bus, const uint32_t device,
    const uint32_t function)
{
    char buffer[32] = {};
    std::snprintf(buffer, sizeof(buffer), "%04x:%02x:%02x.%x", domain, bus, device, function);
    return NormalizePciBdf(buffer);
}

inline std::string FormatUuid(const uint8_t* bytes, const size_t size)
{
    static constexpr char digits[] = "0123456789abcdef";
    std::string result;
    result.reserve(size * 2);

    for (size_t i = 0; i < size; ++i)
    {
        result.push_back(digits[(bytes[i] >> 4) & 0x0F]);
        result.push_back(digits[bytes[i] & 0x0F]);
    }

    return result;
}

inline bool MatchesDeviceIdentity(const DeviceIdentity& left, const DeviceIdentity& right)
{
    if (!left.pciBdf.empty() && !right.pciBdf.empty())
    {
        return NormalizePciBdf(left.pciBdf) == NormalizePciBdf(right.pciBdf);
    }

    if (!left.uuid.empty() && !right.uuid.empty())
    {
        return NormalizeUuid(left.uuid) == NormalizeUuid(right.uuid);
    }

    return false;
}

} // namespace ktt
