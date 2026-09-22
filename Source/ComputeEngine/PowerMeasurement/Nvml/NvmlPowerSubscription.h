#pragma once

#if defined(KTT_POWER_USAGE_NVML)

#include <cupti.h>

#include <ComputeEngine/Cuda/CuptiLegacy/CuptiKtt.h>

namespace ktt
{

class EnergyTracker;

class NvmlPowerSubscription
{
public:
    explicit NvmlPowerSubscription(EnergyTracker& energyTracker);
    ~NvmlPowerSubscription();

private:
    EnergyTracker& m_EnergyTracker;
    CUpti_SubscriberHandle m_Subscriber;

    static void CUPTIAPI CollectPowerCallback(void* data, CUpti_CallbackDomain domain, CUpti_CallbackId id,
        const CUpti_CallbackData* info);
};

} // namespace ktt

#endif // KTT_POWER_USAGE_NVML
