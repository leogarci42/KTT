#include <Commands/ObjectiveCommand.h>
#include <TunerContext.h>

namespace ktt
{

ObjectiveCommand::ObjectiveCommand(const ObjectiveSpec& spec) :
    m_Spec(spec)
{}

void ObjectiveCommand::Execute(TunerContext& context)
{
    // Factory creates a fresh objective per kernel, so global + per-kernel commands can
    // each install their own instance. Per-kernel commands run after global ones and
    // overwrite via SetTuningObjective (which clears configuration data).
    context.GetTuner().SetTuningObjective(context.GetKernelId(), CreateObjective(m_Spec));
}

CommandPriority ObjectiveCommand::GetPriority() const
{
    return CommandPriority::Objective;
}

const ObjectiveSpec& ObjectiveCommand::GetSpec() const
{
    return m_Spec;
}

} // namespace ktt
