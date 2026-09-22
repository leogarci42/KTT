#pragma once

#include <Api/Objective/ObjectiveFactory.h>
#include <TunerCommand.h>

namespace ktt
{

class ObjectiveCommand : public TunerCommand
{
public:
    ObjectiveCommand() = default;
    explicit ObjectiveCommand(const ObjectiveSpec& spec);

    virtual void Execute(TunerContext& context) override;
    virtual CommandPriority GetPriority() const override;

    const ObjectiveSpec& GetSpec() const;

private:
    ObjectiveSpec m_Spec;
};

} // namespace ktt
