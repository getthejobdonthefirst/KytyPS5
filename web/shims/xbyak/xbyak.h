// Browser build: KytyPS5's x86 SRT walker can't run in WebAssembly, so the
// recompiler only needs this type to exist for ResourcePlan::srt_code.
#pragma once
namespace Xbyak {
class CodeGenerator {
public:
	virtual ~CodeGenerator() = default;
};
} // namespace Xbyak
