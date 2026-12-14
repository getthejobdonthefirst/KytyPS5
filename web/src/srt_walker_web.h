// Guest memory access for the browser SRT walker (srt_walker_web.cpp). The desktop walker loads
// guest memory directly and completes faulting loads in a signal handler; in the browser the
// guest's memory lives in the CPU emulator, so the emulator installs a reader here.
#pragma once

#include <cstdint>

namespace Libs::Graphics::ShaderRecompiler::IR {

// Returns the DWORD at a guest address, or zero when nothing is mapped there.
using SrtGuestRead = uint32_t (*)(uint64_t address);
void SetSrtGuestRead(SrtGuestRead read);

} // namespace Libs::Graphics::ShaderRecompiler::IR
