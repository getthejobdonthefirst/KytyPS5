// Translation of SSE/SSE2 instructions to WebAssembly (scalar float ops and 128-bit SIMD).

#ifndef KYTY_WEB_JIT_SSE_H_
#define KYTY_WEB_JIT_SSE_H_

#include "jit/emitter.h"

namespace Jit {

// Emits code for one decoded SSE instruction (in.kind == Kind::Sse). `flags` says whether flags
// written by the instruction (comiss/ucomiss) can be observed later.
void EmitSse(Emitter& e, const X64::Insn& in, uint64_t at, uint64_t next, uint32_t idx, bool flags);

} // namespace Jit

#endif /* KYTY_WEB_JIT_SSE_H_ */
