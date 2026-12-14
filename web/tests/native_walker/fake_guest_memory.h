// FakeGuestMemory for the browser SRT walker, used when KytyPS5's SRT walker tests are built
// against web/src/srt_walker_web.cpp. The desktop version completes faulting walker loads in a
// signal handler; the web walker asks a reader instead, so this one reads host memory when it is
// mapped and otherwise asks the test's reader, or reads zero, as the desktop handler does.
#include "srt_walker_web.h"

#include <sys/uio.h>
#include <unistd.h>

class FakeGuestMemory {
public:
  explicit FakeGuestMemory(Libs::Graphics::ShaderRecompiler::IR::SrtMemoryReader reader = nullptr,
                           void *userdata = nullptr) {
    Current() = {reader, userdata};
    Libs::Graphics::ShaderRecompiler::IR::SetSrtGuestRead(Read);
  }
  ~FakeGuestMemory() {
    Current() = {};
    Libs::Graphics::ShaderRecompiler::IR::SetSrtGuestRead(Read);
  }
  FakeGuestMemory(const FakeGuestMemory &) = delete;
  FakeGuestMemory &operator=(const FakeGuestMemory &) = delete;

  static uint32_t Read(uint64_t address) {
    uint32_t word = 0;
    iovec local{&word, sizeof(word)};
    iovec remote{reinterpret_cast<void *>(address), sizeof(word)};
    if (process_vm_readv(getpid(), &local, 1, &remote, 1, 0) == sizeof(word)) return word;
    const auto [reader, userdata] = Current();
    return reader != nullptr && reader(userdata, address, {&word, 1}) ? word : 0u;
  }

private:
  using Reader = std::pair<Libs::Graphics::ShaderRecompiler::IR::SrtMemoryReader, void *>;
  static Reader &Current() {
    static thread_local Reader reader;
    return reader;
  }
};

// Walks outside a FakeGuestMemory scope read mapped host memory too.
inline const bool kFakeGuestMemoryDefault = [] {
  Libs::Graphics::ShaderRecompiler::IR::SetSrtGuestRead(FakeGuestMemory::Read);
  return true;
}();
