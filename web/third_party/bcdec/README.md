# bcdec

`bcdec.h` v0.985 from https://github.com/iOrange/bcdec (Sergii Kudlai), unmodified. It decodes
BC1-BC7 blocks; `src/texture_web.cpp` uses it to decode compressed textures on the CPU for
WebGPU devices without `texture-compression-bc` (many ARM GPUs). Dual-licensed MIT or Unlicense;
the license text is at the end of the header.
