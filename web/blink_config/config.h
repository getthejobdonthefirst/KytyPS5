// Blink feature configuration for the KytyPS5 web build (Emscripten).
//
// Blink normally generates this file with its configure script. The web build only uses Blink's
// CPU interpreter and page tables, so threads, sockets, the JIT, and the filesystem layers are off.

#ifndef BLINK_CONFIG_H_
#define BLINK_CONFIG_H_

#define DISABLE_JIT
#define DISABLE_THREADS
#define DISABLE_SOCKETS
#define DISABLE_OVERLAYS
#define DISABLE_VFS
#define DISABLE_ANCILLARY
#define DISABLE_STRACE
#define DISABLE_NANFIX

#define HAVE_INT128
#define HAVE_MAP_ANONYMOUS
#define HAVE_REALPATH
#define HAVE_SCHED_H
#define HAVE_MEMCCPY
#define HAVE_STRCHRNUL
#define HAVE_VASPRINTF
#define HAVE_FMA
#define HAVE_FMAF

#endif /* BLINK_CONFIG_H_ */
