// A program that crashes the way NHL's UI overlay thread did: a function reads a field of the
// object it was given, and the object is null. tests/crash_test.mjs checks what the crash report
// says about it: the fault, the calls that led there and the thread's own last system calls.

#include "hle_abi.h"

typedef unsigned short     u16;
typedef unsigned int       u32;
typedef unsigned long long u64;

struct Imports {
	void (*print)(const char* text);
	void (*present)(const u32* rgba, u32 width, u32 height);
	u64 (*get_time_us)(void);
	u32 (*get_buttons)(void);
	void (*exit)(int code);
	void* (*resolve)(const char* nid);
};
#define IMPORTS ((volatile struct Imports*)KYTY_WEB_IMPORT_TABLE_ADDR)

#define GET_PROCESS_TIME "4J2sUJmuHZQ" // sceKernelGetProcessTime

// The count 0x30 bytes into the object: movzwl 0x30(%rdi), as in NHL.
__attribute__((noinline)) static int Count(const u16* object) {
	return object[0x18];
}
__attribute__((noinline)) static int Show(const u16* object) {
	return Count(object) + 1;
}

void _start(void) {
	u64 (*get_time)(void) = (u64(*)(void))IMPORTS->resolve(GET_PROCESS_TIME);
	get_time();
	get_time();
	const u16* volatile nothing = 0;
	IMPORTS->exit(Show(nothing));
}
