// A program that crashes the way NHL's UI overlay thread did: a function reads a field of the
// object it was given, and the object is null. tests/crash_test.mjs checks what the crash report
// says about it: the fault, the calls that led there, their code, the memory they work on, the
// thread's own last system calls and the ones that failed.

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
#define OPEN             "1G3lF1Gg1k8" // sceKernelOpen

typedef u64 (*GetTime)(void);

// The object that Show hands to Count, null here, is in a holder that only Show knows.
struct Holder {
	const char* name;
	const u16*  object;
	u64         shown;
};
static struct Holder holder = {"scoreboard", 0, 7};
static struct Holder* volatile the_holder = &holder;

// The count 0x30 bytes into the object: movzwl 0x30(%rbx), like NHL's movzwl 0x30(%rdi).
__attribute__((noinline)) static int Count(const u16* object, GetTime get_time) {
	get_time();
	return object[0x18];
}
__attribute__((noinline)) static int Show(struct Holder* h, GetTime get_time) {
	return Count(h->object, get_time) + (int)h->shown;
}

void _start(void) {
	GetTime get_time = (GetTime)IMPORTS->resolve(GET_PROCESS_TIME);
	int (*open)(const char*, int, int) = (int (*)(const char*, int, int))IMPORTS->resolve(OPEN);
	for (int i = 0; i < 3; i++) {
		open("/app0/no_such_file.dat", 0, 0);
	}
	get_time();
	IMPORTS->exit(Show(the_holder, get_time));
}
