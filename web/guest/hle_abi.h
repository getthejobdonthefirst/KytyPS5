// ABI shared by the web loader and guest test programs.
//
// A guest program does not link against PS5 system libraries. Instead it reads its imports from a
// table at a fixed guest address, which the web loader fills with the addresses of trap stubs.
// When the CPU interpreter reaches a stub, the loader runs the matching host function (HLE) and
// returns to the guest. This stands in for KytyPS5's runtime linker, which resolves real PS5 imports
// by NID.

#ifndef KYTY_WEB_GUEST_HLE_ABI_H_
#define KYTY_WEB_GUEST_HLE_ABI_H_

#define KYTY_WEB_IMPORT_TABLE_ADDR 0x0000000010000000ull
#define KYTY_WEB_STUB_BASE         0x0000000010010000ull
#define KYTY_WEB_STUB_STRIDE       16u

enum KytyWebHle {
	KYTY_WEB_HLE_PRINT = 0,    // void print(const char* text)
	KYTY_WEB_HLE_PRESENT,      // void present(const uint32_t* rgba, uint32_t width, uint32_t height)
	KYTY_WEB_HLE_GET_TIME_US,  // uint64_t get_time_us(void)
	KYTY_WEB_HLE_GET_BUTTONS,  // uint32_t get_buttons(void)
	KYTY_WEB_HLE_EXIT,         // void exit(int code)
	KYTY_WEB_HLE_RESOLVE,      // void* resolve(const char* nid): the PS5 function with that NID,
	                           // served by the web build like a libkernel import (for tests)
	KYTY_WEB_HLE_COUNT
};

// Button bits returned by get_buttons().
#define KYTY_WEB_BUTTON_UP    0x01u
#define KYTY_WEB_BUTTON_DOWN  0x02u
#define KYTY_WEB_BUTTON_LEFT  0x04u
#define KYTY_WEB_BUTTON_RIGHT 0x08u
#define KYTY_WEB_BUTTON_CROSS 0x10u

#endif /* KYTY_WEB_GUEST_HLE_ABI_H_ */
