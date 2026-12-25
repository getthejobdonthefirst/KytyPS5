/* insn_test.elf: the usual segments, with the memory its cases use at a fixed address. */
PHDRS {
	ro PT_LOAD FILEHDR PHDRS FLAGS(4);
	text PT_LOAD FLAGS(5);
	data PT_LOAD FLAGS(6);
	scratch PT_LOAD FLAGS(6);
}
SECTIONS {
	. = 0x400000 + SIZEOF_HEADERS;
	.rodata : { *(.rodata*) } :ro
	. = ALIGN(4096);
	.text : { *(.text*) } :text
	. = ALIGN(4096);
	.data : { *(.data*) } :data
	.bss : { *(.bss*) *(COMMON) } :data
	. = 0x700000;
	.scratch : { *(.scratch) } :scratch
	/DISCARD/ : { *(.comment) *(.note*) *(.eh_frame*) }
}
