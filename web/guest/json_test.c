// Json2 test for the KytyPS5 web proof of concept. Like kernel_test.c, it calls the web build's
// functions by NID (through the test-only resolve() call in hle_abi.h) and checks what they do:
// sce::Json values, strings, arrays and objects built in the program's own memory (with the
// layouts the library's C++ classes have), parsing (numbers typed as KytyPS5 types them, escapes,
// errors that leave the value as it was), serializing, copies and assignments (also of a value
// into its own child), array iterators, the empty values getters hand out for another type, and
// freed values being reused.
//
// tests/kernel_test.mjs runs it (node web/tests/kernel_test.mjs json_test.elf). Every check prints
// a line only when it fails; the program ends with "N checks, F failed" and "done".


#include "hle_abi.h"

typedef unsigned char      u8;
typedef unsigned short     u16;
typedef unsigned int       u32;
typedef unsigned long long u64;
typedef long long          i64;

struct Imports {
	void (*print)(const char* text);
	void (*present)(const u32* rgba, u32 width, u32 height);
	u64 (*get_time_us)(void);
	u32 (*get_buttons)(void);
	void (*exit)(int code);
	void* (*resolve)(const char* nid);
};
#define IMPORTS ((volatile struct Imports*)KYTY_WEB_IMPORT_TABLE_ADDR)

void* memset(void* d, int c, unsigned long n) {
	u8* p = (u8*)d;
	while (n--) *p++ = (u8)c;
	return d;
}
void* memcpy(void* d, const void* s, unsigned long n) {
	u8*       p = (u8*)d;
	const u8* q = (const u8*)s;
	while (n--) *p++ = *q++;
	return d;
}

// --- Output ---

// --- Output ---

static char g_out[4096];
static int  g_len;
static void Put(const char* s) {
	while (*s && g_len < (int)sizeof(g_out) - 1) g_out[g_len++] = *s++;
	g_out[g_len] = 0;
}
static void PutHex(u64 v) {
	char b[17];
	for (int i = 15; i >= 0; i--, v >>= 4) b[i] = "0123456789abcdef"[v & 15];
	b[16] = 0;
	Put(b);
}
static void PutDec(u64 v) {
	char b[21];
	int  i = 20;
	b[i]   = 0;
	do {
		b[--i] = (char)('0' + v % 10);
		v /= 10;
	} while (v);
	Put(b + i);
}
static void Flush(void) {
	IMPORTS->print(g_out);
	g_len    = 0;
	g_out[0] = 0;
}

static int g_checks, g_failed;
static void Check(int ok, const char* name, u64 got) {
	g_checks++;
	if (!ok) {
		g_failed++;
		Put("FAIL ");
		Put(name);
		Put(": got 0x");
		PutHex(got);
		Put("\n");
		Flush();
	}
}
#define EXPECT(name, cond)          Check((cond) != 0, name, 0)
#define EXPECT_EQ(name, got, want)  do { u64 g_ = (u64)(got); Check(g_ == (u64)(want), name, g_); } while (0)
#define EXPECT_INT(name, got, want) do { int g_ = (int)(got); Check(g_ == (int)(want), name, (u32)g_); } while (0)

// --- Calling functions by NID ---

typedef u64 (*Fn)(u64, u64, u64, u64, u64, u64, u64, u64);
static Fn K(const char* nid) {
	return (Fn)IMPORTS->resolve(nid);
}
#define C0(nid)                         K(nid)(0, 0, 0, 0, 0, 0, 0, 0)
#define C1(nid, a)                      K(nid)((u64)(a), 0, 0, 0, 0, 0, 0, 0)
#define C2(nid, a, b)                   K(nid)((u64)(a), (u64)(b), 0, 0, 0, 0, 0, 0)
#define C3(nid, a, b, c)                K(nid)((u64)(a), (u64)(b), (u64)(c), 0, 0, 0, 0, 0)
#define C4(nid, a, b, c, d)             K(nid)((u64)(a), (u64)(b), (u64)(c), (u64)(d), 0, 0, 0, 0)
#define C5(nid, a, b, c, d, e)          K(nid)((u64)(a), (u64)(b), (u64)(c), (u64)(d), (u64)(e), 0, 0, 0)
#define C6(nid, a, b, c, d, e, f)       K(nid)((u64)(a), (u64)(b), (u64)(c), (u64)(d), (u64)(e), (u64)(f), 0, 0)
#define C7(nid, a, b, c, d, e, f, g)    K(nid)((u64)(a), (u64)(b), (u64)(c), (u64)(d), (u64)(e), (u64)(f), (u64)(g), 0)
#define C8(nid, a, b, c, d, e, f, g, h) K(nid)((u64)(a), (u64)(b), (u64)(c), (u64)(d), (u64)(e), (u64)(f), (u64)(g), (u64)(h))

typedef u64 (*DoubleFn)(void* self, double d);

// --- sce::Json ---

#define J_MEM_ALLOCATOR_CTOR       "-hJRce8wn1U"
#define J_MEM_ALLOCATOR_DTOR       "OcAgPxcq5Vk"
#define J_INIT_PARAM_CTOR          "WSOuge5IsCg"
#define J_INIT_PARAM_SET_ALLOCATOR "I2QC8PYhJWY"
#define J_INIT_PARAM_SET_BUFFER    "Eu95jmqn5Rw"
#define J_INIT_PARAM_SET_FLOATS    "WVZBP4IyM+E"
#define J_INITIALIZER_CTOR         "cK6bYHf-Q5E"
#define J_INITIALIZE               "IXW-z8pggfg"
#define J_TERMINATE                "PR5k1penBLM"
#define J_INITIALIZER_DTOR         "RujUxbr3haM"
#define J_SET_NULL_CALLBACK        "+drDFyAS6u4"
#define J_VALUE_CTOR               "qBMjqyBn3OM"
#define J_VALUE_COPY_CTOR          "fSb2oQTNrgA"
#define J_VALUE_TYPE_CTOR          "CbrT3dwDILo"
#define J_VALUE_BOOL_CTOR          "UeuWT+yNdCQ"
#define J_VALUE_INT_CTOR           "0lLK8+kDqmE"
#define J_VALUE_DOUBLE_CTOR        "sOmU4vnx3s0"
#define J_VALUE_CSTRING_CTOR       "b9V6fmppLXY"
#define J_VALUE_STRING_CTOR        "sZIoMRGO+jk"
#define J_VALUE_ARRAY_CTOR         "iZeYfOxtMRg"
#define J_VALUE_OBJECT_CTOR        "3xUXnmUkXfo"
#define J_VALUE_DTOR               "WTtYf+cNnXI"
#define J_VALUE_CLEAR              "FIjXN2TkuTs"
#define J_VALUE_ASSIGN             "4zrm6VrgIAw"
#define J_VALUE_SET_BOOL           "5yHuiWXo2gg"
#define J_VALUE_SET_INT            "QxVVYhP-mvg"
#define J_VALUE_SET_UINT           "SIe1ZmW7e7s"
#define J_VALUE_SET_DOUBLE         "BSmWDIkV4w4"
#define J_VALUE_SET_STRING         "6l3Bv2gysNc"
#define J_VALUE_SET_TYPE           "IKQimvG9Wqs"
#define J_VALUE_SET_OBJECT         "dFCphqnd+a4"
#define J_VALUE_GET_TYPE           "SHtAad20YYM"
#define J_VALUE_GET_BOOLEAN        "zTwZdI8AZ5Y"
#define J_VALUE_GET_INTEGER        "DIxvoy7Ngvk"
#define J_VALUE_GET_REAL           "3qrge7L-AU4"
#define J_VALUE_GET_STRING         "epJ6x2LV0kU"
#define J_VALUE_GET_ARRAY          "ONT8As5R1ug"
#define J_VALUE_GET_OBJECT         "IlsmvBtMkak"
#define J_VALUE_REFER_ARRAY        "nM5XqdeXFPw"
#define J_VALUE_REFER_OBJECT       "-NxEk7XLkDY"
#define J_VALUE_COUNT              "RBw+4NukeGQ"
#define J_VALUE_INDEX_STRING       "HwDt5lD9Bfo"
#define J_VALUE_INDEX_UINT         "XlWbvieLj2M"
#define J_VALUE_REFER_KEY          "wLsJlmgEIaI"
#define J_VALUE_TO_STRING          "Ncel8t2Rrpc"
#define J_VALUE_SERIALIZE          "R7FDWtcN6f8"
#define J_PARSE                    "S5JxQnoGF3E"
#define J_STRING_CTOR              "qSmqLXXCPas"
#define J_STRING_CSTR_CTOR         "9KUZFjI1IxA"
#define J_STRING_DTOR              "cG1VE2HMl6c"
#define J_STRING_ASSIGN            "cn9svYGWKDQ"
#define J_STRING_C_STR             "L1KAkYWml-M"
#define J_STRING_LENGTH            "EUH+EmT-v9E"
#define J_ARRAY_CTOR               "JP-PtKMiI1E"
#define J_ARRAY_DTOR               "HJ8GpRT1aiw"
#define J_ARRAY_PUSH_BACK          "zQtLRTqceMY"
#define J_ARRAY_BACK               "bAM9Qwofus0"
#define J_ARRAY_SIZE               "rQGJeNjOuUk"
#define J_ARRAY_BEGIN              "bcH5EnFE2xY"
#define J_ARRAY_END                "WXF2ihRF+B8"
#define J_ITER_NOT_EQUAL           "5AZPp99ogrc"
#define J_ITER_DEREF               "wcgr5mte7T8"
#define J_ITER_INCREMENT           "w5+VCznos5E"
#define J_ITER_DTOR                "9yLjn46Ypfs"
#define J_OBJECT_CTOR              "OJPTonqdg0I"
#define J_OBJECT_COPY_CTOR         "a+W7HHlwpBs"
#define J_OBJECT_DTOR              "5JmzZt8twAo"
#define J_OBJECT_ASSIGN            "urOpESTBZmo"
#define J_OBJECT_INDEX             "ERuf9y0DY84"
#define J_OBJECT_CLEAR             "oH8aBmLU+fc"

#define ERR_PARSE   0x80848101
#define ERR_INVALID 0x80848120

enum { T_NULL, T_BOOLEAN, T_INTEGER, T_UINTEGER, T_REAL, T_STRING, T_ARRAY, T_OBJECT };

// The guest-visible layouts.
typedef struct {
	u64 parent, root, payload;
	u32 padding, type;
} Value;
typedef struct {
	u64 impl;
} JString;
typedef struct {
	u64 impl;
} JArray;
typedef struct {
	u64 impl;
} JObject;
typedef struct {
	u64 position;
} Iter;

static u64 StrLen(const char* s) {
	u64 n = 0;
	while (s[n]) n++;
	return n;
}
static int StrEq(const char* a, const char* b) {
	if (!a || !b) return 0;
	while (*a && *a == *b) a++, b++;
	return *a == *b;
}
static int BytesEq(const char* a, const char* b, u64 n) {
	for (u64 i = 0; i < n; i++)
		if (a[i] != b[i]) return 0;
	return 1;
}

static JString g_text; // what Serialize and ToString write

static const char* CStr(void* s) {
	return (const char*)C1(J_STRING_C_STR, s);
}
static u32 Parse(Value* v, const char* text) {
	return (u32)C3(J_PARSE, v, text, StrLen(text));
}
static const char* Ser(Value* v) {
	EXPECT_INT("serialize", C2(J_VALUE_SERIALIZE, v, &g_text), 0);
	return CStr(&g_text);
}
static const char* ToStr(Value* v) {
	C2(J_VALUE_TO_STRING, v, &g_text);
	return CStr(&g_text);
}
static Value* Key(Value* v, const char* key) {
	return (Value*)C2(J_VALUE_INDEX_STRING, v, key);
}
static Value* At(Value* v, u64 i) {
	return (Value*)C2(J_VALUE_INDEX_UINT, v, i);
}
static i64 Int(Value* v) {
	return *(i64*)C1(J_VALUE_GET_INTEGER, v);
}
static u32 Type(Value* v) {
	return (u32)C1(J_VALUE_GET_TYPE, v);
}
static void ExpectText(const char* name, const char* got, const char* want) {
	int ok = StrEq(got, want);
	if (!ok) {
		Put("FAIL ");
		Put(name);
		Put(": got '");
		Put(got ? got : "(null)");
		Put("'\n");
		Flush();
	}
	g_checks++;
	g_failed += !ok;
}

static void TestInit(void) {
	u8 param[40], init[64], alloc[64];
	memset(param, 0xff, sizeof(param));
	EXPECT_EQ("InitParameter2 ctor returns this", C1(J_INIT_PARAM_CTOR, param), (u64)param);
	int zero = 1;
	for (int i = 0; i < 40; i++) zero &= param[i] == 0;
	EXPECT("InitParameter2 zeroed", zero);
	C3(J_INIT_PARAM_SET_ALLOCATOR, param, 0x1111, 0x2222);
	EXPECT_EQ("allocator", *(u64*)param, 0x1111);
	EXPECT_EQ("allocator user data", *(u64*)(param + 8), 0x2222);
	C2(J_INIT_PARAM_SET_BUFFER, param, 4096);
	EXPECT_EQ("file buffer size", *(u64*)(param + 16), 4096);
	C2(J_INIT_PARAM_SET_FLOATS, param, 1);
	EXPECT_EQ("special float format", *(u32*)(param + 24), 1);
	EXPECT_EQ("MemAllocator ctor", C1(J_MEM_ALLOCATOR_CTOR, alloc), (u64)alloc);
	EXPECT_EQ("Initializer ctor", C1(J_INITIALIZER_CTOR, init), (u64)init);
	EXPECT_INT("initialize", C2(J_INITIALIZE, init, param), 0);
	EXPECT_INT("setGlobalNullAccessCallback", C3(J_SET_NULL_CALLBACK, init, 0, 0), 0);
	EXPECT_EQ("String ctor", C1(J_STRING_CTOR, &g_text), (u64)&g_text);
	ExpectText("new String is empty", CStr(&g_text), "");
}

static void TestParse(void) {
	static const char doc[] =
	    "{\"name\":\"NHL\",\"year\":27,\"neg\":-5,\"pi\":3.25,\"ok\":true,\"nothing\":null,"
	    " \"list\" : [ 1, \"two\", {\"three\":3} ],\"esc\":\"a\\\"b\\\\c\\n\\u00e9\\ud83d\\ude00\"}";
	Value v;
	C1(J_VALUE_CTOR, &v);
	EXPECT_INT("new Value is null", v.type, T_NULL);
	EXPECT_INT("parse", C3(J_PARSE, &v, doc, sizeof(doc)), 0); // the size counts the NUL
	EXPECT_INT("document type", Type(&v), T_OBJECT);
	EXPECT_INT("document type at 28", v.type, T_OBJECT);
	EXPECT_INT("members", C1(J_VALUE_COUNT, &v), 8);

	Value* name = Key(&v, "name");
	EXPECT_INT("string type", Type(name), T_STRING);
	EXPECT_EQ("member's parent", name->parent, (u64)&v);
	ExpectText("string", CStr((void*)C1(J_VALUE_GET_STRING, name)), "NHL");
	EXPECT_EQ("string length", C1(J_STRING_LENGTH, (void*)C1(J_VALUE_GET_STRING, name)), 3);
	EXPECT_INT("unsigned integer", Type(Key(&v, "year")), T_UINTEGER);
	EXPECT_EQ("unsigned value", Int(Key(&v, "year")), 27);
	EXPECT_INT("signed integer", Type(Key(&v, "neg")), T_INTEGER);
	EXPECT_EQ("signed value", Int(Key(&v, "neg")), (u64)-5);
	EXPECT_INT("real", Type(Key(&v, "pi")), T_REAL);
	EXPECT_EQ("real value", *(u64*)C1(J_VALUE_GET_REAL, Key(&v, "pi")), 0x400A000000000000ull);
	EXPECT_EQ("real payload at 16", Key(&v, "pi")->payload, 0x400A000000000000ull);
	EXPECT_INT("boolean", Type(Key(&v, "ok")), T_BOOLEAN);
	EXPECT_EQ("boolean value", *(u8*)C1(J_VALUE_GET_BOOLEAN, Key(&v, "ok")), 1);
	EXPECT_INT("null", Type(Key(&v, "nothing")), T_NULL);
	EXPECT_INT("missing member", Type(Key(&v, "missing")), T_NULL);
	EXPECT_INT("member of a non-object", Type(Key(name, "x")), T_NULL);
	EXPECT_EQ("count of a string", C1(J_VALUE_COUNT, name), 0);

	const char* esc = CStr((void*)C1(J_VALUE_GET_STRING, Key(&v, "esc")));
	EXPECT_EQ("escaped string length", StrLen(esc), 12);
	EXPECT("escapes", BytesEq(esc, "a\"b\\c\n\xc3\xa9\xf0\x9f\x98\x80", 12));

	Value* list = Key(&v, "list");
	EXPECT_INT("array", Type(list), T_ARRAY);
	EXPECT_EQ("array count", C1(J_VALUE_COUNT, list), 3);
	EXPECT_EQ("element 0", Int(At(list, 0)), 1);
	ExpectText("element 1", CStr((void*)C1(J_VALUE_GET_STRING, At(list, 1))), "two");
	EXPECT_EQ("element 2 nested", Int(Key(At(list, 2), "three")), 3);
	EXPECT_INT("element past the end", Type(At(list, 3)), T_NULL);
	EXPECT_EQ("element's parent", At(list, 0)->parent, (u64)list);
	EXPECT_EQ("index of a non-array", Type(At(&v, 0)), T_NULL);

	JArray* arr = (JArray*)C1(J_VALUE_GET_ARRAY, list);
	EXPECT_EQ("referArray", C1(J_VALUE_REFER_ARRAY, list), (u64)arr);
	EXPECT_EQ("Array::size", C1(J_ARRAY_SIZE, arr), 3);
	EXPECT_EQ("Array::back", C1(J_ARRAY_BACK, arr), (u64)At(list, 2));
	Iter it, end;
	EXPECT_EQ("begin returns its result", C2(J_ARRAY_BEGIN, &it, arr), (u64)&it);
	EXPECT_EQ("end returns its result", C2(J_ARRAY_END, &end, arr), (u64)&end);
	EXPECT_EQ("end - begin", end.position - it.position, 24);
	int n = 0;
	while ((C2(J_ITER_NOT_EQUAL, &it, &end) & 0xff) && n < 10) {
		EXPECT_EQ("iterated element", C1(J_ITER_DEREF, &it), (u64)At(list, n));
		EXPECT_EQ("element pointer at the iterator", *(u64*)it.position, (u64)At(list, n));
		EXPECT_EQ("increment returns this", C1(J_ITER_INCREMENT, &it), (u64)&it);
		n++;
	}
	EXPECT_INT("iterated elements", n, 3);
	C1(J_ITER_DTOR, &it);
	EXPECT_EQ("referObject", C1(J_VALUE_REFER_OBJECT, &v), C1(J_VALUE_GET_OBJECT, &v));
	EXPECT_EQ("referObject of an array", C1(J_VALUE_REFER_OBJECT, list), 0);

	ExpectText("serialized document", Ser(&v),
	           "{\"esc\":\"a\\\"b\\\\c\\n\xc3\xa9\xf0\x9f\x98\x80\",\"list\":[1,\"two\",{\"three\":3}],"
	           "\"name\":\"NHL\",\"neg\":-5,\"nothing\":null,\"ok\":true,\"pi\":3.25,\"year\":27}");
	ExpectText("toString of a string", ToStr(name), "NHL");
	ExpectText("toString of a number", ToStr(Key(&v, "neg")), "-5");

	// Errors leave the value as it was.
	EXPECT_INT("missing value", Parse(&v, "{\"a\":}"), ERR_PARSE);
	EXPECT_INT("unterminated array", Parse(&v, "[1,2"), ERR_PARSE);
	EXPECT_INT("text after the value", Parse(&v, "{} x"), ERR_PARSE);
	EXPECT_INT("leading zero", Parse(&v, "[01]"), ERR_PARSE);
	EXPECT_INT("lone surrogate", Parse(&v, "\"\\ud800\""), ERR_PARSE);
	EXPECT_INT("control character", Parse(&v, "\"a\nb\""), ERR_PARSE);
	EXPECT_INT("empty text", (u32)C3(J_PARSE, &v, "", 0), ERR_PARSE);
	EXPECT_INT("null value", (u32)C3(J_PARSE, 0, "1", 1), ERR_INVALID);
	EXPECT_INT("null text", (u32)C3(J_PARSE, &v, 0, 1), ERR_INVALID);
	EXPECT_EQ("still the document", C1(J_VALUE_COUNT, &v), 8);
	static char deep[202];
	for (int i = 0; i < 100; i++) deep[i] = '[', deep[100 + i] = ']';
	EXPECT_INT("nested too deep", Parse(&v, deep), ERR_PARSE);
	deep[50] = 0;
	for (int i = 0; i < 50; i++) deep[i] = '[', deep[50 + i] = ']';
	deep[100] = 0;
	EXPECT_INT("nested 50 deep", Parse(&v, deep), 0);
	ExpectText("nested", Ser(At(At(&v, 0), 0)), "[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]");

	// Numbers.
	EXPECT_INT("NUL ends the text", (u32)C3(J_PARSE, &v, "[1]\0junk", 8), 0);
	EXPECT_EQ("one element", C1(J_VALUE_COUNT, &v), 1);
	Parse(&v, "[18446744073709551615,-9223372036854775808,18446744073709551616,1e2,-0,0.1]");
	EXPECT_INT("max unsigned", Type(At(&v, 0)), T_UINTEGER);
	EXPECT_EQ("max unsigned value", At(&v, 0)->payload, 0xffffffffffffffffull);
	EXPECT_INT("min signed", Type(At(&v, 1)), T_INTEGER);
	EXPECT_EQ("min signed value", At(&v, 1)->payload, 0x8000000000000000ull);
	EXPECT_INT("too big for an integer", Type(At(&v, 2)), T_REAL);
	EXPECT_EQ("too big as a real", At(&v, 2)->payload, 0x43F0000000000000ull);
	EXPECT_INT("exponent", Type(At(&v, 3)), T_REAL);
	EXPECT_EQ("1e2", At(&v, 3)->payload, 0x4059000000000000ull);
	EXPECT_INT("minus zero", Type(At(&v, 4)), T_INTEGER);
	ExpectText("numbers serialized", Ser(&v), "[18446744073709551615,-9223372036854775808,1.8446744073709552e+19,100.0,0,0.1]");
	Parse(&v, "{\"a\":1,\"a\":2}");
	EXPECT_EQ("a repeated name counts once", C1(J_VALUE_COUNT, &v), 1);
	EXPECT_EQ("the later one wins", Int(Key(&v, "a")), 2);
	EXPECT_INT("spaces", Parse(&v, " \t\r\n[ ] \n"), 0);
	EXPECT_EQ("empty array", C1(J_VALUE_COUNT, &v), 0);
	C1(J_VALUE_DTOR, &v);
	EXPECT_INT("destroyed value is null", v.type, T_NULL);
}

static void TestBuild(void) {
	Value   v, w, x;
	JString key, other, longer;
	JObject obj, obj2;
	JArray  arr;

	// Scalars, with the layout: payload at 16, type at 28.
	EXPECT_EQ("Value(int) returns this", C2(J_VALUE_INT_CTOR, &v, -7), (u64)&v);
	EXPECT_INT("int type", v.type, T_INTEGER);
	EXPECT_EQ("int payload", v.payload, (u64)-7);
	C2(J_VALUE_BOOL_CTOR, &w, 0x100); // only the low byte is the bool
	EXPECT_INT("bool type", w.type, T_BOOLEAN);
	ExpectText("bool", Ser(&w), "false");
	C2(J_VALUE_SET_BOOL, &w, 1);
	ExpectText("set bool", Ser(&w), "true");
	DoubleFn double_ctor = (DoubleFn)IMPORTS->resolve(J_VALUE_DOUBLE_CTOR);
	DoubleFn set_double  = (DoubleFn)IMPORTS->resolve(J_VALUE_SET_DOUBLE);
	double_ctor(&x, 0.1);
	EXPECT_INT("double type", x.type, T_REAL);
	ExpectText("0.1", Ser(&x), "0.1");
	set_double(&x, 1.0);
	ExpectText("1.0", Ser(&x), "1.0");
	set_double(&x, 2.5e300);
	ExpectText("2.5e300", Ser(&x), "2.5e+300");
	C2(J_VALUE_SET_UINT, &x, 0xffffffffffffffffull);
	EXPECT_INT("set uint type", x.type, T_UINTEGER);
	ExpectText("set uint", Ser(&x), "18446744073709551615");
	C2(J_VALUE_SET_INT, &x, 42);
	ExpectText("toString of an int", ToStr(&x), "42");

	// Strings.
	C2(J_STRING_CSTR_CTOR, &key, "score");
	EXPECT_EQ("String length", C1(J_STRING_LENGTH, &key), 5);
	ExpectText("String c_str", CStr(&key), "score");
	C2(J_STRING_CSTR_CTOR, &longer, "a string longer than fifteen characters");
	C1(J_STRING_CTOR, &other);
	EXPECT_EQ("String assign returns this", C2(J_STRING_ASSIGN, &other, &longer), (u64)&other);
	ExpectText("assigned longer string", CStr(&other), "a string longer than fifteen characters");
	C2(J_STRING_ASSIGN, &other, &key);
	ExpectText("assigned shorter string", CStr(&other), "score");
	EXPECT_EQ("shorter length", C1(J_STRING_LENGTH, &other), 5);
	C2(J_VALUE_CSTRING_CTOR, &w, "text \"quoted\"");
	ExpectText("string serialized", Ser(&w), "\"text \\\"quoted\\\"\"");
	ExpectText("string toString", ToStr(&w), "text \"quoted\"");
	C2(J_VALUE_STRING_CTOR, &w, &longer);
	ExpectText("Value(String)", CStr((void*)C1(J_VALUE_GET_STRING, &w)), "a string longer than fifteen characters");
	C2(J_VALUE_SET_STRING, &w, &key);
	ExpectText("setValue(String)", CStr((void*)C1(J_VALUE_GET_STRING, &w)), "score");

	// What getters hand out for another type.
	EXPECT_EQ("getInteger of a string", Int(&w), 0);
	EXPECT_EQ("getReal of a string", *(u64*)C1(J_VALUE_GET_REAL, &w), 0);
	EXPECT_EQ("getBoolean of a string", *(u8*)C1(J_VALUE_GET_BOOLEAN, &w), 0);
	EXPECT_EQ("getArray of a string", C1(J_ARRAY_SIZE, (void*)C1(J_VALUE_GET_ARRAY, &w)), 0);
	EXPECT_EQ("referArray of a string", C1(J_VALUE_REFER_ARRAY, &w), 0);
	ExpectText("getString of an int", CStr((void*)C1(J_VALUE_GET_STRING, &x)), "");
	EXPECT_EQ("its length", C1(J_STRING_LENGTH, (void*)C1(J_VALUE_GET_STRING, &x)), 0);

	// Objects.
	EXPECT_EQ("Object ctor", C1(J_OBJECT_CTOR, &obj), (u64)&obj);
	Value* slot = (Value*)C2(J_OBJECT_INDEX, &obj, &key);
	EXPECT_INT("new member is null", slot->type, T_NULL);
	EXPECT_EQ("assign returns this", C2(J_VALUE_ASSIGN, slot, &v), (u64)slot);
	EXPECT_EQ("operator[] finds the member", C2(J_OBJECT_INDEX, &obj, &key), (u64)slot);
	EXPECT_EQ("assigned member", Int(slot), (u64)-7);
	C2(J_VALUE_OBJECT_CTOR, &x, &obj);
	EXPECT_INT("Value(Object)", x.type, T_OBJECT);
	ExpectText("object serialized", Ser(&x), "{\"score\":-7}");
	EXPECT_EQ("referValue", C2(J_VALUE_REFER_KEY, &x, &key), (u64)Key(&x, "score"));
	EXPECT_EQ("referValue of a missing name", C2(J_VALUE_REFER_KEY, &x, &longer), 0);
	C2(J_OBJECT_COPY_CTOR, &obj2, &obj);
	C1(J_OBJECT_CLEAR, &obj);
	C2(J_VALUE_SET_OBJECT, &w, &obj);
	ExpectText("cleared object", Ser(&w), "{}");
	EXPECT_EQ("Object assign returns this", C2(J_OBJECT_ASSIGN, &obj, &obj2), (u64)&obj);
	C2(J_VALUE_SET_OBJECT, &w, &obj);
	ExpectText("assigned object", Ser(&w), "{\"score\":-7}");
	C1(J_OBJECT_DTOR, &obj2);
	C1(J_OBJECT_DTOR, &obj);
	ExpectText("copies outlive the objects", Ser(&w), "{\"score\":-7}");

	// Arrays (growing past their first block).
	EXPECT_EQ("Array ctor", C1(J_ARRAY_CTOR, &arr), (u64)&arr);
	Value e;
	for (int i = 0; i < 10; i++) {
		C2(J_VALUE_INT_CTOR, &e, i * 10);
		EXPECT_EQ("push_back returns this", C2(J_ARRAY_PUSH_BACK, &arr, &e), (u64)&arr);
		C1(J_VALUE_DTOR, &e);
	}
	EXPECT_EQ("pushed", C1(J_ARRAY_SIZE, &arr), 10);
	EXPECT_EQ("back", Int((Value*)C1(J_ARRAY_BACK, &arr)), 90);
	C2(J_VALUE_ARRAY_CTOR, &x, &arr);
	EXPECT_EQ("Value(Array)", C1(J_VALUE_COUNT, &x), 10);
	EXPECT_EQ("copied element", Int(At(&x, 5)), 50);
	EXPECT_EQ("copied element's parent", At(&x, 5)->parent, (u64)&x);
	C1(J_ARRAY_DTOR, &arr);
	EXPECT_EQ("destroyed array is empty", C1(J_ARRAY_SIZE, &arr), 0);
	ExpectText("the copy outlives it", Ser(&x), "[0,10,20,30,40,50,60,70,80,90]");
	C2(J_VALUE_COPY_CTOR, &e, &x);
	C2(J_VALUE_SET_INT, At(&e, 0), 5);
	EXPECT_EQ("copies are deep", Int(At(&x, 0)), 0);
	C1(J_VALUE_DTOR, &e);

	// Types made empty.
	C2(J_VALUE_TYPE_CTOR, &e, T_STRING);
	ExpectText("Value(string type)", Ser(&e), "\"\"");
	C2(J_VALUE_SET_TYPE, &e, T_ARRAY);
	ExpectText("setType(array)", Ser(&e), "[]");
	C2(J_VALUE_SET_TYPE, &e, T_OBJECT);
	ExpectText("setType(object)", Ser(&e), "{}");
	C2(J_VALUE_SET_TYPE, &e, T_NULL);
	ExpectText("setType(null)", Ser(&e), "null");

	// clear() keeps a value's place; assignment of a value's own child.
	Parse(&e, "{\"a\":{\"b\":[1,2]},\"c\":1}");
	e.parent = 0x1234;
	e.root   = 0x5678;
	C2(J_VALUE_ASSIGN, &e, Key(&e, "a"));
	ExpectText("assigned its own child", Ser(&e), "{\"b\":[1,2]}");
	EXPECT_EQ("assignment keeps the parent", e.parent, 0x1234);
	Parse(&e, "{\"o\":{\"k\":true}}");
	C2(J_VALUE_SET_OBJECT, &e, C1(J_VALUE_REFER_OBJECT, Key(&e, "o")));
	ExpectText("set to its own child's object", Ser(&e), "{\"k\":true}");
	C1(J_VALUE_CLEAR, &e);
	EXPECT_INT("cleared", e.type, T_NULL);
	EXPECT_EQ("clear keeps the parent", e.parent, 0x1234);
	EXPECT_EQ("clear keeps the root", e.root, 0x5678);
	C1(J_VALUE_DTOR, &e);
	EXPECT_EQ("the destructor doesn't", e.parent, 0);

	C1(J_VALUE_DTOR, &v);
	C1(J_VALUE_DTOR, &w);
	C1(J_VALUE_DTOR, &x);
	C1(J_STRING_DTOR, &key);
	C1(J_STRING_DTOR, &other);
	C1(J_STRING_DTOR, &longer);
	EXPECT_EQ("destroyed String", key.impl, 0);
}

static void TestReuse(void) {
	Value v;
	C1(J_VALUE_CTOR, &v);
	Parse(&v, "[1]");
	u64 first = (u64)At(&v, 0);
	C1(J_VALUE_DTOR, &v);
	for (int i = 0; i < 300; i++) {
		EXPECT_INT("parse again", Parse(&v, "{\"list\":[1,2,3,{\"x\":\"a string of some length\"}],\"n\":null}"), 0);
		C1(J_VALUE_DTOR, &v);
	}
	Parse(&v, "[1]");
	EXPECT_EQ("freed values are reused", (u64)At(&v, 0), first);
	C1(J_VALUE_DTOR, &v);
}

static void RunAll(void) {
	TestInit();
	TestParse();
	TestBuild();
	TestReuse();
	C1(J_STRING_DTOR, &g_text);
	C1(J_TERMINATE, 0);
	PutDec((u64)g_checks);
	Put(" checks, ");
	PutDec((u64)g_failed);
	Put(" failed\ndone\n");
	Flush();
}

void _start(void) {
	RunAll();
	IMPORTS->exit(g_failed);
	for (;;) {
	}
}
