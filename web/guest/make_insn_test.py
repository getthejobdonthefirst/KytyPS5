#!/usr/bin/env python3
"""Writes the test cases of insn_test.c: small functions that each run one form of an instruction.

About 4,200 forms of integer instructions (operand widths, register and memory operands, high byte
registers, immediates, flags used by the instruction after them), 3,100 of SSE, AVX, BMI and x87
instructions, 250 whose address register is also an operand, and 3,000 random sequences of 3 to 20
instructions with branches and short loops, which test how the translator keeps registers and flags.

Each case comes with what insn_test.c needs to call it: how to fill each register (any value, an
address, a small index, a shift count...), the flags that the CPU defines afterwards, the
displacement of its memory operand, and whether NaNs in the vector registers count as equal.

Output: insn_cases.S (assembled by build_insn_test.sh) and insn_names.txt.
Usage: python3 make_insn_test.py <out dir>
"""

import random
import re
import sys

rnd = random.Random(12345)
G64 = "rax rcx rdx rbx rsp rbp rsi rdi r8 r9 r10 r11 r12 r13 r14 r15".split()
G32 = "eax ecx edx ebx esp ebp esi edi r8d r9d r10d r11d r12d r13d r14d r15d".split()
G16 = "ax cx dx bx sp bp si di r8w r9w r10w r11w r12w r13w r14w r15w".split()
G8 = "al cl dl bl spl bpl sil dil r8b r9b r10b r11b r12b r13b r14b r15b".split()
H8 = {0: "ah", 1: "ch", 2: "dh", 3: "bh"}
NAMES = {64: G64, 32: G32, 16: G16, 8: G8}
PTR = {8: "byte ptr", 16: "word ptr", 32: "dword ptr", 64: "qword ptr", 128: "xmmword ptr", 256: "ymmword ptr", 80: "tbyte ptr"}
# How a register is filled each round (enum Fill in insn_test.c).
RND, ADDR, INDEX, SINDEX, COUNT, SHIFT, ADDR32, BITOFF, ZERO, ALIGNED, DIVISOR = range(11)
ALL = 0x8D5
CF, PF, AF, ZF, SF, OF = 1, 4, 0x10, 0x40, 0x80, 0x800
SCRATCH = 0x700000
MID = 2048
cases = []


class Ctx:
    """The registers a case uses and how to fill them."""

    def __init__(self, avoid=()):
        self.kinds = [RND] * 16
        self.used = {4} | set(avoid)
        self.div = 0
        self.disp = 0

    def reg(self, low=False, kind=RND, pick=None):
        pool = [r for r in range(8 if low else 16) if r not in self.used]
        r = pick if pick is not None else rnd.choice(pool)
        self.used.add(r)
        self.kinds[r] = kind
        return r


def mem(c, w, form=None, low=False, align=False):
    """A memory operand of `w` bits in one of eight addressing forms; its registers go to `c`."""
    form = form if form is not None else rnd.randrange(8)
    p = PTR[w] + " "
    kind = ALIGNED if align else ADDR
    if align and form in (3, 4, 5, 7):
        form = rnd.choice([0, 1, 2, 6])
    d8, d32 = rnd.randrange(-100, 100), rnd.randrange(-600, 600)
    if align:
        d8, d32 = (d8 // 32) * 32, (d32 // 32) * 32
    if form == 0:
        b = c.reg(low, kind)
        return f"{p}[{G64[b]}]"
    if form in (1, 3, 5):
        c.disp = d8
    if form == 2:
        c.disp = d32
    if form == 1:
        b = c.reg(low, kind)
        return f"{p}[{G64[b]}{d8:+d}]"
    if form == 2:
        b = c.reg(low, kind)
        return f"{p}[{G64[b]}{d32:+d}]"
    if form == 3:
        b = c.reg(low, kind)
        i = c.reg(low, SINDEX)
        return f"{p}[{G64[b]}+{G64[i]}*{rnd.choice([1, 2, 4, 8])}{d8:+d}]"
    if form == 4:
        i = c.reg(low, INDEX)
        return f"{p}[{G64[i]}*{rnd.choice([2, 4, 8])}+{SCRATCH + MID + d32}]"
    if form == 5:
        b = c.reg(low, ADDR32)
        return f"{p}[{G32[b]}{d8:+d}]"
    if form == 6:
        return f"{p}[rip+scratch+{MID + (d32 // 32) * 32}]"
    if form == 7:
        b = c.reg(low, kind)
        i = c.reg(low, SINDEX)
        return f"{p}[{G64[b]}+{G64[i]}*{rnd.choice([1, 2, 4, 8])}]"


def add(name, c, text, mask=ALL, fp=0):
    cases.append((name, text, c.kinds, mask, c.div, fp, c.disp))


def r8(c, high):
    if high:
        r = rnd.choice([x for x in H8 if x not in c.used])
        c.used.add(r)
        return r, H8[r]
    r = c.reg()
    return r, G8[r]


def imm(w, short=False):
    if short or w == 8:
        return rnd.choice([0, 1, -1, 127, -128, rnd.randrange(-128, 128)])
    if w == 16:
        return rnd.choice([0x7FFF, -0x8000, rnd.randrange(-0x8000, 0x8000)])
    return rnd.choice([0x7FFFFFFF, -0x80000000, rnd.randrange(-0x80000000, 0x80000000)])


VARIANTS = 2
# --- two-operand arithmetic
for op in "add or adc sbb and sub xor cmp test".split():
    mask = ALL if op not in ("or", "and", "xor", "test") else ALL & ~AF
    for w in (8, 16, 32, 64):
        for v in range(VARIANTS):
            for high in ((0, 1) if w == 8 else (0,)):
                c = Ctx()
                if w == 8:
                    if high:
                        a, an = r8(c, True)
                        x = rnd.choice([0, 1, 2, 3])
                        bn = rnd.choice([H8[x], G8[x]])
                        if rnd.random() < 0.5:
                            an, bn = bn, an
                    else:
                        a, an = r8(c, False)
                        b, bn = r8(c, False)
                else:
                    a = c.reg()
                    b = c.reg()
                    an, bn = NAMES[w][a], NAMES[w][b]
                add(f"{op}{w} {an},{bn}", c, f"{op} {an}, {bn}", mask)
        for v in range(VARIANTS + 1):
            c = Ctx()
            a = c.reg()
            an = NAMES[w][a]
            if w == 8 and v == 2:
                c = Ctx()
                a = rnd.choice([0, 1, 2, 3])
                an = H8[a]
                c.used.add(a)
                m = mem(c, w, low=True, form=rnd.choice([0, 1, 2, 3, 6]))
            else:
                m = mem(c, w)
            if op != "test":
                add(f"{op}{w} {an},{m}", c, f"{op} {an}, {m}", mask)
            add(f"{op}{w} {m},{an}", c, f"{op} {m}, {an}", mask)
            if op not in ("cmp", "test") and v == 0:
                add(f"lock {op}{w} {m},{an}", c, f"lock {op} {m}, {an}", mask)
        for v in range(VARIANTS):
            c = Ctx()
            a = c.reg()
            an = NAMES[w][a]
            for sh in (True, False):
                i = imm(w, sh)
                add(f"{op}{w} {an},{i}", c, f"{op} {an}, {i}", mask)
                c2 = Ctx()
                m = mem(c2, w)
                add(f"{op}{w} {m},{i}", c2, f"{op} {m}, {i}", mask)
        c = Ctx()
        c.used.add(0)
        i = imm(w)
        add(f"{op}{w} acc,{i}", c, f"{op} {NAMES[w][0]}, {i}", mask)
    # same register twice
    for w in (8, 16, 32, 64):
        c = Ctx()
        a = c.reg()
        add(f"{op}{w} same", c, f"{op} {NAMES[w][a]}, {NAMES[w][a]}", mask)
for op in "inc dec neg not".split():
    for w in (8, 16, 32, 64):
        for v in range(VARIANTS):
            c = Ctx()
            a = c.reg()
            an = NAMES[w][a] if not (w == 8 and v) else H8[a & 3]
            add(f"{op}{w} {an}", c, f"{op} {an}")
            c = Ctx()
            m = mem(c, w)
            add(f"{op}{w} {m}", c, f"{op} {m}")
        c = Ctx()
        m = mem(c, w)
        add(f"lock {op}{w}", c, f"lock {op} {m}")
# --- shifts and rotates. OF is only defined for counts of 1, and CF for shl/shr only up to the width.
for op in "shl shr sar rol ror rcl rcr".split():
    for w in (8, 16, 32, 64):
        rot = op in ("rol", "ror", "rcl", "rcr")
        counts = [1, 2, w - 1, w & 63, (w + 1) & 63, rnd.randrange(64), 0]
        for n in counts:
            eff = n & (63 if w == 64 else 31)
            mask = (ALL if rot else ALL & ~AF) if eff == 1 else ALL & ~OF if rot else ALL & ~(OF | AF)
            if eff == 0:
                mask = ALL
            if not rot and eff >= w:
                mask &= ~CF
            c = Ctx()
            a = c.reg()
            an = NAMES[w][a] if not (w == 8 and n == 2) else H8[a & 3]
            add(f"{op}{w} {an},{n}", c, f"{op} {an}, {n}", mask)
            c = Ctx()
            m = mem(c, w)
            add(f"{op}{w} {m},{n}", c, f"{op} {m}, {n}", mask)
        for v in range(VARIANTS + 1):
            mask = (CF if rot else CF | PF | ZF | SF) if w >= 32 else (0 if rot else PF | ZF | SF)
            if op in ("rcl", "rcr"):
                mask = CF
            if rot and w < 32:
                mask = CF
            c = Ctx(avoid=[1])
            c.kinds[1] = SHIFT
            a = c.reg()
            an = NAMES[w][a]
            add(f"{op}{w} {an},cl", c, f"{op} {an}, cl", mask | (PF | ZF | SF | AF if rot else 0))
            c = Ctx(avoid=[1])
            c.kinds[1] = SHIFT
            m = mem(c, w)
            add(f"{op}{w} {m},cl", c, f"{op} {m}, cl", mask | (PF | ZF | SF | AF if rot else 0))
for op in ("shld", "shrd"):
    for w in (16, 32, 64):
        for n in (1, 3, w - 1, rnd.randrange(w)):
            if w == 16 and n > 16:
                continue
            mask = ALL & ~AF if n == 1 else ALL if n == 0 else ALL & ~(AF | OF)
            c = Ctx()
            a, b = c.reg(), c.reg()
            add(f"{op}{w} rr,{n}", c, f"{op} {NAMES[w][a]}, {NAMES[w][b]}, {n}", mask)
            c = Ctx()
            m = mem(c, w)
            b = c.reg()
            add(f"{op}{w} {m},{n}", c, f"{op} {m}, {NAMES[w][b]}, {n}", mask)
        if w == 16:
            continue
        for v in range(2):
            c = Ctx(avoid=[1])
            c.kinds[1] = SHIFT
            a, b = c.reg(), c.reg()
            add(f"{op}{w} rr,cl", c, f"{op} {NAMES[w][a]}, {NAMES[w][b]}, cl", CF | PF | ZF | SF)
            c = Ctx(avoid=[1])
            c.kinds[1] = SHIFT
            m = mem(c, w)
            b = c.reg()
            add(f"{op}{w} {m},cl", c, f"{op} {m}, {NAMES[w][b]}, cl", CF | PF | ZF | SF)
# --- multiply and divide
for w in (16, 32, 64):
    for v in range(VARIANTS):
        c = Ctx()
        a, b = c.reg(), c.reg()
        add(f"imul{w} rr", c, f"imul {NAMES[w][a]}, {NAMES[w][b]}", CF | OF)
        c = Ctx()
        a = c.reg()
        m = mem(c, w)
        add(f"imul{w} {m}", c, f"imul {NAMES[w][a]}, {m}", CF | OF)
        for sh in (True, False):
            i = imm(w, sh)
            c = Ctx()
            a, b = c.reg(), c.reg()
            add(f"imul{w} rr,{i}", c, f"imul {NAMES[w][a]}, {NAMES[w][b]}, {i}", CF | OF)
            c = Ctx()
            a = c.reg()
            m = mem(c, w)
            add(f"imul{w} {m},{i}", c, f"imul {NAMES[w][a]}, {m}, {i}", CF | OF)
for op in ("mul", "imul"):
    for w in (8, 16, 32, 64):
        for v in range(VARIANTS):
            c = Ctx()
            a = c.reg()
            an = NAMES[w][a] if not (w == 8 and v) else H8[a & 3]
            add(f"{op}{w} {an}", c, f"{op} {an}", CF | OF)
            c = Ctx()
            m = mem(c, w)
            add(f"{op}{w} {m}", c, f"{op} {m}", CF | OF)
for op in ("div", "idiv"):
    for w in (8, 16, 32, 64):
        for v in range(VARIANTS + 1):
            c = Ctx(avoid=[0, 2])
            a = c.reg(kind=DIVISOR)
            c.div = (w, 1 if op == "idiv" else 0)
            add(f"{op}{w} {NAMES[w][a]}", c, f"{op} {NAMES[w][a]}", 0)
# --- moves
for w in (8, 16, 32, 64):
    for v in range(VARIANTS + 1):
        c = Ctx()
        a, b = c.reg(), c.reg()
        an, bn = NAMES[w][a], NAMES[w][b]
        if w == 8 and v:
            an = H8[a & 3]
            bn = rnd.choice([H8, dict(enumerate(G8[:4]))])[b & 3]
        add(f"mov{w} {an},{bn}", c, f"mov {an}, {bn}")
        c = Ctx()
        a = c.reg()
        m = mem(c, w)
        add(f"mov{w} {NAMES[w][a]},{m}", c, f"mov {NAMES[w][a]}, {m}")
        add(f"mov{w} {m},{NAMES[w][a]}", c, f"mov {m}, {NAMES[w][a]}")
        i = imm(w)
        c = Ctx()
        m = mem(c, w)
        add(f"mov{w} {m},{i}", c, f"mov {m}, {i}")
        c = Ctx()
        a = c.reg()
        add(f"mov{w} r,{i}", c, f"mov {NAMES[w][a]}, {i}")
    c = Ctx()
    a = c.reg(low=True) & 3
    c = Ctx()
    m = mem(c, 8, form=0, low=True)
    if w == 8:
        for h in H8:
            if G64[h] not in m:
                add(f"mov8 {H8[h]},{m}", c, f"mov {H8[h]}, {m}")
                add(f"mov8 {m},{H8[h]}", c, f"mov {m}, {H8[h]}")
c = Ctx()
a = c.reg()
add("movabs", c, f"movabs {G64[a]}, 0x{rnd.getrandbits(64):x}")
for op, pairs in (
    ("movzx", [(8, 16), (8, 32), (8, 64), (16, 32), (16, 64)]),
    ("movsx", [(8, 16), (8, 32), (8, 64), (16, 32), (16, 64)]),
    ("movsxd", [(32, 64)]),
):
    for s, d in pairs:
        for v in range(VARIANTS):
            c = Ctx()
            a, b = c.reg(), c.reg()
            add(f"{op} {d},{s} rr", c, f"{op} {NAMES[d][a]}, {NAMES[s][b]}")
            c = Ctx()
            a = c.reg()
            m = mem(c, s)
            add(f"{op} {d},{m}", c, f"{op} {NAMES[d][a]}, {m}")
        if s == 8 and d < 64:
            c = Ctx()
            a = c.reg(low=True)
            add(f"{op} {d} high", c, f"{op} {NAMES[d][a]}, {H8[rnd.randrange(4)]}")
for w in (16, 32, 64):
    c = Ctx()
    a = c.reg()
    m = mem(c, w)
    add(f"movbe{w} load", c, f"movbe {NAMES[w][a]}, {m}")
    add(f"movbe{w} store", c, f"movbe {m}, {NAMES[w][a]}")
for w in (32, 64):
    c = Ctx()
    a = c.reg()
    add(f"bswap{w}", c, f"bswap {NAMES[w][a]}")
for op in ("cbw", "cwde", "cdqe", "cwd", "cdq", "cqo"):
    add(op, Ctx(), op)
# --- lea
for v in range(10):
    for w in (16, 32, 64):
        c = Ctx()
        d = c.reg()
        b = c.reg()
        i = c.reg()
        t = rnd.choice(
            [
                f"[{G64[b]}+{G64[i]}*{rnd.choice([1, 2, 4, 8])}{rnd.randrange(-2**31, 2**31):+d}]",
                f"[{G64[b]}+{G64[i]}*{rnd.choice([1, 2, 4, 8])}]",
                f"[{G64[i]}*{rnd.choice([2, 4, 8])}{rnd.randrange(-2**31, 2**31):+d}]",
                f"[{G32[b]}+{G32[i]}*{rnd.choice([1, 2, 4, 8])}{rnd.randrange(-128, 128):+d}]",
                f"[{G64[b]}{rnd.randrange(-128, 128):+d}]",
            ]
        )
        add(f"lea{w} {t}", c, f"lea {NAMES[w][d]}, {t}")
# --- exchanges
for w in (8, 16, 32, 64):
    for v in range(VARIANTS):
        c = Ctx()
        a, b = c.reg(), c.reg()
        add(f"xchg{w} rr", c, f"xchg {NAMES[w][a]}, {NAMES[w][b]}")
        add(f"xadd{w} rr", c, f"xadd {NAMES[w][a]}, {NAMES[w][b]}")
        c = Ctx()
        a = c.reg()
        m = mem(c, w)
        add(f"xchg{w} {m}", c, f"xchg {m}, {NAMES[w][a]}")
        add(f"lock xadd{w} {m}", c, f"lock xadd {m}, {NAMES[w][a]}")
        add(f"xadd{w} {m}", c, f"xadd {m}, {NAMES[w][a]}")
        c = Ctx(avoid=[0])
        a, b = c.reg(), c.reg()
        add(f"cmpxchg{w} rr", c, f"cmpxchg {NAMES[w][a]}, {NAMES[w][b]}")
        add(f"cmpxchg{w} rr equal", c, f"mov {NAMES[w][0]}, {NAMES[w][a]}; cmpxchg {NAMES[w][a]}, {NAMES[w][b]}")
        c = Ctx(avoid=[0])
        a = c.reg()
        m = mem(c, w)
        for lock in ("", "lock "):
            add(f"{lock}cmpxchg{w} {m}", c, f"{lock}cmpxchg {m}, {NAMES[w][a]}")
            add(f"{lock}cmpxchg{w} {m} equal", c, f"mov {NAMES[w][0]}, {m}; {lock}cmpxchg {m}, {NAMES[w][a]}")
        if w == 8:
            c = Ctx(avoid=[0])
            m = mem(c, 8, low=True, form=1)
            h = rnd.choice([x for x in H8 if x not in c.used])
            add(f"cmpxchg8 {m},{H8[h]}", c, f"cmpxchg {m}, {H8[h]}")
            add(f"xchg8 {m},{H8[h]}", c, f"xchg {m}, {H8[h]}")
            add(f"xadd8 {m},{H8[h]}", c, f"xadd {m}, {H8[h]}")
c = Ctx(avoid=[0, 1, 2, 3])
m = mem(c, 64, form=1)
add("cmpxchg8b", c, f"cmpxchg8b {m}")
add(
    "cmpxchg8b equal",
    c,
    f'mov eax, {m.replace("qword", "dword")}; mov edx, dword ptr [{m.split("[")[1][:-1]}+4]; lock cmpxchg8b {m}',
)
c = Ctx(avoid=[0, 1, 2, 3])
m = mem(c, 128, form=1, align=True)
add("cmpxchg16b", c, f"lock cmpxchg16b {m}")
add(
    "cmpxchg16b equal",
    c,
    f'mov rax, qword ptr [{m.split("[")[1]}; mov rdx, qword ptr [{m.split("[")[1][:-1]}+8]; lock cmpxchg16b {m}',
)
# --- bits
for op in ("bt", "bts", "btr", "btc"):
    for w in (16, 32, 64):
        for v in range(VARIANTS):
            i = rnd.randrange(256) if v else rnd.randrange(w)
            c = Ctx()
            a = c.reg()
            add(f"{op}{w} r,{i}", c, f"{op} {NAMES[w][a]}, {i}", CF | ZF)
            c = Ctx()
            m = mem(c, w)
            add(f"{op}{w} {m},{i}", c, f"{op} {m}, {i}", CF | ZF)
            c = Ctx()
            a, b = c.reg(), c.reg()
            add(f"{op}{w} rr", c, f"{op} {NAMES[w][a]}, {NAMES[w][b]}", CF | ZF)
            c = Ctx()
            b = c.reg(kind=BITOFF)
            m = mem(c, w)
            add(f"{op}{w} {m},r", c, f"{op} {m}, {NAMES[w][b]}", CF | ZF)
            if op != "bt":
                add(f"lock {op}{w} {m},r", c, f"lock {op} {m}, {NAMES[w][b]}", CF | ZF)
for op, mask in (("bsf", ZF), ("bsr", ZF), ("tzcnt", CF | ZF), ("lzcnt", CF | ZF), ("popcnt", ALL)):
    for w in (16, 32, 64):
        for v in range(VARIANTS):
            c = Ctx()
            a, b = c.reg(), c.reg()
            add(f"{op}{w} rr", c, f"{op} {NAMES[w][a]}, {NAMES[w][b]}", mask)
            c = Ctx()
            a = c.reg()
            m = mem(c, w)
            add(f"{op}{w} {m}", c, f"{op} {NAMES[w][a]}, {m}", mask)
        c = Ctx()
        a = c.reg()
        b = c.reg(kind=ZERO)
        add(f"{op}{w} zero", c, f"{op} {NAMES[w][a]}, {NAMES[w][b]}", mask)
for w in (32, 64):
    N = NAMES[w]
    for v in range(VARIANTS):
        for op, mask in (("andn", CF | ZF | SF | OF),):
            c = Ctx()
            a, b, d = c.reg(), c.reg(), c.reg()
            add(f"{op}{w}", c, f"{op} {N[d]}, {N[a]}, {N[b]}", mask)
            c = Ctx()
            a, d = c.reg(), c.reg()
            m = mem(c, w)
            add(f"{op}{w} m", c, f"{op} {N[d]}, {N[a]}, {m}", mask)
        for op, mask in (("blsi", CF | ZF | SF | OF), ("blsr", CF | ZF | SF | OF), ("blsmsk", CF | ZF | SF | OF)):
            c = Ctx()
            a, d = c.reg(), c.reg()
            add(f"{op}{w}", c, f"{op} {N[d]}, {N[a]}", mask)
            c = Ctx()
            d = c.reg()
            m = mem(c, w)
            add(f"{op}{w} m", c, f"{op} {N[d]}, {m}", mask)
        for op, mask in (("bzhi", CF | ZF | SF | OF), ("bextr", CF | ZF | OF), ("shlx", ALL), ("shrx", ALL), ("sarx", ALL)):
            c = Ctx()
            a, d = c.reg(), c.reg()
            n = c.reg(kind=SHIFT)
            add(f"{op}{w}", c, f"{op} {N[d]}, {N[a]}, {N[n]}", mask)
            c = Ctx()
            d = c.reg()
            n = c.reg(kind=SHIFT)
            m = mem(c, w)
            add(f"{op}{w} m", c, f"{op} {N[d]}, {m}, {N[n]}", mask)
        c = Ctx()
        a, d = c.reg(), c.reg()
        add(f"rorx{w}", c, f"rorx {N[d]}, {N[a]}, {rnd.randrange(w)}")
        c = Ctx(avoid=[2])
        a, d, e = c.reg(), c.reg(), c.reg()
        add(f"mulx{w}", c, f"mulx {N[d]}, {N[e]}, {N[a]}")
        for op in ("pdep", "pext"):
            c = Ctx()
            a, b, d = c.reg(), c.reg(), c.reg()
            add(f"{op}{w}", c, f"{op} {N[d]}, {N[a]}, {N[b]}")
        for op in ("adcx", "adox"):
            c = Ctx()
            a, b = c.reg(), c.reg()
            add(f"{op}{w}", c, f"{op} {N[a]}, {N[b]}")
for d, s in ((32, 8), (32, 16), (32, 32), (64, 8), (64, 64)):
    c = Ctx()
    a, b = c.reg(), c.reg()
    add(f"crc32 {d},{s}", c, f"crc32 {NAMES[d][a]}, {NAMES[s][b]}")
    c = Ctx()
    a = c.reg()
    m = mem(c, s)
    add(f"crc32 {d},{m}", c, f"crc32 {NAMES[d][a]}, {m}")
# --- conditions, from flags as given and from the arithmetic before them
CC = "o no b ae e ne be a s ns p np l ge le g".split()
for cc in CC:
    c = Ctx()
    a = c.reg()
    add(f"set{cc}", c, f"set{cc} {G8[a]}")
    add(f"set{cc} high", Ctx(), f"set{cc} {H8[rnd.randrange(4)]}")
    c = Ctx()
    m = mem(c, 8)
    add(f"set{cc} m", c, f"set{cc} {m}")
    for w in (16, 32, 64):
        c = Ctx()
        a, b = c.reg(), c.reg()
        add(f"cmov{cc}{w}", c, f"cmov{cc} {NAMES[w][a]}, {NAMES[w][b]}")
        c = Ctx()
        a = c.reg()
        m = mem(c, w)
        add(f"cmov{cc}{w} m", c, f"cmov{cc} {NAMES[w][a]}, {m}")
    c = Ctx()
    a = c.reg()
    add(f"j{cc}", c, f"j{cc} 1f; mov {G32[a]}, 77; 1:")
    for op in "cmp test sub add and or xor inc dec neg shl shr sar adc sbb imul bt lzcnt ucomisd".split():
        for w in ((8, 16, 32, 64) if op in ("cmp", "test", "sub", "add") else (32, 64) if op != "ucomisd" else (64,)):
            c = Ctx()
            a, b, d, e = c.reg(), c.reg(), c.reg(), c.reg()
            n = NAMES[w]
            und = {
                "imul": "o no b ae",
                "bt": "b ae",
                "lzcnt": "b ae e ne",
                "shl": "b ae e ne be a s ns p np",
                "shr": "b ae e ne be a s ns p np",
                "sar": "b ae e ne be a s ns p np",
            }.get(op)
            if und and cc not in und.split():
                continue
            first = {
                "inc": f"inc {n[a]}",
                "dec": f"dec {n[a]}",
                "neg": f"neg {n[a]}",
                "shl": f"shl {n[a]}, 3",
                "shr": f"shr {n[a]}, 1" if cc in ("o", "no") else f"shr {n[a]}, 5",
                "sar": f"sar {n[a]}, 7",
                "bt": f"bt {n[a]}, {rnd.randrange(w)}",
                "ucomisd": "ucomisd xmm1, xmm2",
            }.get(op, f"{op} {n[a]}, {n[b]}")
            add(f"{op}{w} j{cc}", c, f"{first}; j{cc} 1f; mov {G32[d]}, 77; 1:", 0)
            add(f"{op}{w} set{cc}", c, f"{first}; set{cc} {G8[d]}", 0)
            add(f"{op}{w} cmov{cc}", c, f"{first}; cmov{cc} {G64[d]}, {G64[e]}", 0)
    for w in (32, 64):
        c = Ctx()
        a = c.reg()
        i = imm(w, True)
        m = mem(c, w)
        d = c.reg()
        add(f"cmp{w} m,{i} j{cc}", c, f"cmp {m}, {i}; j{cc} 1f; mov {G32[d]}, 77; 1:", 0)
# carry chains
for w in (32, 64):
    n = NAMES[w]
    c = Ctx()
    a, b, d, e = c.reg(), c.reg(), c.reg(), c.reg()
    add(f"add adc{w}", c, f"add {n[a]}, {n[b]}; adc {n[d]}, {n[e]}")
    add(f"sub sbb{w}", c, f"sub {n[a]}, {n[b]}; sbb {n[d]}, {n[e]}")
    add(f"cmp sbb same{w}", c, f"cmp {n[a]}, {n[b]}; sbb {n[d]}, {n[d]}")
    add(f"neg sbb{w}", c, f"neg {n[a]}; sbb {n[d]}, {n[d]}")
    add(f"add inc adc{w}", c, f"add {n[a]}, {n[b]}; inc {n[a]}; adc {n[d]}, 0")
    add(f"cmp adc -1 {w}", c, f"cmp {n[a]}, {n[b]}; adc {n[d]}, -1")
    add(f"shr adc{w}", c, f"shr {n[a]}, 1; adc {n[d]}, 0")
    add(f"shl adc{w}", c, f"shl {n[a]}, 1; adc {n[d]}, {n[d]}")
    add(f"shr rcr{w}", c, f"shr {n[a]}, 1; rcr {n[d]}, 1")
    add(f"bt sbb{w}", c, f"bt {n[a]}, {n[b]}; sbb {n[d]}, {n[d]}")
    add(f"add rcl{w}", c, f"add {n[a]}, {n[b]}; rcl {n[d]}, 1")
# --- flags
for op in "cmc clc stc lahf sahf".split():
    add(op, Ctx(), op)
add("pushfq pop", Ctx(), "pushfq; pop rax; and rax, 0x8d5")
c = Ctx()
add("push popfq", c, "and rbx, 0x8d5; push rbx; popfq")
# --- stack
for v in range(VARIANTS):
    c = Ctx()
    a, b = c.reg(), c.reg()
    add("push pop", c, f"push {G64[a]}; pop {G64[b]}")
    add("push16 pop16", c, f"push {G16[a]}; pop {G16[b]}")
    c = Ctx()
    m = mem(c, 64)
    b = c.reg()
    add("push m pop", c, f"push {m}; pop {G64[b]}")
    add("push pop m", c, f"push {G64[b]}; pop {m}")
    i = imm(32)
    c = Ctx()
    b = c.reg()
    add(f"push {i}", c, f"push {i}; pop {G64[b]}")
    add("push imm8", c, f"push {imm(8)}; pop {G64[b]}")
add("enter leave", Ctx(), "enter 32, 0; mov rax, [rsp+32]; leave")
c = Ctx()
add("push rsp", c, "push rsp; pop rax; sub rax, rsp")
add("pop rsp", c, "mov rbx, rsp; push rbx; pop rsp; sub rbx, rsp")
add("xlat", (lambda c: (c.kinds.__setitem__(3, ADDR), c)[1])(Ctx()), "xlatb")
# --- strings: rsi, rdi, rcx
for op in "movs stos lods scas cmps".split():
    for w, s in ((8, "b"), (16, "w"), (32, "d"), (64, "q")):
        for d in ("cld", "std"):
            for pre in ("", "rep") if op in ("movs", "stos", "lods") else ("", "repe", "repne"):
                c = Ctx()
                c.kinds[6] = ADDR
                c.kinds[7] = ADDR
                c.kinds[1] = COUNT
                mask = 0 if op in ("movs", "stos", "lods") else ALL
                n = f"{op}{s}"
                ops = {"movs": f"movs{s}", "stos": f"stos{s}", "lods": f"lods{s}", "scas": f"scas{s}", "cmps": f"cmps{s}"}[op]
                if ops == "movsd":
                    ops = "movs dword ptr [rdi], dword ptr [rsi]"
                if ops == "cmpsd":
                    ops = "cmps dword ptr [rsi], dword ptr [rdi]"
                add(f"{d} {pre} {n}", c, f'{d}; {pre + " " if pre else ""}{ops}', mask)
                if op in ("cmps", "scas") and pre == "repe":
                    # runs of equal elements: copy first
                    c = Ctx()
                    c.kinds[6] = ADDR
                    c.kinds[7] = ADDR
                    c.kinds[1] = COUNT
                    setup = (
                        "mov r8, rcx; mov r9, rsi; mov r10, rdi; rep movsb; mov rcx, r8; mov rsi, r9; mov rdi, r10"
                        if op == "cmps"
                        else "mov r8, rcx; mov r10, rdi; rep stosb; mov rcx, r8; mov rdi, r10"
                    )
                    back = f"; lea rsi, [rsi+rcx-{w // 8}]; lea rdi, [rdi+rcx-{w // 8}]" if d == "std" else ""
                    add(f"{d} {pre} {n} equal", c, f"cld; {setup}{back}; {d}; {pre} {ops}", mask)

# ---------------------------------------------------------------- vectors
N_INT = len(cases)


def x(n, w=128):
    return f'{"y" if w == 256 else "x"}mm{n}'


def vregs(k):
    return rnd.sample(range(16), k)


def fpkind(op):
    for suf, k in (("ps", 1), ("ss", 1), ("pd", 2), ("sd", 2)):
        if op.endswith(suf):
            return k
    return 0


def sse2op(op, w=128, imm="", fp=0, memw=None, memonly=False, regonly=False, pre="", align=True, mask=ALL):
    if not memonly:
        a, b = vregs(2)
        add(f"{op} rr{imm}", Ctx(), f"{pre}{op} {x(a)}, {x(b)}{imm}", mask, fp)
    if not regonly:
        (a,) = vregs(1)
        c = Ctx()
        m = mem(c, memw or w, align=align and (memw or w) == 128)
        add(f"{op} {m}{imm}", c, f"{pre}{op} {x(a)}, {m}{imm}", mask, fp)


def avx3(op, widths=(128, 256), imm="", fp=0, memw=None, regonly=False):
    for w in widths:
        a, b, d = vregs(3)
        add(f"{op} {x(d, w)},{x(a, w)},{x(b, w)}{imm}", Ctx(), f"{op} {x(d, w)}, {x(a, w)}, {x(b, w)}{imm}", ALL, fp)
        if not regonly:
            a, d = vregs(2)
            c = Ctx()
            m = mem(c, memw or w)
            add(f"{op} {x(d, w)},{x(a, w)},{m}{imm}", c, f"{op} {x(d, w)}, {x(a, w)}, {m}{imm}", ALL, fp)


def avx2op(op, widths=(128, 256), imm="", fp=0, memw=None, srcw=None, dstw=None, regonly=False):
    for w in widths:
        a, d = vregs(2)
        sw, dw = srcw or w, dstw or w
        add(f"{op} {x(d, dw)},{x(a, sw)}{imm}", Ctx(), f"{op} {x(d, dw)}, {x(a, sw)}{imm}", ALL, fp)
        if not regonly:
            (d,) = vregs(1)
            c = Ctx()
            mw = memw[w] if isinstance(memw, dict) else memw or sw
            m = mem(c, mw)
            add(f"{op} {x(d, dw)},{m}{imm}", c, f"{op} {x(d, dw)}, {m}{imm}", ALL, fp)


F3 = "add sub mul div min max".split()
for t, fw, k in (("ps", 128, 1), ("pd", 128, 2), ("ss", 32, 1), ("sd", 64, 2)):
    for op in F3 + ["sqrt"]:
        sse2op(op + t, memw=fw, fp=k)
        if op != "sqrt":
            avx3("v" + op + t, (128, 256) if fw == 128 else (128,), fp=k, memw=None if fw == 128 else fw)
        elif fw == 128:
            avx2op("v" + op + t, fp=k)
        else:
            avx3("v" + op + t, (128,), fp=k, memw=fw)
    for p in range(8):
        sse2op("cmp" + t, memw=fw, imm=f", {p}")
    for p in range(32):
        if fw == 128:
            avx3("vcmp" + t, (rnd.choice([128, 256]),), imm=f", {p}")
        else:
            avx3("vcmp" + t, (128,), imm=f", {p}", memw=fw)
for op in "and andn or xor unpckl unpckh addsub hadd hsub".split():
    for t, k in (("ps", 1), ("pd", 2)):
        k = k if op in ("addsub", "hadd", "hsub") else 0
        sse2op(op + t, fp=k)
        avx3("v" + op + t, fp=k)
for op in "movshdup movsldup".split():
    sse2op(op)
    avx2op("v" + op)
sse2op("movddup", memw=64)
avx2op("vmovddup", memw={128: 64, 256: 256})
for op, n in (
    ("shufps", 4),
    ("shufpd", 4),
    ("blendps", 3),
    ("blendpd", 3),
    ("pblendw", 3),
    ("palignr", 5),
    ("mpsadbw", 4),
    ("dpps", 4),
    ("dppd", 4),
):
    for _ in range(n):
        i = rnd.choice([0, 1, 5, 15, 16, 17, 27, 31, 33, 0xFF, rnd.randrange(256)]) if op == "palignr" else rnd.randrange(256)
        sse2op(op, imm=f", {i}", fp=fpkind(op) if op.startswith("dp") else 0)
        avx3("v" + op, (128,) if op == "dppd" else (128, 256), imm=f", {i}", fp=fpkind(op) if op.startswith("dp") else 0)
for op in ("roundps", "roundpd", "roundss", "roundsd"):
    for i in (0, 1, 2, 3, 4, 8, 9, 10, 11, 12):
        fw = {"ps": 128, "pd": 128, "ss": 32, "sd": 64}[op[-2:]]
        sse2op(op, imm=f", {i}", memw=fw, fp=fpkind(op))
        (avx2op if fw == 128 else avx3)(
            "v" + op, (128, 256) if fw == 128 else (128,), imm=f", {i}", memw=None if fw == 128 else fw, fp=fpkind(op)
        )
INT2 = """paddb paddw paddd paddq paddsb paddsw paddusb paddusw psubb psubw psubd psubq psubsb psubsw psubusb psubusw pmullw pmulhw pmulhuw pmuludq pmaddwd psadbw
pand pandn por pxor pcmpeqb pcmpeqw pcmpeqd pcmpgtb pcmpgtw pcmpgtd pminsw pminub pmaxsw pmaxub pavgb pavgw packsswb packssdw packuswb punpcklbw punpcklwd punpckldq punpcklqdq
punpckhbw punpckhwd punpckhdq punpckhqdq pshufb phaddw phaddd phaddsw phsubw phsubd phsubsw pmaddubsw pmulhrsw psignb psignw psignd pminsb pminsd pminuw pminud pmaxsb pmaxsd pmaxuw pmaxud
pmuldq pmulld pcmpeqq pcmpgtq packusdw""".split()
for op in INT2:
    sse2op(op)
    avx3("v" + op)
for op in "pabsb pabsw pabsd".split():
    sse2op(op)
    avx2op("v" + op)
sse2op("phminposuw")
avx2op("vphminposuw", (128,))
for op in "psllw pslld psllq psrlw psrld psrlq psraw psrad".split():
    a, b, d = vregs(3)
    add(f"{op} by xmm", Ctx(), f"psrlq {x(b)}, 58; {op} {x(a)}, {x(b)}")
    add(f"{op} by large xmm", Ctx(), f"{op} {x(a)}, {x(b)}")
    c = Ctx()
    m = mem(c, 128, align=True, form=1)
    add(f"{op} m", c, f'and qword ptr [{m.split("[")[1]}, 63; {op} {x(a)}, {m}')
    for w in (128, 256):
        add(f"v{op} by xmm {w}", Ctx(), f"vpsrlq {x(b)}, {x(b)}, 58; v{op} {x(d, w)}, {x(a, w)}, {x(b)}")
        c = Ctx()
        m = mem(c, 128, form=1)
        add(f"v{op} {w} m", c, f'and qword ptr [{m.split("[")[1]}, 63; v{op} {x(d, w)}, {x(a, w)}, {m}')
    for n in (0, 1, 7, 15, 16, 31, 32, 63, 64, 255):
        add(f"{op} {n}", Ctx(), f"{op} {x(a)}, {n}")
        w = rnd.choice([128, 256])
        add(f"v{op} {n} {w}", Ctx(), f"v{op} {x(d, w)}, {x(a, w)}, {n}")
for op in ("pslldq", "psrldq"):
    for n in (0, 1, 7, 8, 15, 16, 200):
        a, d = vregs(2)
        add(f"{op} {n}", Ctx(), f"{op} {x(a)}, {n}")
        add(f"v{op} {n}", Ctx(), f"v{op} {x(d, 256)}, {x(a, 256)}, {n}")
        add(f"v{op} {n} 128", Ctx(), f"v{op} {x(d)}, {x(a)}, {n}")
for op in ("pshufd", "pshufhw", "pshuflw"):
    for _ in range(4):
        i = rnd.randrange(256)
        sse2op(op, imm=f", {i}")
        avx2op("v" + op, imm=f", {i}")
for op, mw in (
    ("pmovsxbw", 64),
    ("pmovsxbd", 32),
    ("pmovsxbq", 16),
    ("pmovsxwd", 64),
    ("pmovsxwq", 32),
    ("pmovsxdq", 64),
    ("pmovzxbw", 64),
    ("pmovzxbd", 32),
    ("pmovzxbq", 16),
    ("pmovzxwd", 64),
    ("pmovzxwq", 32),
    ("pmovzxdq", 64),
):
    sse2op(op, memw=mw)
    avx2op("v" + op, (128,), memw=mw)
    avx2op("v" + op, (256,), srcw=128, memw=mw * 2)
# conversions
for op, mw, k in (("cvtdq2ps", 128, 0), ("cvtps2dq", 128, 0), ("cvttps2dq", 128, 0), ("cvtdq2pd", 64, 0), ("cvtps2pd", 64, 2)):
    sse2op(op, memw=mw, fp=k)
for op, k in (("cvtpd2dq", 0), ("cvttpd2dq", 0), ("cvtpd2ps", 1)):
    sse2op(op, fp=k)
    avx2op("v" + op, (128,), fp=k)
    avx2op("v" + op, (256,), dstw=128, fp=k)
for op, k in (("vcvtdq2ps", 0), ("vcvtps2dq", 0), ("vcvttps2dq", 0)):
    avx2op(op)
for op, k in (("vcvtdq2pd", 0), ("vcvtps2pd", 2)):
    avx2op(op, (128,), memw=64, fp=k)
    avx2op(op, (256,), srcw=128, fp=k)
sse2op("cvtss2sd", memw=32, fp=2)
sse2op("cvtsd2ss", memw=64, fp=1)
avx3("vcvtss2sd", (128,), memw=32, fp=2)
avx3("vcvtsd2ss", (128,), memw=64, fp=1)
for w in (32, 64):
    for t in ("ss", "sd"):
        a, b = vregs(2)
        c = Ctx()
        r = c.reg()
        add(f"cvtsi2{t} {w}", c, f"cvtsi2{t} {x(a)}, {NAMES[w][r]}")
        add(f"vcvtsi2{t} {w}", c, f"vcvtsi2{t} {x(a)}, {x(b)}, {NAMES[w][r]}")
        c = Ctx()
        m = mem(c, w)
        add(f"cvtsi2{t} {m}", c, f"cvtsi2{t} {x(a)}, {m}")
        add(f"vcvtsi2{t} {m}", c, f"vcvtsi2{t} {x(a)}, {x(b)}, {m}")
        for op in (f"cvt{t}2si", f"cvtt{t}2si"):
            for v in ("", "v"):
                c = Ctx()
                r = c.reg()
                add(f"{v}{op} {w}", c, f"{v}{op} {NAMES[w][r]}, {x(a)}")
                add(
                    f"{v}{op} {w} small",
                    c,
                    f"cvtsi2{t} {x(a)}, {NAMES[32][r]}; divs{t[1]} {x(a)}, {x(b)}; {v}{op} {NAMES[w][r]}, {x(a)}",
                )
                c = Ctx()
                r = c.reg()
                m = mem(c, 32 if t == "ss" else 64)
                add(f"{v}{op} {w} {m}", c, f"{v}{op} {NAMES[w][r]}, {m}")
for op in ("ucomiss", "comiss", "ucomisd", "comisd"):
    mw = 32 if op.endswith("ss") else 64
    sse2op(op, memw=mw)
    avx2op("v" + op, (128,), memw=mw)
    (a,) = vregs(1)
    add(f"{op} same", Ctx(), f"{op} {x(a)}, {x(a)}")
# moves
for op, w in (
    ("movaps", 128),
    ("movups", 128),
    ("movapd", 128),
    ("movupd", 128),
    ("movdqa", 128),
    ("movdqu", 128),
    ("movss", 32),
    ("movsd", 64),
    ("movq", 64),
):
    al = op in ("movaps", "movapd", "movdqa")
    sse2op(op, memw=w, align=al)
    (a,) = vregs(1)
    c = Ctx()
    m = mem(c, w, align=al)
    add(f"{op} {m} store", c, f"{op} {m}, {x(a)}")
    for vw in ((128, 256) if w == 128 else (128,)):
        a, b, d = vregs(3)
        if op in ("movss", "movsd"):
            add(f"v{op} rrr", Ctx(), f"v{op} {x(a)}, {x(b)}, {x(d)}")
        else:
            add(f"v{op} rr {vw}", Ctx(), f"v{op} {x(a, vw)}, {x(b, vw)}")
        mw = vw if w == 128 else w
        c = Ctx()
        m = mem(c, mw, align=al)
        add(f"v{op} {m} load", c, f"v{op} {x(a, vw)}, {m}")
        add(f"v{op} {m} store", c, f"v{op} {m}, {x(a, vw)}")
for op in "movhps movlps movhpd movlpd".split():
    a, b = vregs(2)
    c = Ctx()
    m = mem(c, 64)
    add(f"{op} load", c, f"{op} {x(a)}, {m}")
    add(f"{op} store", c, f"{op} {m}, {x(a)}")
    add(f"v{op} load", c, f"v{op} {x(a)}, {x(b)}, {m}")
    add(f"v{op} store", c, f"v{op} {m}, {x(a)}")
for op in "movhlps movlhps".split():
    sse2op(op, regonly=True)
    avx3("v" + op, (128,), regonly=True)
for w, op in ((32, "movd"), (64, "movq")):
    (a,) = vregs(1)
    c = Ctx()
    r = c.reg()
    for v in ("", "v"):
        add(f"{v}{op} to xmm", c, f"{v}{op} {x(a)}, {NAMES[w][r]}")
        add(f"{v}{op} from xmm", c, f"{v}{op} {NAMES[w][r]}, {x(a)}")
    c = Ctx()
    m = mem(c, w)
    for v in ("", "v"):
        add(f"{v}{op} {m}", c, f"{v}{op} {x(a)}, {m}")
        add(f"{v}{op} {m} store", c, f"{v}{op} {m}, {x(a)}")
for op, w in (("movntps", 128), ("movntdq", 128), ("movntpd", 128)):
    (a,) = vregs(1)
    c = Ctx()
    m = mem(c, 128, align=True)
    add(op, c, f"{op} {m}, {x(a)}")
    add("v" + op, c, f"v{op} {m}, {x(a)}")
(a,) = vregs(1)
c = Ctx()
m = mem(c, 128, align=True)
add("movntdqa", c, f"movntdqa {x(a)}, {m}")
c = Ctx()
m = mem(c, 128)
add("lddqu", c, f"lddqu {x(a)}, {m}")
c = Ctx()
m = mem(c, 256)
add("vlddqu", c, f"vlddqu {x(a, 256)}, {m}")
c = Ctx()
r = c.reg()
m = mem(c, 64)
add("movnti", c, f"movnti {m}, {G64[r]}")
c = Ctx()
c.kinds[7] = ADDR
a, b = vregs(2)
add("maskmovdqu", c, f"maskmovdqu {x(a)}, {x(b)}")
for op in "movmskps movmskpd pmovmskb".split():
    (a,) = vregs(1)
    c = Ctx()
    r = c.reg()
    add(op, c, f"{op} {G32[r]}, {x(a)}")
    add("v" + op, c, f"v{op} {G32[r]}, {x(a)}")
    add("v" + op + " ymm", c, f"v{op} {G32[r]}, {x(a, 256)}")
for op, w, n in (("pinsrb", 8, 16), ("pinsrw", 16, 8), ("pinsrd", 32, 4), ("pinsrq", 64, 2)):
    for i in {0, n - 1, rnd.randrange(n), n + 1}:
        a, b = vregs(2)
        c = Ctx()
        r = c.reg()
        rn = NAMES[max(w, 32)][r]
        add(f"{op} {i}", c, f"{op} {x(a)}, {rn}, {i}")
        add(f"v{op} {i}", c, f"v{op} {x(a)}, {x(b)}, {rn}, {i}")
        c = Ctx()
        m = mem(c, w)
        add(f"{op} {m} {i}", c, f"{op} {x(a)}, {m}, {i}")
        add(f"v{op} {m} {i}", c, f"v{op} {x(a)}, {x(b)}, {m}, {i}")
for op, w, n in (("pextrb", 8, 16), ("pextrw", 16, 8), ("pextrd", 32, 4), ("pextrq", 64, 2), ("extractps", 32, 4)):
    for i in {0, n - 1, rnd.randrange(n), n + 1}:
        (a,) = vregs(1)
        c = Ctx()
        r = c.reg()
        rn = NAMES[max(w, 32)][r]
        add(f"{op} {i}", c, f"{op} {rn}, {x(a)}, {i}")
        add(f"v{op} {i}", c, f"v{op} {rn}, {x(a)}, {i}")
        c = Ctx()
        m = mem(c, w)
        add(f"{op} {m} {i}", c, f"{op} {m}, {x(a)}, {i}")
        add(f"v{op} {m} {i}", c, f"v{op} {m}, {x(a)}, {i}")
for i in [rnd.randrange(256) for _ in range(5)]:
    sse2op("insertps", memw=32, imm=f", {i}")
    avx3("vinsertps", (128,), memw=32, imm=f", {i}")
sse2op("ptest")
avx2op("vptest")
avx2op("vtestps")
avx2op("vtestpd")
for op in "blendvps blendvpd pblendvb".split():
    a, b = rnd.sample(range(1, 16), 2)
    add(op, Ctx(), f"{op} {x(a)}, {x(b)}, xmm0")
    c = Ctx()
    m = mem(c, 128, align=True)
    add(op + " m", c, f"{op} {x(a)}, {m}, xmm0")
    for w in (128, 256):
        a, b, d, e = vregs(4)
        vop = "v" + op
        add(f"{vop} {w}", Ctx(), f"{vop} {x(a, w)}, {x(b, w)}, {x(d, w)}, {x(e, w)}")
        c = Ctx()
        m = mem(c, w)
        add(f"{vop} {w} m", c, f"{vop} {x(a, w)}, {x(b, w)}, {m}, {x(e, w)}")
for op in ("pcmpistri", "pcmpistrm", "pcmpestri", "pcmpestrm"):
    for i in range(0, 128, 1 if op == "pcmpistri" else 5):
        a, b = rnd.sample(range(1, 16), 2)
        c = Ctx(avoid=[0, 1, 2])
        pre = ""
        if "str" in op and op[4] == "e":
            pre = "and eax, 31; and edx, 31; sub eax, 8; sub edx, 8; "
        # operands with short strings, matching bytes and zeros: small alphabets
        short = f"pand {x(a)}, xmmword ptr [rip+alphabet]; pand {x(b)}, xmmword ptr [rip+alphabet]; "
        v = rnd.choice(["", "v"])
        add(f"{v}{op} {i}", c, f"{short}{pre}{v}{op} {x(a)}, {x(b)}, {i}")
for i in (0, 1, 16, 17, 0xFF):
    sse2op("pclmulqdq", imm=f", {i}")
    avx3("vpclmulqdq", (128,), imm=f", {i}")
for op in "aesenc aesenclast aesdec aesdeclast".split():
    sse2op(op)
    avx3("v" + op, (128,))
sse2op("aesimc")
avx2op("vaesimc", (128,))
for i in (0, 1, 0x36, 0xFF):
    sse2op("aeskeygenassist", imm=f", {i}")
# AVX and AVX2 only
for op, mw in (("vbroadcastss", 32),):
    avx2op(op, (128, 256), srcw=128, memw=mw)
avx2op("vbroadcastsd", (256,), srcw=128, memw=64)
for op, mw in (("vpbroadcastb", 8), ("vpbroadcastw", 16), ("vpbroadcastd", 32), ("vpbroadcastq", 64)):
    avx2op(op, (128, 256), srcw=128, memw=mw)
for op in ("vbroadcastf128", "vbroadcasti128"):
    (a,) = vregs(1)
    c = Ctx()
    m = mem(c, 128)
    add(op, c, f"{op} {x(a, 256)}, {m}")
for op in ("vinsertf128", "vinserti128"):
    for i in (0, 1):
        a, b, d = vregs(3)
        add(f"{op} {i}", Ctx(), f"{op} {x(a, 256)}, {x(b, 256)}, {x(d)}, {i}")
        c = Ctx()
        m = mem(c, 128)
        add(f"{op} {m} {i}", c, f"{op} {x(a, 256)}, {x(b, 256)}, {m}, {i}")
for op in ("vextractf128", "vextracti128"):
    for i in (0, 1):
        a, b = vregs(2)
        add(f"{op} {i}", Ctx(), f"{op} {x(a)}, {x(b, 256)}, {i}")
        c = Ctx()
        m = mem(c, 128)
        add(f"{op} {m} {i}", c, f"{op} {m}, {x(b, 256)}, {i}")
for op in ("vperm2f128", "vperm2i128", "vpblendd"):
    for i in (0x20, 0x31, 0x13, 0x02, 0x08, 0x80, 0x01, rnd.randrange(256)):
        avx3(op, (256,) if op != "vpblendd" else (128, 256), imm=f", {i}")
for op in ("vpermq", "vpermpd"):
    for i in (0x1B, 0xD8, 0x4E, rnd.randrange(256)):
        avx2op(op, (256,), imm=f", {i}")
for op in ("vpermd", "vpermps"):
    avx3(op, (256,))
for op in ("vpermilps", "vpermilpd"):
    avx3(op)
    for i in (0x1B, 0xE4, rnd.randrange(256)):
        avx2op(op, imm=f", {i}")
for op in "vpsllvd vpsllvq vpsrlvd vpsrlvq vpsravd".split():
    avx3(op)
    for w in (128, 256):
        a, b, d = vregs(3)
        add(
            f"{op} small {w}",
            Ctx(),
            f'vpsrl{op[-1]} {x(b, w)}, {x(b, w)}, {27 if op[-1] == "d" else 58}; {op} {x(d, w)}, {x(a, w)}, {x(b, w)}',
        )
for op in "vmaskmovps vmaskmovpd vpmaskmovd vpmaskmovq".split():
    for w in (128, 256):
        a, b = vregs(2)
        c = Ctx()
        m = mem(c, w)
        add(f"{op} load {w}", c, f"{op} {x(a, w)}, {x(b, w)}, {m}")
        add(f"{op} store {w}", c, f"{op} {m}, {x(b, w)}, {x(a, w)}")
for op, iw, dw, elt in (
    ("vpgatherdd", 32, 32, 32),
    ("vpgatherdq", 32, 64, 64),
    ("vpgatherqd", 64, 32, 32),
    ("vpgatherqq", 64, 64, 64),
    ("vgatherdps", 32, 32, 32),
    ("vgatherdpd", 32, 64, 64),
    ("vgatherqps", 64, 32, 32),
    ("vgatherqpd", 64, 64, 64),
):
    for w in (128, 256):
        a, i, k = vregs(3)
        c = Ctx()
        b = c.reg(kind=ADDR)
        dstw = 128 if op in ("vpgatherqd", "vgatherqps") else w
        idxw = 128 if op in ("vpgatherdq", "vgatherdpd") else w
        add(
            f"{op} {w}",
            c,
            f'vpsrl{"d" if iw == 32 else "q"} {x(i, idxw)}, {x(i, idxw)}, {iw - 5}; {op} {x(a, dstw)}, [{G64[b]}+{x(i, idxw)}*{rnd.choice([1, 2, 4, 8])}{rnd.randrange(-100, 100):+d}], {x(k, dstw)}',
        )
avx2op("vcvtph2ps", (128,), memw=64, fp=1)
avx2op("vcvtph2ps", (256,), srcw=128, fp=1)
for i in range(5):
    a, b = vregs(2)
    add(f"vcvtps2ph {i}", Ctx(), f"vcvtps2ph {x(a)}, {x(b)}, {i}")
    add(f"vcvtps2ph {i} ymm", Ctx(), f"vcvtps2ph {x(a)}, {x(b, 256)}, {i}")
    c = Ctx()
    m = mem(c, 64)
    add(f"vcvtps2ph {m} {i}", c, f"vcvtps2ph {m}, {x(b)}, {i}")
for op in "vfmadd vfmsub vfnmadd vfnmsub vfmaddsub vfmsubadd".split():
    for o in ("132", "213", "231"):
        for t in ("ps", "pd") + (("ss", "sd") if not op.endswith(("addsub", "subadd")) else ()):
            sc = t[0] == "s"
            avx3(op + o + t, (128,) if sc else (128, 256), fp=fpkind(t), memw={"ss": 32, "sd": 64}.get(t))
add("vzeroupper", Ctx(), "vzeroupper")
add("vzeroall", Ctx(), "vzeroall")
# rounding modes from MXCSR
for rc in (1, 2, 3):
    csr = 0x1F80 | rc << 13
    for t in ("ss", "sd"):
        a, b = vregs(2)
        c = Ctx()
        r = c.reg()
        add(
            f"cvt{t}2si rc {rc}",
            c,
            f"push {csr}; ldmxcsr [rsp]; cvt{t}2si {G64[r]}, {x(a)}; mov dword ptr [rsp], 0x1f80; ldmxcsr [rsp]; lea rsp, [rsp+8]",
        )
        add(
            f"round{t} rc {rc}",
            Ctx(),
            f"push {csr}; ldmxcsr [rsp]; round{t} {x(a)}, {x(b)}, 4; mov dword ptr [rsp], 0x1f80; ldmxcsr [rsp]; lea rsp, [rsp+8]",
            ALL,
            fpkind(t),
        )
    a, b = vregs(2)
    add(
        f"cvtps2dq rc {rc}",
        Ctx(),
        f"push {csr}; ldmxcsr [rsp]; cvtps2dq {x(a)}, {x(b)}; vcvtpd2dq {x(b)}, {x(b, 256)}; mov dword ptr [rsp], 0x1f80; ldmxcsr [rsp]; lea rsp, [rsp+8]",
    )
add("stmxcsr", Ctx(), "push 0; stmxcsr [rsp]; pop rax; and eax, 0xffc0")


# ---------------------------------------------------------------- x87 (results as 64-bit floats and integers)
def fmem(c, w):
    return mem(c, w, form=1)


def x87(name, c, text, mask=ALL):
    add("x87 " + name, c, "fninit; " + text + "; fninit", mask, 2)


c = Ctx()
m = fmem(c, 64)
M = "[" + m.split("[")[1]
x87("fld64 fstp64", c, f"fld qword ptr {M}; fstp qword ptr [rip+scratch+8]")
x87("fld32 fstp64", c, f"fld dword ptr {M}; fstp qword ptr [rip+scratch+8]")
x87("fld64 fstp32", c, f"fld qword ptr {M}; fstp dword ptr [rip+scratch+8]")
for w, p in ((16, "word"), (32, "dword"), (64, "qword")):
    x87(f"fild{w} fistp64", c, f"fild {p} ptr {M}; fistp qword ptr [rip+scratch+8]")
    x87(f"fild{w} fstp64", c, f"fild {p} ptr {M}; fstp qword ptr [rip+scratch+8]")
    x87(f"fld fistp{w}", c, f"fld qword ptr {M}; fistp {p} ptr [rip+scratch+8]")
    x87(f"fld fisttp{w}", c, f"fld qword ptr {M}; fisttp {p} ptr [rip+scratch+8]")
for op in "fadd fsub fsubr fmul fdiv fdivr".split():
    x87(
        f"{op} m64",
        c,
        f"movq qword ptr [rip+scratch], xmm1; fld qword ptr [rip+scratch]; {op} qword ptr {M}; fstp qword ptr [rip+scratch+8]",
    )
    x87(f"{op} m32", c, f"fld1; {op} dword ptr {M}; fstp qword ptr [rip+scratch+8]")
    x87(f"{op}p", c, f"fld qword ptr {M}; fld1; {op}p st(1), st; fstp qword ptr [rip+scratch+8]")
    x87(
        f"{op} st,st1",
        c,
        f"fld qword ptr {M}; fldpi; {op} st, st(1); fstp qword ptr [rip+scratch+8]; fstp qword ptr [rip+scratch+16]",
    )
for op in "fabs fchs fsqrt frndint fxtract".split():
    x87(op, c, f"fld qword ptr {M}; {op}; fstp qword ptr [rip+scratch+8]")
for op in "fld1 fldz fldpi fldl2e fldl2t fldlg2 fldln2".split():
    x87(op, c, f"{op}; fstp qword ptr [rip+scratch+8]")
for op in "fcomi fucomi fcomip fucomip".split():
    x87(op, c, f"fld qword ptr {M}; fld qword ptr [rip+scratch+2048]; {op} st, st(1); pushfq; pop r15; and r15d, 0x45", 0)
x87("fxch", c, f"fld qword ptr {M}; fld1; fxch st(1); fstp qword ptr [rip+scratch+8]; fstp qword ptr [rip+scratch+16]")
x87("fnstcw", c, "fnstcw word ptr [rip+scratch+8]")
x87("fnstsw", c, f"fld qword ptr {M}; fldz; fucompp; fnstsw ax; and ax, 0x4500")
for rc in (0, 1, 2, 3):
    x87(
        f"fldcw rc {rc} fistp",
        c,
        f"push {0x37f | rc << 10}; fldcw word ptr [rsp]; pop rax; fld qword ptr {M}; fistp qword ptr [rip+scratch+8]",
    )
    x87(
        f"fldcw rc {rc} frndint",
        c,
        f"push {0x37f | rc << 10}; fldcw word ptr [rsp]; pop rax; fld qword ptr {M}; frndint; fstp qword ptr [rip+scratch+8]",
    )
for cc in ("b", "e", "be", "u", "nb", "ne", "nbe", "nu"):
    x87("fcmov" + cc, c, f"fld1; fldz; fcmov{cc} st, st(1); fstp qword ptr [rip+scratch+8]")
x87("fld80 fstp80", c, f"fld tbyte ptr {M}; fstp tbyte ptr [rip+scratch+8]")
x87("fscale", c, f"fild word ptr {M}; fld1; fscale; fstp qword ptr [rip+scratch+8]")
x87(
    "fprem",
    c,
    f"fild dword ptr {M}; fld qword ptr [rip+scratch+2048]; fprem; fstp qword ptr [rip+scratch+8]; fnstsw ax; and ax, 0x400",
)


# ---------------------------------------------------------------- the address register is also the operand
N_VEC = len(cases) - N_INT
for w in (8, 16, 32, 64):
    for op in "mov add sub and or xor adc sbb cmp test xchg xadd".split():
        for form in ("rm", "mr"):
            if op in ("xchg", "xadd", "test") and form == "rm":
                continue
            for v in range(2):
                c = Ctx()
                r = c.reg(kind=ADDR, low=w == 8 and v == 1)
                d = rnd.randrange(-100, 100)
                c.disp = d
                n = NAMES[w][r]
                m = f"{PTR[w]} [{G64[r]}{d:+d}]"
                add(
                    f"{op}{w} self {form}",
                    c,
                    f"{op} {n}, {m}" if form == "rm" else f"{op} {m}, {n}",
                    ALL if op not in ("and", "or", "xor", "test") else ALL & ~AF,
                )
for op, s, d in [
    ("movzx", 8, 32),
    ("movzx", 16, 32),
    ("movzx", 8, 64),
    ("movsx", 8, 32),
    ("movsx", 16, 64),
    ("movsx", 8, 16),
    ("movsxd", 32, 64),
]:
    c = Ctx()
    r = c.reg(kind=ADDR)
    add(f"{op}{d},{s} self", c, f"{op} {NAMES[d][r]}, {PTR[s]} [{G64[r]}+5]")
    c = Ctx()
    r = c.reg(kind=ADDR)
    i = c.reg(kind=SINDEX)
    add(f"{op}{d},{s} self index", c, f"{op} {NAMES[d][i]}, {PTR[s]} [{G64[r]}+{G64[i]}*4+5]")
for w in (32, 64):
    for op, mask in (
        ("imul", CF | OF),
        ("bsf", ZF),
        ("tzcnt", CF | ZF),
        ("popcnt", ALL),
        ("movbe", ALL),
        ("cmovne", ALL),
        ("cmovb", ALL),
        ("mov", ALL),
    ):
        c = Ctx()
        r = c.reg(kind=ADDR)
        i = c.reg(kind=SINDEX)
        add(f"{op}{w} self", c, f"{op} {NAMES[w][r]}, {PTR[w]} [{G64[r]}+{G64[i]}*2-3]", mask)
        add(f"{op}{w} index", c, f"{op} {NAMES[w][i]}, {PTR[w]} [{G64[r]}+{G64[i]}*8-3]", mask)
    c = Ctx()
    a = c.reg()
    b = c.reg()
    n = NAMES[w]
    for k, t in enumerate(
        (
            f"lea {n[a]}, [{G64[a]}+{G64[a]}*4+7]",
            f"lea {n[a]}, [{G64[b]}+{G64[a]}*8-5]",
            f"lea {n[a]}, [{G64[a]}+{G64[b]}]",
            f"imul {n[a]}, {n[a]}, 77",
            f"imul {n[a]}, {n[a]}",
            f"xadd {n[a]}, {n[a]}",
            f"xchg {n[a]}, {n[a]}",
            f"sub {n[a]}, {n[a]}",
            f"sbb {n[a]}, {n[a]}",
            f"adc {n[a]}, {n[a]}",
            f"cmove {n[a]}, {n[a]}",
            f"cmove {n[a]}, {n[b]}",
            f"bswap {n[a]}; bswap {n[a]}",
        )
    ):
        add(f"self {w} {k}", c, t, ALL if "imul" not in t else CF | OF)
c = Ctx()
r = c.reg(kind=ADDR)
add("push m self", c, f"push qword ptr [{G64[r]}+3]; pop {G64[r]}")
add("pop m self", c, f"push {G64[r]}; pop qword ptr [{G64[r]}+3]")
c = Ctx(avoid=[0])
r = c.reg(kind=ADDR)
add("cmpxchg self", c, f"mov rax, qword ptr [{G64[r]}]; cmpxchg qword ptr [{G64[r]}], {G64[r]}")
c = Ctx()
c.kinds[0] = ADDR
c.used.add(0)
r = c.reg()
add("cmpxchg rax base", c, f"cmpxchg qword ptr [rax], {G64[r]}")
c = Ctx()
c.kinds[1] = ADDR
r = c.reg(pick=2)
add("shift cl base", c, "shl dword ptr [rcx], cl", CF | PF | ZF | SF)
add("shift rdx, cl after", c, "mov rdx, qword ptr [rcx]; shr rdx, cl; mov ecx, edx; ror rdx, cl", CF)
# ---------------------------------------------------------------- random sequences: register and flag dataflow
N_SELF = len(cases) - N_INT - N_VEC
POOL = [0, 1, 2, 3, 5, 6, 7, 8, 9, 13]  # rax rcx rdx rbx rbp rsi rdi r8 r9 r13: any value
B1, B2, IX = 10, 12, 11  # r10: address (never written), r12: address that steps, r11: small index
CCF = {
    "o": OF,
    "no": OF,
    "b": CF,
    "ae": CF,
    "e": ZF,
    "ne": ZF,
    "be": CF | ZF,
    "a": CF | ZF,
    "s": SF,
    "ns": SF,
    "p": PF,
    "np": PF,
    "l": SF | OF,
    "ge": SF | OF,
    "le": SF | OF | ZF,
    "g": SF | OF | ZF,
}


def seq_mem(w):
    t = rnd.randrange(5)
    d = rnd.randrange(-64, 64)
    if t < 2:
        return f"{PTR[w]} [{G64[B1]}{rnd.choice([0, 8, 16, 24, d]):+d}]"
    if t == 2:
        return f"{PTR[w]} [{G64[B2]}{d:+d}]"
    if t == 3:
        return f"{PTR[w]} [{G64[B1]}+{G64[IX]}*{rnd.choice([1, 2, 4, 8])}{d:+d}]"
    return f"{PTR[w]} [rip+scratch+{MID + (d & ~7)}]"


def seq_insn(defined, prev):
    """One instruction and the flags defined after it, or None. `defined`: the flags it can read."""
    w = rnd.choice([8, 16, 32, 32, 32, 64, 64, 64])
    r = lambda: rnd.choice(prev if prev and rnd.random() < 0.5 else POOL)

    def reg(ww=None):
        ww = ww or w
        k = r()
        return H8[k] if ww == 8 and k < 4 and rnd.random() < 0.3 else NAMES[ww][k]

    def rex_ok(*names):
        return not (
            any(n in H8.values() for n in names)
            and any(n in ("spl", "bpl", "sil", "dil") or n.startswith("r") or "[r1" in n or "r8" in n or "r9" in n for n in names)
        )

    k = rnd.randrange(100)
    AFL = CF | PF | AF | ZF | SF | OF
    if k < 26:
        op = rnd.choice("add or adc sbb and sub xor cmp test add sub cmp".split())
        if op in ("adc", "sbb") and not defined & CF:
            op = "add"
        a, b = rnd.choice(
            [
                (reg(), reg()),
                (reg(), seq_mem(w)),
                (seq_mem(w), reg()),
                (reg(), str(imm(w, rnd.random() < 0.7))),
                (seq_mem(w), str(imm(w, True))),
            ]
        )
        if op == "test" and b.startswith(PTR[w]):
            a, b = b, a
        if not rex_ok(a, b):
            return None
        return f"{op} {a}, {b}", AFL & ~(AF if op in ("or", "and", "xor", "test") else 0)
    if k < 32:
        op = rnd.choice("inc dec neg not".split())
        a = rnd.choice([reg(), reg(), seq_mem(w)])
        return f"{op} {a}", defined if op == "not" else AFL if op == "neg" else (AFL & ~CF) | (defined & CF)
    if k < 42:
        op = rnd.choice("shl shr sar rol ror".split())
        ww = rnd.choice([32, 64])
        a = rnd.choice([NAMES[ww][r()], seq_mem(ww)])
        rot = op in ("rol", "ror")
        if rnd.random() < 0.3:
            return f"{op} {a}, cl", (defined & (PF | AF | ZF | SF | CF)) if rot else defined & (CF | PF | ZF | SF)
        n = rnd.choice([1, rnd.randrange(1, ww)])
        if rot:
            return f"{op} {a}, {n}", (defined & (PF | AF | ZF | SF)) | CF | (OF if n == 1 else 0)
        return f"{op} {a}, {n}", (CF | PF | ZF | SF) | (OF if n == 1 else 0)
    if k < 46:
        ww = rnd.choice([32, 64])
        a = NAMES[ww][r()]
        b = rnd.choice([NAMES[ww][r()], seq_mem(ww)])
        return (f"imul {a}, {b}" if rnd.random() < 0.5 else f"imul {a}, {b}, {imm(ww, True)}"), CF | OF
    if k < 60:
        a, b = rnd.choice(
            [
                (reg(), reg()),
                (reg(), seq_mem(w)),
                (reg(), seq_mem(w)),
                (seq_mem(w), reg()),
                (reg(), str(imm(w))),
                (seq_mem(w), str(imm(w))),
            ]
        )
        return (f"mov {a}, {b}", defined) if rex_ok(a, b) else None
    if k < 66:
        s = rnd.choice([8, 8, 16])
        d = rnd.choice([32, 64] if s == 16 else [16, 32, 64])
        b = rnd.choice([reg(s), seq_mem(s)])
        a = NAMES[d][r()]
        if rnd.random() < 0.2:
            return f"movsxd {G64[r()]}, {rnd.choice([G32[r()], seq_mem(32)])}", defined
        return (f'{rnd.choice(["movzx", "movsx"])} {a}, {b}', defined) if rex_ok(a, b) else None
    if k < 71:
        ww = rnd.choice([32, 64])
        a, b, i = r(), r(), r()
        return (
            rnd.choice(
                [
                    f"lea {NAMES[ww][a]}, [{G64[b]}+{G64[i]}*{rnd.choice([1, 2, 4, 8])}{rnd.randrange(-99, 99):+d}]",
                    f"lea {NAMES[ww][a]}, [{G64[b]}{rnd.randrange(-999, 999):+d}]",
                    f"lea {G64[B2]}, [{G64[B2]}+{rnd.choice([4, 8, -8])}]",
                ]
            ),
            defined,
        )
    if k < 80:
        cc = rnd.choice([c for c, f in CCF.items() if not f & ~defined] or ["x"])
        if cc == "x":
            return None
        if rnd.random() < 0.5:
            return f"set{cc} {rnd.choice([reg(8), seq_mem(8)])}", defined
        ww = rnd.choice([32, 64])
        return f"cmov{cc} {NAMES[ww][r()]}, {rnd.choice([NAMES[ww][r()], seq_mem(ww)])}", defined
    if k < 84:
        ww = rnd.choice([32, 64])
        op = rnd.choice(["bt", "bts", "btr", "btc"])
        return f"{op} {NAMES[ww][r()]}, {rnd.choice([str(rnd.randrange(ww)), NAMES[ww][r()]])}", (defined & ZF) | CF
    if k < 87:
        ww = rnd.choice([32, 64])
        op = rnd.choice(["tzcnt", "lzcnt", "popcnt", "bsf", "bsr"])
        return f"{op} {NAMES[ww][r()]}, {rnd.choice([NAMES[ww][r()], seq_mem(ww)])}", (
            ALL if op == "popcnt" else ZF if op[0] == "b" else CF | ZF
        )
    if k < 92:
        ww = rnd.choice([32, 64])
        a, b = r(), r()
        n = NAMES[ww]
        return rnd.choice(
            [
                (f"xchg {n[a]}, {rnd.choice([n[b], seq_mem(ww)])}", defined),
                (f"bswap {n[a]}", defined),
                (f"xadd {rnd.choice([n[b], seq_mem(ww)])}, {n[a]}", ALL),
                (f"cmpxchg {rnd.choice([n[b], seq_mem(ww)])}, {n[a]}", ALL),
                (f"push {G64[a]}; pop {G64[b]}", defined),
                (rnd.choice(["cdq", "cqo", "cwde", "cdqe", "cbw"]), defined),
                (f"add {G64[B2]}, 8", ALL),
                (f"not {n[a]}", defined),
            ]
        )
    a, b, d = (rnd.randrange(5) for _ in range(3))
    g = r()
    return rnd.choice(
        [
            (f"movd xmm{a}, {G32[g]}", defined),
            (f"movd {G32[g]}, xmm{a}", defined),
            (f"vmovq xmm{a}, {G64[g]}", defined),
            (f"movq {G64[g]}, xmm{a}", defined),
            (f"movdqu xmm{a}, {seq_mem(128)}", defined),
            (f"vmovdqu {seq_mem(256)}, ymm{a}", defined),
            (f"paddd xmm{a}, xmm{b}", defined),
            (f"vpxor ymm{a}, ymm{b}, ymm{d}", defined),
            (f"pshufd xmm{a}, xmm{b}, {rnd.randrange(256)}", defined),
            (f"vpcmpeqb ymm{a}, ymm{b}, {seq_mem(256)}", defined),
            (f"pmovmskb {G32[g]}, xmm{a}", defined),
            (f"vptest ymm{a}, ymm{b}", ALL),
            (f"pinsrw xmm{a}, {G32[g]}, {rnd.randrange(8)}", defined),
            (f"vpextrd {G32[g]}, xmm{a}, {rnd.randrange(4)}", defined),
            ("vzeroupper", defined),
            (f"movsd xmm{a}, {seq_mem(64)}", defined),
            (f"movss {seq_mem(32)}, xmm{a}", defined),
            (f"vinserti128 ymm{a}, ymm{b}, xmm{d}, {rnd.randrange(2)}", defined),
        ]
    )


WORDS = {n: k for t in (G64, G32, G16, G8) for k, n in enumerate(t)} | {h: k for k, h in H8.items()}


def seq(length):
    out, defined, prev, label = [], ALL, [], 0
    open_label = None
    while len(out) < length:
        t = seq_insn(defined, prev)
        if t is None:
            continue
        text, after = t
        if open_label is None and rnd.random() < 0.12:
            cc = rnd.choice([c for c, f in CCF.items() if not f & ~defined] or ["x"])
            if cc != "x":
                label += 1
                open_label = [label, rnd.randrange(1, 4), defined]
                out.append(f"j{cc} {90 + label}f")
        out.append(text)
        defined = after
        prev = [k for k in {WORDS[x] for x in re.findall(r"\b[a-z0-9]+\b", text) if x in WORDS} if k in POOL][:3]
        if open_label:
            open_label[1] -= 1
            if open_label[1] == 0:
                out.append(f"{90 + open_label[0]}:")
                defined &= open_label[2]
                open_label = None
    if open_label:
        out.append(f"{90 + open_label[0]}:")
        defined &= open_label[2]
    return out, defined


SEQS = 3000
for n in range(SEQS):
    c = Ctx()
    c.kinds[B1] = ADDR
    c.kinds[B2] = ADDR
    c.kinds[IX] = SINDEX
    body, defined = seq(rnd.choice([3, 5, 8, 12, 20]))
    if n % 5 == 0:  # a short loop around it
        body = [f"mov r15d, {rnd.randrange(1, 5)}", "80:"] + body + ["dec r15d", "jnz 80b"]
        # the flags at the top of the loop come from dec: what the body reads there must not depend on undefined flags
        defined = ALL & ~CF
        if any(re.match(r"(j|set|cmov)(b|ae|be|a) |adc|sbb", x) for x in body[2:]):
            body.insert(2, "test eax, eax")
        defined = ALL & ~CF & ~AF | AF
    c.used = set()
    c.kinds[15] = RND
    add(f"sequence {n}", c, "; ".join(body).replace(":;", ":"), defined)


def write(out_dir):
    with open(out_dir + "/insn_cases.S", "w") as out:
        out.write(".intel_syntax noprefix\n.text\n.globl case_code\ncase_code:\n")
        for i, case in enumerate(cases):
            out.write(f".p2align 4\ncase_{i}: {case[1]}; pushfq; pop qword ptr [rip+case_flags]; ret\n")
        out.write(".globl case_code_end\ncase_code_end:\n.section .rodata\n.p2align 4\n")
        out.write("alphabet: .quad 0x0301030100030103, 0x0103030103010003\n.globl case_table\ncase_table:\n")
        for i, (_, _, kinds, mask, div, fp, disp) in enumerate(cases):
            divide = div[0] | (div[1] << 7) if div else 0
            packed = sum(k << (4 * j) for j, k in enumerate(kinds))
            out.write(f".long case_{i} - case_code\n.short {mask}\n.byte {divide}, {fp}\n")
            out.write(f".quad 0x{packed:x}\n.long {disp}, 0\n")
        out.write(f".globl case_count\n.p2align 2\ncase_count: .long {len(cases)}\n")
        out.write('.section .note.GNU-stack,"",@progbits\n')
    with open(out_dir + "/insn_names.txt", "w") as out:
        out.writelines(case[0] + "\n" for case in cases)


write(sys.argv[1])
print(len(cases), "cases:", N_INT, "integer,", N_VEC, "vector and x87,", N_SELF, "on their own address,", SEQS, "sequences")
