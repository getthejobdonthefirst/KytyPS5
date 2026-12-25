//! SPIR-V to WGSL for the KytyPS5 web build.
//!
//! KytyPS5's shader recompiler turns PS5 shaders into SPIR-V; browsers only accept WGSL, so this
//! small wasm module runs naga's SPIR-V front end, validator and WGSL back end. The interface is
//! plain exports over linear memory, so no bindings generator is needed:
//!
//!   ptr = alloc(len); write SPIR-V bytes at ptr; ok = translate_at(ptr, len, binding_base)
//!   (or translate_with(ptr, len, binding_base, formats_ptr, formats_len) with storage image
//!   formats as text "binding element format;...", or translate_opts(..., flags) with flags too)
//!   result_ptr(), result_len() -> UTF-8 WGSL (ok = 1) or error text (ok = 0)
//!   dealloc(ptr, len)

use std::alloc::{alloc as raw_alloc, dealloc as raw_dealloc, Layout};

static mut RESULT: Vec<u8> = Vec::new();

#[no_mangle]
pub extern "C" fn alloc(len: usize) -> *mut u8 {
    unsafe { raw_alloc(Layout::from_size_align(len.max(1), 8).unwrap()) }
}

#[no_mangle]
pub extern "C" fn dealloc(ptr: *mut u8, len: usize) {
    unsafe { raw_dealloc(ptr, Layout::from_size_align(len.max(1), 8).unwrap()) }
}

/// KytyPS5 emits Vulkan SPIR-V. WebGPU has no float-controls, so the guest's denormal and
/// rounding modes are dropped (WGSL leaves them to the implementation) along with any extension
/// naga cannot read; whatever still uses one then fails in the parser with a precise error.
fn legalize(spirv: &[u8], single_lane: bool) -> Result<Vec<u8>, String> {
    if spirv.len() % 4 != 0 || spirv.len() < 20 {
        return Err("SPIR-V: bad length".into());
    }
    let words: Vec<u32> = spirv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let mut out: Vec<u32> = words[..5].to_vec();
    // Scalar types by id (0 float, 1 unsigned, 2 signed), for storage image stand-in formats.
    let mut scalars: std::collections::HashMap<u32, u8> = std::collections::HashMap::new();
    let mut i = 5;
    while i < words.len() {
        let count = (words[i] >> 16) as usize;
        let op = words[i] & 0xffff;
        if count == 0 || i + count > words.len() {
            return Err("SPIR-V: truncated instruction".into());
        }
        let mut inst = words[i..i + count].to_vec();
        match op {
            // OpTypeInt, OpTypeFloat
            21 if count >= 4 => {
                scalars.insert(inst[1], if inst[3] != 0 { 2 } else { 1 });
            }
            22 if count >= 3 => {
                scalars.insert(inst[1], 0);
            }
            // OpTypeImage of a storage image without a format (Vulkan's
            // StorageImageWriteWithoutFormat), which naga can't read: a stand-in format of the
            // texel type (Rgba32f, Rgba32ui or Rgba32i) that type_storage_images() replaces.
            25 if count >= 9 && inst[7] == 2 && inst[8] == 0 => {
                inst[8] = match scalars.get(&inst[2]) {
                    Some(1) => 30,
                    Some(2) => 21,
                    _ => 1,
                };
            }
            _ => {}
        }
        let inst = inst.as_slice();
        let drop = match op {
            // OpExtension
            10 => {
                let bytes: Vec<u8> = inst[1..].iter().flat_map(|w| w.to_le_bytes()).collect();
                let name = String::from_utf8_lossy(&bytes[..bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len())]).to_string();
                !naga::front::spv::SUPPORTED_EXTENSIONS.contains(&name.as_str())
            }
            // OpCapability: float controls (DenormPreserve .. RoundingModeRTZ), FloatControls2.
            17 => matches!(inst[1], 4464..=4468 | 6029),
            // OpExecutionMode / OpExecutionModeId: denorm, signed zero, rounding, fast-math defaults.
            16 | 331 => matches!(inst[2], 4459..=4463 | 6028),
            // OpMemoryBarrier, which KytyPS5 puts after each atomic. WGSL's barriers also make the
            // workgroup's threads wait for each other, so naga's storageBarrier() for it is refused
            // outside uniform control flow (and in pixel shaders), and could hang inside it.
            225 => true,
            _ => false,
        };
        if !drop {
            out.extend_from_slice(inst);
        }
        i += count;
    }
    let words = lower_float_class(lower_mul_extended(split_spirv_resource_arrays(out)));
    Ok(lower_subgroups(lower_signs(words), single_lane)
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect())
}

/// RDNA's high-half multiplies (v_mul_hi_u32, v_mul_hi_i32, v_mad_u64_u32 and the like) become
/// OpUMulExtended / OpSMulExtended, which naga can't read and WGSL has no 64-bit integers for.
/// Each 32-bit one becomes the schoolbook product of 16-bit halves: the low word is the wrapping
/// product, the high word the top partial product plus the carries of the middle ones, and a
/// signed high word subtracts each operand where the other is negative. The struct both results
/// sit in is then built from the two words, so its users stay as they are.
fn lower_mul_extended(words: Vec<u32>) -> Vec<u32> {
    use std::collections::HashMap;
    let mut list: Vec<(usize, usize)> = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let count = ((words[i] >> 16) as usize).max(1);
        if i + count > words.len() {
            return words;
        }
        list.push((i, count));
        i += count;
    }
    let mut ints: HashMap<u32, bool> = HashMap::new(); // 32-bit integer type -> signed
    let mut structs: HashMap<u32, (u32, u32)> = HashMap::new(); // two-member struct -> members
    let mut uint_ty = 0u32;
    let mut uints: HashMap<u32, u32> = HashMap::new(); // value -> an unsigned constant holding it
    let mut found = false;
    for &(at, count) in &list {
        let inst = &words[at..at + count];
        match inst[0] & 0xffff {
            21 if count >= 4 && inst[2] == 32 => {
                ints.insert(inst[1], inst[3] != 0);
                if inst[3] == 0 && uint_ty == 0 {
                    uint_ty = inst[1];
                }
            }
            30 if count == 4 => {
                structs.insert(inst[1], (inst[2], inst[3]));
            }
            43 if count == 4 && inst[1] == uint_ty => {
                uints.entry(inst[3]).or_insert(inst[2]);
            }
            151 | 152 => found = true,
            _ => {}
        }
    }
    if !found || uint_ty == 0 {
        return words;
    }
    let mut bound = words[3];
    let mut added: Vec<(u32, u32)> = Vec::new();
    let mut constant = |value: u32, bound: &mut u32| -> u32 {
        *uints.entry(value).or_insert_with(|| {
            added.push((*bound, value));
            *bound += 1;
            *bound - 1
        })
    };
    let (c0, c16, c31, c_low) = (constant(0, &mut bound), constant(16, &mut bound), constant(31, &mut bound), constant(0xffff, &mut bound));
    let mut out: Vec<u32> = words[..5].to_vec();
    let mut declared = false;
    for &(at, count) in &list {
        let inst = &words[at..at + count];
        let op = inst[0] & 0xffff;
        if op == 54 && !declared {
            declared = true;
            for &(id, value) in &added {
                out.extend_from_slice(&[(4 << 16) | 43, uint_ty, id, value]);
            }
        }
        // Scalar 32-bit operands only (struct of two 32-bit integers).
        let member = structs.get(&inst.get(1).copied().unwrap_or(0)).filter(|(a, b)| a == b && ints.contains_key(a)).map(|m| m.0);
        match (op, member) {
            (151 | 152, Some(ty)) if count == 5 => {
                let (mut a, mut b) = (inst[3], inst[4]);
                if ty != uint_ty {
                    for x in [&mut a, &mut b] {
                        bound += 1;
                        out.extend_from_slice(&[(4 << 16) | 124, uint_ty, bound - 1, *x]);
                        *x = bound - 1;
                    }
                }
                let mut emit = |out: &mut Vec<u32>, opcode: u32, a: u32, b: u32| -> u32 {
                    bound += 1;
                    out.extend_from_slice(&[(5 << 16) | opcode, uint_ty, bound - 1, a, b]);
                    bound - 1
                };
                let (and, shr, mul, add, sub) = (199, 194, 132, 128, 130);
                let a0 = emit(&mut out, and, a, c_low);
                let a1 = emit(&mut out, shr, a, c16);
                let b0 = emit(&mut out, and, b, c_low);
                let b1 = emit(&mut out, shr, b, c16);
                let p00 = emit(&mut out, mul, a0, b0);
                let p01 = emit(&mut out, mul, a0, b1);
                let p10 = emit(&mut out, mul, a1, b0);
                let p11 = emit(&mut out, mul, a1, b1);
                let t0 = emit(&mut out, shr, p00, c16);
                let t1 = emit(&mut out, and, p01, c_low);
                let t2 = emit(&mut out, and, p10, c_low);
                let m0 = emit(&mut out, add, t0, t1);
                let mid = emit(&mut out, add, m0, t2);
                let lo = emit(&mut out, mul, a, b);
                let h0 = emit(&mut out, shr, p01, c16);
                let h1 = emit(&mut out, shr, p10, c16);
                let h2 = emit(&mut out, shr, mid, c16);
                let s0 = emit(&mut out, add, p11, h0);
                let s1 = emit(&mut out, add, s0, h1);
                let mut hi = emit(&mut out, add, s1, h2);
                if op == 152 {
                    // hi -= (a < 0 ? b : 0) + (b < 0 ? a : 0)
                    for (sign_of, other) in [(a, b), (b, a)] {
                        let negative = emit(&mut out, shr, sign_of, c31);
                        let mask = emit(&mut out, sub, c0, negative);
                        let correction = emit(&mut out, and, other, mask);
                        hi = emit(&mut out, sub, hi, correction);
                    }
                }
                let (mut lo, mut hi) = (lo, hi);
                if ty != uint_ty {
                    for x in [&mut lo, &mut hi] {
                        bound += 1;
                        out.extend_from_slice(&[(4 << 16) | 124, ty, bound - 1, *x]);
                        *x = bound - 1;
                    }
                }
                out.extend_from_slice(&[(5 << 16) | 80, inst[1], inst[2], lo, hi]);
            }
            _ => out.extend_from_slice(inst),
        }
    }
    out[3] = bound;
    out
}

/// WGSL has no isNan or isInf, so naga's WGSL back end refuses OpIsNan and OpIsInf, which KytyPS5
/// emits for the GPU's NaN-aware min/max, compares and class tests. On 32-bit floats (scalars or
/// vectors) each becomes a test of the bits, which also holds where the browser's shader compiler
/// assumes no NaNs (x != x may fold to false there): the magnitude bits are above an infinity's for
/// a NaN, equal to them for an infinity.
fn lower_float_class(words: Vec<u32>) -> Vec<u32> {
    use std::collections::HashMap;
    let mut list: Vec<(usize, usize)> = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let count = ((words[i] >> 16) as usize).max(1);
        if i + count > words.len() {
            return words;
        }
        list.push((i, count));
        i += count;
    }
    let mut f32_ty = 0u32;
    let mut uint_ty = 0u32;
    let mut vectors: HashMap<u32, (u32, u32)> = HashMap::new(); // vector type -> (component, count)
    let mut uvecs: HashMap<u32, u32> = HashMap::new(); // count -> vector of 32-bit unsigned
    let mut value_types: HashMap<u32, u32> = HashMap::new(); // result id -> its type
    let mut found = false;
    for &(at, count) in &list {
        let inst = &words[at..at + count];
        match inst[0] & 0xffff {
            21 if count >= 4 && inst[2] == 32 && inst[3] == 0 && uint_ty == 0 => uint_ty = inst[1],
            22 if count >= 3 && inst[2] == 32 && f32_ty == 0 => f32_ty = inst[1],
            23 if count >= 4 => {
                vectors.insert(inst[1], (inst[2], inst[3]));
            }
            156 | 157 => found = true,
            // Types, decorations, names, labels and the like have no result type; the rest of what
            // a shader computes has it in word 1 and the value's id in word 2. The first
            // instruction to name an id defines it, so instructions without a result (OpStore,
            // branches) can't overwrite a value's type.
            op if count >= 3 && !matches!(op, 0 | 2..=8 | 10 | 11 | 14..=17 | 19..=39 | 56 | 62 | 63 | 71..=75 | 246..=255 | 317 | 331 | 332 | 5632 | 5633) => {
                value_types.entry(inst[2]).or_insert(inst[1]);
            }
            _ => {}
        }
    }
    if !found || f32_ty == 0 {
        return words;
    }
    for (&ty, &(component, n)) in &vectors {
        if component == uint_ty && uint_ty != 0 {
            uvecs.entry(n).or_insert(ty);
        }
    }
    let mut bound = words[3];
    let mut next = || {
        bound += 1;
        bound - 1
    };
    // Declarations to add before the first function: the unsigned types, then the constants.
    let mut types: Vec<u32> = Vec::new();
    let mut consts: Vec<u32> = Vec::new();
    if uint_ty == 0 {
        uint_ty = next();
        types.extend_from_slice(&[(4 << 16) | 21, uint_ty, 32, 0]);
    }
    let (abs_mask, inf) = (next(), next());
    consts.extend_from_slice(&[(4 << 16) | 43, uint_ty, abs_mask, 0x7fff_ffff, (4 << 16) | 43, uint_ty, inf, 0x7f80_0000]);
    // The operand's unsigned type and constants by component count, made as they are needed.
    let mut by_count: HashMap<u32, (u32, u32, u32)> = HashMap::new();
    by_count.insert(1, (uint_ty, abs_mask, inf));
    let float_count = |ty: u32| -> Option<u32> {
        if ty == f32_ty {
            Some(1)
        } else {
            vectors.get(&ty).filter(|(c, _)| *c == f32_ty).map(|(_, n)| *n)
        }
    };
    let mut lowered: HashMap<usize, (u32, u32, u32)> = HashMap::new(); // instruction -> its count's set
    for &(at, count) in &list {
        let inst = &words[at..at + count];
        if matches!(inst[0] & 0xffff, 156 | 157) && count == 4 {
            if let Some(n) = value_types.get(&inst[3]).and_then(|&ty| float_count(ty)) {
                let set = *by_count.entry(n).or_insert_with(|| {
                    let uvec = *uvecs.entry(n).or_insert_with(|| {
                        let id = next();
                        types.extend_from_slice(&[(4 << 16) | 23, id, uint_ty, n]);
                        id
                    });
                    let (m, f) = (next(), next());
                    for (id, part) in [(m, abs_mask), (f, inf)] {
                        consts.push(((3 + n) << 16) | 44);
                        consts.extend_from_slice(&[uvec, id]);
                        consts.extend(std::iter::repeat(part).take(n as usize));
                    }
                    (uvec, m, f)
                });
                lowered.insert(at, set);
            }
        }
    }
    if lowered.is_empty() {
        return words;
    }
    let mut out: Vec<u32> = words[..5].to_vec();
    let mut declared = false;
    for &(at, count) in &list {
        let inst = &words[at..at + count];
        let op = inst[0] & 0xffff;
        if op == 54 && !declared {
            declared = true;
            out.extend_from_slice(&types);
            out.extend_from_slice(&consts);
        }
        match lowered.get(&at) {
            Some(&(uty, m, f)) => {
                let (bits, magnitude) = (next(), next());
                out.extend_from_slice(&[(4 << 16) | 124, uty, bits, inst[3]]); // OpBitcast
                out.extend_from_slice(&[(5 << 16) | 199, uty, magnitude, bits, m]); // OpBitwiseAnd
                // OpUGreaterThan for IsNan, OpIEqual for IsInf, into the original result.
                let compare = if op == 156 { 172 } else { 170 };
                out.extend_from_slice(&[(5 << 16) | compare, inst[1], inst[2], magnitude, f]);
            }
            None => out.extend_from_slice(inst),
        }
    }
    out[3] = bound;
    out
}

/// A SPIR-V integer instruction says itself whether it is signed, whatever its operands' types, and
/// KytyPS5 types nearly every integer as unsigned. naga goes by the types for shifts, bit fields,
/// conversions, and GLSL.std.450's integer functions, so an arithmetic shift of an unsigned value
/// would shift zeros in, SMin compare without the sign, and ConvertSToF turn -1 into 4294967295.0.
/// Such instructions get their operands cast to the sign they mean and their result cast back.
/// naga also reads unordered float comparisons, which hold when an operand is NaN, as the ordered
/// ones: each becomes the negation of the opposite ordered comparison.
fn lower_signs(words: Vec<u32>) -> Vec<u32> {
    use std::collections::HashMap;
    let mut list: Vec<(usize, usize)> = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let count = ((words[i] >> 16) as usize).max(1);
        if i + count > words.len() {
            return words;
        }
        list.push((i, count));
        i += count;
    }
    // 32-bit integer types and vectors of them: id -> (signed, component count), and back.
    let mut ints: HashMap<u32, (bool, u32)> = HashMap::new();
    let mut by_shape: HashMap<(bool, u32), u32> = HashMap::new();
    let mut floats: HashMap<u32, u32> = HashMap::new(); // 32-bit float type -> component count
    let mut glsl = 0u32;
    for &(at, count) in &list {
        let inst = &words[at..at + count];
        match inst[0] & 0xffff {
            // OpExtInstImport "GLSL.std.450"
            11 if count >= 3 && inst[2] == u32::from_le_bytes(*b"GLSL") => glsl = inst[1],
            21 if count >= 4 && inst[2] == 32 => {
                ints.insert(inst[1], (inst[3] != 0, 1));
                by_shape.entry((inst[3] != 0, 1)).or_insert(inst[1]);
            }
            22 if count >= 3 && inst[2] == 32 => {
                floats.insert(inst[1], 1);
            }
            23 if count >= 4 => {
                if let Some(&(signed, 1)) = ints.get(&inst[2]) {
                    ints.insert(inst[1], (signed, inst[3]));
                    by_shape.entry((signed, inst[3])).or_insert(inst[1]);
                } else if floats.get(&inst[2]) == Some(&1) {
                    floats.insert(inst[1], inst[3]);
                }
            }
            _ => {}
        }
    }
    // What an instruction means: whether it is signed and which words are integers of that sign.
    let meaning = |inst: &[u32]| -> Option<(bool, std::ops::Range<usize>)> {
        let count = inst.len();
        Some(match inst[0] & 0xffff {
            // SNegate, SDiv, SRem, SMod; UDiv, UMod
            126 if count == 4 => (true, 3..4),
            135 | 138 | 139 if count == 5 => (true, 3..5),
            134 | 137 if count == 5 => (false, 3..5),
            // ShiftRightLogical, ShiftRightArithmetic; BitFieldSExtract, BitFieldUExtract
            194 if count == 5 => (false, 3..4),
            195 if count == 5 => (true, 3..4),
            202 if count == 6 => (true, 3..4),
            203 if count == 6 => (false, 3..4),
            // GroupNonUniformSMin, SMax; UMin, UMax
            353 | 356 if count >= 6 => (true, 5..6),
            354 | 357 if count >= 6 => (false, 5..6),
            // ConvertFToU, ConvertFToS: only the result is an integer.
            109 if count == 4 => (false, 4..4),
            110 if count == 4 => (true, 4..4),
            12 if count > 5 && inst[3] == glsl => match inst[4] {
                // SAbs, SSign, SMin, SMax, SClamp, FindSMsb
                5 | 7 | 39 | 42 | 45 | 74 => (true, 5..count),
                // UMin, UMax, UClamp, FindUMsb
                38 | 41 | 44 | 75 => (false, 5..count),
                _ => return None,
            },
            _ => return None,
        })
    };
    let mut bound = words[3];
    let mut added: Vec<u32> = Vec::new(); // type declarations
    let mut body: Vec<u32> = Vec::new();
    let mut first_function = None;
    let cast = |out: &mut Vec<u32>, bound: &mut u32, ty: u32, value: u32| -> u32 {
        *bound += 1;
        out.extend_from_slice(&[(4 << 16) | 124, ty, *bound - 1, value]); // OpBitcast
        *bound - 1
    };
    for &(at, count) in &list {
        let inst = &words[at..at + count];
        let op = inst[0] & 0xffff;
        if op == 54 && first_function.is_none() {
            first_function = Some(body.len());
        }
        let mut shape = |signed: bool, n: u32, bound: &mut u32| -> u32 {
            let scalar = *by_shape.entry((signed, 1)).or_insert_with(|| {
                added.extend_from_slice(&[(4 << 16) | 21, *bound, 32, signed as u32]);
                *bound += 1;
                *bound - 1
            });
            if n == 1 {
                return scalar;
            }
            *by_shape.entry((signed, n)).or_insert_with(|| {
                added.extend_from_slice(&[(4 << 16) | 23, *bound, scalar, n]);
                *bound += 1;
                *bound - 1
            })
        };
        match op {
            // OpConvertSToF, OpConvertUToF
            111 | 112 if count == 4 && floats.contains_key(&inst[1]) => {
                let ty = shape(op == 111, floats[&inst[1]], &mut bound);
                let value = cast(&mut body, &mut bound, ty, inst[3]);
                body.extend_from_slice(&[inst[0], inst[1], inst[2], value]);
                continue;
            }
            // OpFUnordEqual, OpFOrdNotEqual: neither, or either, of less and greater.
            181 | 182 if count == 5 => {
                let (less, greater, either) = (bound, bound + 1, bound + 2);
                bound += 3;
                body.extend_from_slice(&[(5 << 16) | 184, inst[1], less, inst[3], inst[4]]);
                body.extend_from_slice(&[(5 << 16) | 186, inst[1], greater, inst[3], inst[4]]);
                if op == 182 {
                    body.extend_from_slice(&[(5 << 16) | 166, inst[1], inst[2], less, greater]);
                } else {
                    body.extend_from_slice(&[(5 << 16) | 166, inst[1], either, less, greater]);
                    body.extend_from_slice(&[(4 << 16) | 168, inst[1], inst[2], either]);
                }
                continue;
            }
            // OpFUnordLessThan, GreaterThan, LessThanEqual, GreaterThanEqual
            185 | 187 | 189 | 191 if count == 5 => {
                let opposite = match op {
                    185 => 190,
                    187 => 188,
                    189 => 186,
                    _ => 184,
                };
                body.extend_from_slice(&[(5 << 16) | opposite, inst[1], bound, inst[3], inst[4]]);
                body.extend_from_slice(&[(4 << 16) | 168, inst[1], inst[2], bound]); // OpLogicalNot
                bound += 1;
                continue;
            }
            _ => {}
        }
        match (meaning(inst), inst.get(1).and_then(|ty| ints.get(ty))) {
            (Some((signed, operands)), Some(&(typed, n))) if signed != typed => {
                let ty = shape(signed, n, &mut bound);
                let mut changed = inst.to_vec();
                for k in operands {
                    changed[k] = cast(&mut body, &mut bound, ty, inst[k]);
                }
                changed[1] = ty;
                changed[2] = bound;
                bound += 1;
                body.extend_from_slice(&changed);
                body.extend_from_slice(&[(4 << 16) | 124, inst[1], inst[2], changed[2]]);
            }
            _ => body.extend_from_slice(inst),
        }
    }
    let mut out: Vec<u32> = words[..5].to_vec();
    let at = first_function.unwrap_or(body.len());
    out.extend_from_slice(&body[..at]);
    out.extend_from_slice(&added);
    out.extend_from_slice(&body[at..]);
    out[3] = bound;
    out
}

/// KytyPS5 runs a guest wave as a host subgroup (OpGroupNonUniform*). naga reads most of those
/// instructions but not OpGroupNonUniformBallotBitExtract, which becomes plain bit arithmetic here.
/// WebGPU has subgroups only in compute and fragment shaders, only with the "subgroups" feature,
/// and at the GPU's own size. Where the page can't use them (vertex shaders, devices without the
/// feature, compute shaders whose wave doesn't match the device's subgroups), single_lane makes
/// each invocation a wave of one lane: a ballot holds lane 0 alone, votes, broadcasts, shuffles
/// and reductions give the lane's own value, the lane id is 0 and the subgroup size 1, and
/// subgroup-scope barriers go away (naga would turn them into workgroup barriers).
fn lower_subgroups(words: Vec<u32>, single_lane: bool) -> Vec<u32> {
    use std::collections::{HashMap, HashSet};
    let mut list: Vec<(usize, usize)> = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let count = ((words[i] >> 16) as usize).max(1);
        if i + count > words.len() {
            return words;
        }
        list.push((i, count));
        i += count;
    }
    let mut uint_ty = 0u32;
    let mut int32: HashSet<u32> = HashSet::new();
    let mut values: HashMap<u32, u32> = HashMap::new(); // 32-bit integer constant -> value
    let mut uints: HashMap<u32, u32> = HashMap::new(); // value -> an unsigned constant holding it
    let mut builtins: HashMap<u32, u32> = HashMap::new(); // subgroup built-in variable -> built-in
    let mut found = false;
    for &(at, count) in &list {
        let inst = &words[at..at + count];
        match inst[0] & 0xffff {
            21 if count >= 4 && inst[2] == 32 => {
                int32.insert(inst[1]);
                if inst[3] == 0 && uint_ty == 0 {
                    uint_ty = inst[1];
                }
            }
            43 if count == 4 && int32.contains(&inst[1]) => {
                values.insert(inst[2], inst[3]);
                if inst[1] == uint_ty {
                    uints.entry(inst[3]).or_insert(inst[2]);
                }
            }
            // OpDecorate BuiltIn SubgroupSize (36) or SubgroupLocalInvocationId (41)
            71 if count >= 4 && inst[2] == 11 && (inst[3] == 36 || inst[3] == 41) => {
                builtins.insert(inst[1], inst[3]);
            }
            333..=366 | 224 => found = true,
            _ => {}
        }
    }
    if uint_ty == 0 || (!found && builtins.is_empty()) {
        return words;
    }
    let mut bound = words[3];
    let mut added: Vec<(u32, u32)> = Vec::new();
    let mut constant = |value: u32, bound: &mut u32| -> u32 {
        *uints.entry(value).or_insert_with(|| {
            added.push((*bound, value));
            *bound += 1;
            *bound - 1
        })
    };
    let (c0, c1, c5, c31) = (constant(0, &mut bound), constant(1, &mut bound), constant(5, &mut bound), constant(31, &mut bound));
    let removed: HashSet<u32> = if single_lane { builtins.keys().copied().collect() } else { HashSet::new() };
    let mut out: Vec<u32> = words[..5].to_vec();
    let mut declared = false;
    for &(at, count) in &list {
        let inst = &words[at..at + count];
        let op = inst[0] & 0xffff;
        if op == 54 && !declared {
            declared = true;
            for &(id, value) in &added {
                out.extend_from_slice(&[(4 << 16) | 43, uint_ty, id, value]);
            }
        }
        let mut fresh = || {
            bound += 1;
            bound - 1
        };
        match op {
            // OpCapability GroupNonUniform .. GroupNonUniformQuad
            17 if single_lane && count == 2 && (61..=68).contains(&inst[1]) => {}
            // OpEntryPoint: the removed built-ins leave the interface (after the name's words).
            15 if !removed.is_empty() && count > 3 => {
                let name_end = (3..count).find(|&k| inst[k].to_le_bytes().contains(&0)).unwrap_or(count - 1);
                let mut entry: Vec<u32> = inst[..=name_end].to_vec();
                entry.extend(inst[name_end + 1..].iter().filter(|id| !removed.contains(id)));
                entry[0] = ((entry.len() as u32) << 16) | 15;
                out.extend_from_slice(&entry);
            }
            // OpName, OpDecorate and OpVariable of a removed built-in
            5 | 71 if count >= 2 && removed.contains(&inst[1]) => {}
            59 if count >= 3 && removed.contains(&inst[2]) => {}
            // OpLoad of a removed built-in: the lane id is 0, the subgroup size 1.
            61 if count >= 4 && removed.contains(&inst[3]) => {
                let value = if builtins[&inst[3]] == 36 { c1 } else { c0 };
                out.extend_from_slice(&[(4 << 16) | 83, inst[1], inst[2], value]);
            }
            // OpControlBarrier with subgroup execution scope (3)
            224 if count == 4 && values.get(&inst[1]) == Some(&3) => {}
            // OpGroupNonUniformBallotBitExtract: (ballot[index >> 5] >> (index & 31)) & 1 != 0
            341 if count == 6 => {
                let (word_index, word, bit, shifted, masked) = (fresh(), fresh(), fresh(), fresh(), fresh());
                out.extend_from_slice(&[(5 << 16) | 194, uint_ty, word_index, inst[5], c5]);
                out.extend_from_slice(&[(5 << 16) | 77, uint_ty, word, inst[4], word_index]);
                out.extend_from_slice(&[(5 << 16) | 199, uint_ty, bit, inst[5], c31]);
                out.extend_from_slice(&[(5 << 16) | 194, uint_ty, shifted, word, bit]);
                out.extend_from_slice(&[(5 << 16) | 199, uint_ty, masked, shifted, c1]);
                out.extend_from_slice(&[(5 << 16) | 171, inst[1], inst[2], masked, c0]);
            }
            // OpGroupNonUniformBallot: (predicate ? 1 : 0, 0, 0, 0)
            339 if single_lane && count == 5 => {
                let lane = fresh();
                out.extend_from_slice(&[(6 << 16) | 169, uint_ty, lane, inst[4], c1, c0]);
                out.extend_from_slice(&[(7 << 16) | 80, inst[1], inst[2], lane, c0, c0, c0]);
            }
            // All, Any, Broadcast, BroadcastFirst, Shuffle(Xor, Up, Down), QuadBroadcast, QuadSwap:
            // the lane's own value.
            334 | 335 | 337 | 338 | 345..=348 | 365 | 366 if single_lane && count >= 5 => {
                out.extend_from_slice(&[(4 << 16) | 83, inst[1], inst[2], inst[4]]);
            }
            // Arithmetic, bitwise and logical reductions and inclusive scans of one lane
            349..=364 if single_lane && count >= 6 && inst[4] <= 1 => {
                out.extend_from_slice(&[(4 << 16) | 83, inst[1], inst[2], inst[5]]);
            }
            _ => out.extend_from_slice(inst),
        }
    }
    out[3] = bound;
    out
}

/// Bindings of the variables split_spirv_resource_arrays makes: SYNTHETIC | binding << 16 | element.
const SYNTHETIC: u32 = 0x8000_0000;

/// naga reads image loads, stores and size queries only from image variables, not from elements
/// of arrays of images (only its sampling path follows those), and KytyPS5 declares each kind of
/// resource as one array. So each UniformConstant array of images, samplers or sampled images
/// whose elements are all picked by constant indices becomes one variable per element used, bound
/// at SYNTHETIC | binding << 16 | element (split_resource_arrays maps these back), and each
/// OpAccessChain into it an OpCopyObject of that element's variable.
fn split_spirv_resource_arrays(words: Vec<u32>) -> Vec<u32> {
    use std::collections::{BTreeMap, HashMap, HashSet};
    let instructions = |words: &[u32]| -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut i = 5;
        while i < words.len() {
            let count = (words[i] >> 16) as usize;
            out.push((i, count));
            i += count.max(1);
        }
        out
    };
    let list = instructions(&words);
    let mut resources: HashSet<u32> = HashSet::new();
    let mut arrays: HashMap<u32, u32> = HashMap::new(); // array type -> element type
    let mut pointers: HashMap<u32, (u32, u32)> = HashMap::new(); // pointer type -> (storage class, pointee)
    let mut variables: HashMap<u32, u32> = HashMap::new(); // global variable -> pointer type
    let mut sets: HashMap<u32, u32> = HashMap::new();
    let mut binds: HashMap<u32, u32> = HashMap::new();
    let mut constants: HashMap<u32, u32> = HashMap::new();
    let mut uses: HashMap<u32, Vec<(u32, u32)>> = HashMap::new(); // variable -> (result type, element)
    let mut dynamic: HashSet<u32> = HashSet::new();
    let mut in_function = false;
    for &(at, count) in &list {
        let inst = &words[at..at + count];
        match inst[0] & 0xffff {
            25 | 26 | 27 if count >= 2 => {
                resources.insert(inst[1]);
            }
            28 | 29 if count >= 3 => {
                arrays.insert(inst[1], inst[2]);
            }
            32 if count >= 4 => {
                pointers.insert(inst[1], (inst[2], inst[3]));
            }
            59 if !in_function && count >= 4 => {
                variables.insert(inst[2], inst[1]);
            }
            71 if count >= 4 && inst[2] == 34 => {
                sets.insert(inst[1], inst[3]);
            }
            71 if count >= 4 && inst[2] == 33 => {
                binds.insert(inst[1], inst[3]);
            }
            43 if count >= 4 => {
                constants.insert(inst[2], inst[3]);
            }
            54 => in_function = true,
            56 => in_function = false,
            65 | 66 if count >= 4 && variables.contains_key(&inst[3]) => match constants.get(inst.get(4).unwrap_or(&0)) {
                Some(&element) if count == 5 => uses.entry(inst[3]).or_default().push((inst[1], element)),
                _ => {
                    dynamic.insert(inst[3]);
                }
            },
            _ => {}
        }
    }
    let mut bound = words[3];
    // (variable, element) -> (new variable, pointer type)
    let mut split: BTreeMap<(u32, u32), (u32, u32)> = BTreeMap::new();
    let mut by_variable: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut candidates: Vec<_> = uses.keys().copied().collect();
    candidates.sort();
    for var in candidates {
        let Some(&(class, pointee)) = variables.get(&var).and_then(|p| pointers.get(p)) else { continue };
        let resource_array = arrays.get(&pointee).map_or(false, |e| resources.contains(e));
        if class != 0 || !resource_array || dynamic.contains(&var) || !sets.contains_key(&var) {
            continue;
        }
        let Some(&binding) = binds.get(&var) else { continue };
        if binding >= 0x8000 {
            continue;
        }
        for &(pointer, element) in &uses[&var] {
            if element >= 0x10000 || split.contains_key(&(var, element)) {
                continue;
            }
            split.insert((var, element), (bound, pointer));
            by_variable.entry(var).or_default().push(bound);
            bound += 1;
        }
    }
    if split.is_empty() {
        return words;
    }
    let mut out: Vec<u32> = words[..5].to_vec();
    out[3] = bound;
    let (mut decorated, mut declared) = (false, false);
    for &(at, count) in &list {
        let inst = &words[at..at + count];
        let op = inst[0] & 0xffff;
        if op == 71 && !decorated {
            decorated = true;
            for (&(var, element), &(new, _)) in &split {
                out.extend_from_slice(&[(4 << 16) | 71, new, 34, sets[&var]]);
                out.extend_from_slice(&[(4 << 16) | 71, new, 33, SYNTHETIC | (binds[&var] << 16) | element]);
            }
        }
        if op == 54 && !declared {
            declared = true;
            for &(new, pointer) in split.values() {
                out.extend_from_slice(&[(4 << 16) | 59, pointer, new, 0]);
            }
        }
        match op {
            // OpEntryPoint: the new variables join the interface wherever their array is listed.
            15 => {
                let mut entry = inst.to_vec();
                for (var, news) in &by_variable {
                    if inst[3..].contains(var) {
                        entry.extend_from_slice(news);
                    }
                }
                entry[0] = ((entry.len() as u32) << 16) | 15;
                out.extend_from_slice(&entry);
            }
            // naga follows OpCopyObject of a pointer to an image or sampler (OpLoad of it is then
            // the variable itself); it can't follow an access chain without indices to one.
            65 | 66 if count == 5 && split.contains_key(&(inst[3], *constants.get(&inst[4]).unwrap_or(&u32::MAX))) => {
                let (new, _) = split[&(inst[3], constants[&inst[4]])];
                out.extend_from_slice(&[(4 << 16) | 83, inst[1], inst[2], new]);
            }
            _ => out.extend_from_slice(inst),
        }
    }
    out
}

/// WebGPU has no arrays of buffers, textures or samplers. KytyPS5 declares each resource kind as
/// one array binding, so every array element becomes its own binding, and all bindings are
/// renumbered densely per group. Indices into those arrays must be constant (or the array has one
/// element). New bindings start at binding_base, so stages of one pipeline can use separate
/// ranges of one group. Returns lines "group binding element new_binding" for the page's bind groups.
fn split_resource_arrays(
    module: &mut naga::Module,
    binding_base: u32,
    formats: &std::collections::HashMap<(u32, u32), naga::StorageFormat>,
) -> Result<Vec<String>, String> {
    use naga::{Expression, Handle, TypeInner};
    use std::collections::{BTreeMap, HashMap};

    // Original globals with bindings, sorted by (group, binding).
    let mut bound: Vec<(u32, u32, Handle<naga::GlobalVariable>)> = module
        .global_variables
        .iter()
        .filter_map(|(h, g)| g.binding.as_ref().map(|b| (b.group, b.binding, h)))
        .collect();
    bound.sort();
    let mut next: BTreeMap<u32, u32> = BTreeMap::new();
    let mut map = Vec::new();
    // old global -> new globals per element (only for split arrays)
    let mut split: HashMap<Handle<naga::GlobalVariable>, Vec<Handle<naga::GlobalVariable>>> = HashMap::new();
    // Each resulting global's original (binding, element).
    let mut origins: HashMap<Handle<naga::GlobalVariable>, (u32, u32)> = HashMap::new();
    for (group, binding, handle) in bound {
        // A variable split_spirv_resource_arrays made for one array element.
        let (binding, first_element) =
            if binding & SYNTHETIC != 0 { ((binding >> 16) & 0x7fff, binding & 0xffff) } else { (binding, 0) };
        let var = module.global_variables[handle].clone();
        let array = match module.types[var.ty].inner {
            TypeInner::Array { base, size: naga::ArraySize::Constant(n), .. } => Some((base, n.get())),
            TypeInner::BindingArray { base, size: naga::ArraySize::Constant(n) } => Some((base, n.get())),
            _ => None,
        };
        let slot = next.entry(group).or_insert(binding_base);
        match array {
            Some((base, count)) if !matches!(var.space, naga::AddressSpace::Uniform)
                && !matches!(module.types[base].inner, TypeInner::Scalar(_) | TypeInner::Vector { .. }) => {
                let mut elements = Vec::new();
                for element in 0..count {
                    let mut new_var = var.clone();
                    new_var.ty = base;
                    new_var.name = var.name.as_ref().map(|n| format!("{n}_{element}"));
                    new_var.binding = Some(naga::ResourceBinding { group, binding: *slot });
                    map.push(format!("{group} {binding} {element} {}", *slot));
                    *slot += 1;
                    let new_handle = module.global_variables.append(new_var, Default::default());
                    origins.insert(new_handle, (binding, element));
                    elements.push(new_handle);
                }
                split.insert(handle, elements);
            }
            _ => {
                map.push(format!("{group} {binding} {first_element} {}", *slot));
                module.global_variables[handle].binding = Some(naga::ResourceBinding { group, binding: *slot });
                origins.insert(handle, (binding, first_element));
                *slot += 1;
            }
        }
    }
    if split.is_empty() {
        type_storage_images(module, &origins, formats)?;
        return Ok(map);
    }
    let constant_index = |exprs: &naga::Arena<Expression>, globals: &naga::Arena<Expression>,
                          constants: &naga::Arena<naga::Constant>, index: Handle<Expression>| -> Option<u32> {
        let literal = |e: &Expression| match *e {
            Expression::Literal(naga::Literal::U32(v)) => Some(v),
            Expression::Literal(naga::Literal::I32(v)) if v >= 0 => Some(v as u32),
            _ => None,
        };
        match exprs[index] {
            Expression::Constant(c) => literal(&globals[constants[c].init]),
            ref e => literal(e),
        }
    };
    let constants = module.constants.clone();
    let global_exprs = module.global_expressions.clone();
    let rewrite = |fun: &mut naga::Function| -> Result<(), String> {
        let handles: Vec<_> = fun.expressions.iter().map(|(h, _)| h).collect();
        // The GlobalVariable expression each split global's uses start from.
        for h in handles {
            let (base, element) = match fun.expressions[h] {
                Expression::AccessIndex { base, index } => (base, Some(index)),
                Expression::Access { base, index } => (base, constant_index(&fun.expressions, &global_exprs, &constants, index)),
                _ => continue,
            };
            let Expression::GlobalVariable(global) = fun.expressions[base] else { continue };
            let Some(elements) = split.get(&global) else { continue };
            let element = match element {
                Some(e) => e,
                None if elements.len() == 1 => 0,
                None => return Err(format!("{}: resource array indexed at run time",
                    module.global_variables[global].name.clone().unwrap_or_default())),
            };
            let Some(&new_global) = elements.get(element as usize) else {
                return Err("resource array index out of range".into());
            };
            fun.expressions[h] = Expression::GlobalVariable(new_global);
        }
        filter_emits(&mut fun.body, &fun.expressions);
        Ok(())
    };
    for (_, fun) in module.functions.iter_mut() {
        rewrite(fun)?;
    }
    for entry in module.entry_points.iter_mut() {
        rewrite(&mut entry.function)?;
    }
    type_storage_images(module, &origins, formats)?;
    // Drops the arrays (whose types WGSL can't express) and elements nothing uses.
    naga::compact::compact(module, naga::compact::KeepUnused::No);
    let live: std::collections::HashSet<(u32, u32)> = module
        .global_variables
        .iter()
        .filter_map(|(_, g)| g.binding.as_ref().map(|b| (b.group, b.binding)))
        .collect();
    map.retain(|line| {
        let f: Vec<u32> = line.split(' ').filter_map(|x| x.parse().ok()).collect();
        live.contains(&(f[0], f[3]))
    });
    Ok(map)
}

/// WGSL storage textures name a texel format and an access; KytyPS5 declares storage images
/// without a format (see legalize). Each one takes the format the page binds at its original
/// (binding, element), as KytyPS5's StorageViewFormat picks it from the T#, and the access its
/// uses need: read for loads, write for stores, read_write for both. One the page gave no format
/// for (no T#) is r32float or r32uint, which WebGPU binds with any access. WebGPU has no image
/// atomics.
fn type_storage_images(
    module: &mut naga::Module,
    origins: &std::collections::HashMap<naga::Handle<naga::GlobalVariable>, (u32, u32)>,
    formats: &std::collections::HashMap<(u32, u32), naga::StorageFormat>,
) -> Result<(), String> {
    use naga::{Expression, ImageClass, StorageAccess, StorageFormat, TypeInner};
    use std::collections::HashMap;
    let mut used: HashMap<naga::Handle<naga::GlobalVariable>, StorageAccess> = HashMap::new();
    fn walk(
        block: &naga::Block,
        exprs: &naga::Arena<Expression>,
        used: &mut HashMap<naga::Handle<naga::GlobalVariable>, StorageAccess>,
    ) {
        use naga::Statement;
        for stmt in block.iter() {
            let (image, access) = match *stmt {
                Statement::ImageStore { image, .. } => (image, StorageAccess::STORE),
                Statement::ImageAtomic { image, .. } => (image, StorageAccess::ATOMIC),
                Statement::Block(ref child) => {
                    walk(child, exprs, used);
                    continue;
                }
                Statement::If { ref accept, ref reject, .. } => {
                    walk(accept, exprs, used);
                    walk(reject, exprs, used);
                    continue;
                }
                Statement::Switch { ref cases, .. } => {
                    for case in cases {
                        walk(&case.body, exprs, used);
                    }
                    continue;
                }
                Statement::Loop { ref body, ref continuing, .. } => {
                    walk(body, exprs, used);
                    walk(continuing, exprs, used);
                    continue;
                }
                _ => continue,
            };
            if let Expression::GlobalVariable(g) = exprs[image] {
                *used.entry(g).or_insert(StorageAccess::empty()) |= access;
            }
        }
    }
    let functions = module.functions.iter().map(|(_, f)| f).chain(module.entry_points.iter().map(|e| &e.function));
    for fun in functions {
        for (_, expr) in fun.expressions.iter() {
            if let Expression::ImageLoad { image, .. } = *expr {
                if let Expression::GlobalVariable(g) = fun.expressions[image] {
                    *used.entry(g).or_insert(StorageAccess::empty()) |= StorageAccess::LOAD;
                }
            }
        }
        walk(&fun.body, &fun.expressions, &mut used);
    }
    let mut handles: Vec<_> = origins.iter().map(|(h, o)| (*h, *o)).collect();
    handles.sort_by_key(|(h, _)| h.index());
    for (handle, origin) in handles {
        let var = &module.global_variables[handle];
        let TypeInner::Image { dim, arrayed, class: ImageClass::Storage { format: stand_in, .. } } = module.types[var.ty].inner
        else {
            continue;
        };
        let access = used.get(&handle).copied().unwrap_or(StorageAccess::empty());
        if access.contains(StorageAccess::ATOMIC) {
            return Err(format!("{}: image atomics are not supported in WebGPU", var.name.clone().unwrap_or_default()));
        }
        let access = if access.is_empty() { StorageAccess::STORE } else { access };
        let format = formats.get(&origin).copied().unwrap_or(match stand_in {
            StorageFormat::Rgba32Uint => StorageFormat::R32Uint,
            StorageFormat::Rgba32Sint => StorageFormat::R32Sint,
            _ => StorageFormat::R32Float,
        });
        let ty = module.types.insert(
            naga::Type { name: None, inner: TypeInner::Image { dim, arrayed, class: ImageClass::Storage { format, access } } },
            Default::default(),
        );
        module.global_variables[handle].ty = ty;
    }
    Ok(())
}

/// Marks storage buffers no statement writes as read-only. KytyPS5's SPIR-V leaves them
/// writable, which WebGPU refuses in vertex shaders (and a read-only buffer counts against no
/// writable-storage limit elsewhere). A store through a function argument, whose buffer this
/// walk can't see, leaves every buffer as it was.
fn read_only_buffers(module: &mut naga::Module) {
    use naga::{AddressSpace, Expression, Handle, StorageAccess, Statement};
    use std::collections::HashSet;
    // The variable a pointer expression points into: Ok(Some(global)), Ok(None) for a local
    // one, Err(()) when it can't tell.
    fn root(exprs: &naga::Arena<Expression>, mut e: Handle<Expression>) -> Result<Option<Handle<naga::GlobalVariable>>, ()> {
        loop {
            match exprs[e] {
                Expression::Access { base, .. } | Expression::AccessIndex { base, .. } => e = base,
                Expression::GlobalVariable(g) => return Ok(Some(g)),
                Expression::LocalVariable(_) => return Ok(None),
                _ => return Err(()),
            }
        }
    }
    fn walk(block: &naga::Block, exprs: &naga::Arena<Expression>, written: &mut HashSet<Handle<naga::GlobalVariable>>) -> Result<(), ()> {
        for stmt in block.iter() {
            let pointers: Vec<Handle<Expression>> = match *stmt {
                Statement::Store { pointer, .. } | Statement::Atomic { pointer, .. } => vec![pointer],
                Statement::CooperativeStore { target, .. } => vec![target],
                Statement::Call { ref arguments, .. } => {
                    // A pointer handed to a function may be written there.
                    arguments.iter().copied().filter(|&a| matches!(exprs[a], Expression::Access { .. }
                        | Expression::AccessIndex { .. } | Expression::GlobalVariable(_) | Expression::FunctionArgument(_))).collect()
                }
                Statement::Block(ref child) => {
                    walk(child, exprs, written)?;
                    continue;
                }
                Statement::If { ref accept, ref reject, .. } => {
                    walk(accept, exprs, written)?;
                    walk(reject, exprs, written)?;
                    continue;
                }
                Statement::Switch { ref cases, .. } => {
                    for case in cases {
                        walk(&case.body, exprs, written)?;
                    }
                    continue;
                }
                Statement::Loop { ref body, ref continuing, .. } => {
                    walk(body, exprs, written)?;
                    walk(continuing, exprs, written)?;
                    continue;
                }
                _ => continue,
            };
            for pointer in pointers {
                if let Some(g) = root(exprs, pointer)? {
                    written.insert(g);
                }
            }
        }
        Ok(())
    }
    let mut written = HashSet::new();
    let functions = module.functions.iter().map(|(_, f)| f).chain(module.entry_points.iter().map(|e| &e.function));
    for fun in functions {
        if walk(&fun.body, &fun.expressions, &mut written).is_err() {
            return;
        }
    }
    for (handle, var) in module.global_variables.iter_mut() {
        if let AddressSpace::Storage { ref mut access } = var.space {
            if access.contains(StorageAccess::STORE) && !written.contains(&handle) {
                *access = StorageAccess::LOAD;
                var.ty = without_atomics(&mut module.types, var.ty);
            }
        }
    }
}

/// `ty` with plain scalars in place of its atomics. naga makes the elements of every buffer that
/// shares a type atomic when a shader updates one of those buffers atomically, but WGSL allows
/// atomics only in buffers the shader may write. Loads read either kind the same way.
fn without_atomics(types: &mut naga::UniqueArena<naga::Type>, ty: naga::Handle<naga::Type>) -> naga::Handle<naga::Type> {
    use naga::TypeInner;
    let naga::Type { name, inner } = types[ty].clone();
    let inner = match inner {
        TypeInner::Atomic(scalar) => TypeInner::Scalar(scalar),
        TypeInner::Array { base, size, stride } => {
            let plain = without_atomics(types, base);
            if plain == base {
                return ty;
            }
            TypeInner::Array { base: plain, size, stride }
        }
        TypeInner::Struct { mut members, span } => {
            let mut changed = false;
            for member in &mut members {
                let plain = without_atomics(types, member.ty);
                changed |= plain != member.ty;
                member.ty = plain;
            }
            if !changed {
                return ty;
            }
            TypeInner::Struct { members, span }
        }
        _ => return ty,
    };
    types.insert(naga::Type { name, inner }, Default::default())
}

/// WebGPU texture format names -> naga storage formats.
fn storage_format(name: &str) -> Option<naga::StorageFormat> {
    use naga::StorageFormat as F;
    Some(match name {
        "r8unorm" => F::R8Unorm,
        "r8snorm" => F::R8Snorm,
        "r8uint" => F::R8Uint,
        "r8sint" => F::R8Sint,
        "r16uint" => F::R16Uint,
        "r16sint" => F::R16Sint,
        "r16float" => F::R16Float,
        "r16unorm" => F::R16Unorm,
        "r16snorm" => F::R16Snorm,
        "rg8unorm" => F::Rg8Unorm,
        "rg8snorm" => F::Rg8Snorm,
        "rg8uint" => F::Rg8Uint,
        "rg8sint" => F::Rg8Sint,
        "r32uint" => F::R32Uint,
        "r32sint" => F::R32Sint,
        "r32float" => F::R32Float,
        "rg16uint" => F::Rg16Uint,
        "rg16sint" => F::Rg16Sint,
        "rg16float" => F::Rg16Float,
        "rg16unorm" => F::Rg16Unorm,
        "rg16snorm" => F::Rg16Snorm,
        "rgba8unorm" => F::Rgba8Unorm,
        "rgba8snorm" => F::Rgba8Snorm,
        "rgba8uint" => F::Rgba8Uint,
        "rgba8sint" => F::Rgba8Sint,
        "bgra8unorm" => F::Bgra8Unorm,
        "rgb10a2uint" => F::Rgb10a2Uint,
        "rgb10a2unorm" => F::Rgb10a2Unorm,
        "rg11b10ufloat" => F::Rg11b10Ufloat,
        "rg32uint" => F::Rg32Uint,
        "rg32sint" => F::Rg32Sint,
        "rg32float" => F::Rg32Float,
        "rgba16uint" => F::Rgba16Uint,
        "rgba16sint" => F::Rgba16Sint,
        "rgba16float" => F::Rgba16Float,
        "rgba16unorm" => F::Rgba16Unorm,
        "rgba16snorm" => F::Rgba16Snorm,
        "rgba32uint" => F::Rgba32Uint,
        "rgba32sint" => F::Rgba32Sint,
        "rgba32float" => F::Rgba32Float,
        _ => return None,
    })
}

/// "binding element format;..." -> formats by (binding, element).
fn parse_formats(text: &str) -> Result<std::collections::HashMap<(u32, u32), naga::StorageFormat>, String> {
    let mut out = std::collections::HashMap::new();
    for entry in text.split(';').filter(|e| !e.trim().is_empty()) {
        let f: Vec<&str> = entry.split_whitespace().collect();
        let (Some(b), Some(e), Some(name)) = (f.first(), f.get(1), f.get(2)) else {
            return Err(format!("bad storage format entry '{entry}'"));
        };
        let binding = b.parse().map_err(|_| format!("bad storage format entry '{entry}'"))?;
        let element = e.parse().map_err(|_| format!("bad storage format entry '{entry}'"))?;
        let format = storage_format(name).ok_or_else(|| format!("{name} is not a storage texture format"))?;
        out.insert((binding, element), format);
    }
    Ok(out)
}

/// Emit statements may not cover expressions that need no emitting (such as GlobalVariable),
/// which the rewrite above creates in place of Access expressions.
fn filter_emits(block: &mut naga::Block, expressions: &naga::Arena<naga::Expression>) {
    use naga::Statement;
    let original = std::mem::replace(block, naga::Block::with_capacity(block.len()));
    for (stmt, span) in original.span_into_iter() {
        match stmt {
            Statement::Emit(range) => {
                let mut current: Option<(naga::Handle<naga::Expression>, naga::Handle<naga::Expression>)> = None;
                for h in range {
                    if expressions[h].needs_pre_emit() {
                        if let Some((first, last)) = current.take() {
                            block.push(Statement::Emit(naga::Range::new_from_bounds(first, last)), span);
                        }
                    } else if let Some((_, ref mut last)) = current {
                        *last = h;
                    } else {
                        current = Some((h, h));
                    }
                }
                if let Some((first, last)) = current {
                    block.push(Statement::Emit(naga::Range::new_from_bounds(first, last)), span);
                }
            }
            Statement::Block(mut child) => {
                filter_emits(&mut child, expressions);
                block.push(Statement::Block(child), span);
            }
            Statement::If { condition, mut accept, mut reject } => {
                filter_emits(&mut accept, expressions);
                filter_emits(&mut reject, expressions);
                block.push(Statement::If { condition, accept, reject }, span);
            }
            Statement::Switch { selector, mut cases } => {
                for case in &mut cases {
                    filter_emits(&mut case.body, expressions);
                }
                block.push(Statement::Switch { selector, cases }, span);
            }
            Statement::Loop { mut body, mut continuing, break_if } => {
                filter_emits(&mut body, expressions);
                filter_emits(&mut continuing, expressions);
                block.push(Statement::Loop { body, continuing, break_if }, span);
            }
            stmt => block.push(stmt, span),
        }
    }
}

/// flags: bit 0, single-lane waves (see lower_subgroups).
fn run(spirv: &[u8], binding_base: u32, formats: &str, flags: u32) -> Result<String, String> {
    let formats = parse_formats(formats)?;
    let spirv = legalize(spirv, flags & 1 != 0)?;
    let spirv = spirv.as_slice();
    let options = naga::front::spv::Options {
        adjust_coordinate_space: false,
        strict_capabilities: false,
        block_ctx_dump_prefix: None,
    };
    let mut module = naga::front::spv::parse_u8_slice(spirv, &options).map_err(|e| format!("SPIR-V: {e:?}"))?;
    let bindings = split_resource_arrays(&mut module, binding_base, &formats)?;
    read_only_buffers(&mut module);
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .map_err(|e| format!("validation: {e:?}"))?;
    let wgsl = naga::back::wgsl::write_string(&module, &info, naga::back::wgsl::WriterFlags::empty())
        .map_err(|e| format!("WGSL: {e:?}"))?;
    // naga writes a ballot of every lane without its predicate, which WGSL requires, and leaves
    // out the directive that subgroup functions and built-ins need.
    let wgsl = wgsl.replace("subgroupBallot()", "subgroupBallot(true)");
    let enable = if wgsl.contains("subgroup") || wgsl.contains("quadSwap") || wgsl.contains("quadBroadcast") {
        "enable subgroups;\n"
    } else {
        ""
    };
    // The binding map leads the text as one comment line: "group binding element new;..."
    Ok(format!("// kyty-bindings: {}\n{enable}{wgsl}", bindings.join(";")))
}

#[no_mangle]
pub extern "C" fn translate(ptr: *const u8, len: usize) -> u32 {
    translate_at(ptr, len, 0)
}

#[no_mangle]
pub extern "C" fn translate_at(ptr: *const u8, len: usize, binding_base: u32) -> u32 {
    translate_with(ptr, len, binding_base, std::ptr::null(), 0)
}

/// As translate_at, with the storage images' formats as UTF-8 text at formats_ptr:
/// "binding element format;..." (original SPIR-V bindings, WebGPU format names).
#[no_mangle]
pub extern "C" fn translate_with(ptr: *const u8, len: usize, binding_base: u32, formats_ptr: *const u8, formats_len: usize) -> u32 {
    translate_opts(ptr, len, binding_base, formats_ptr, formats_len, 0)
}

/// As translate_with, with flags: bit 0 makes each invocation a wave of one lane, for shaders
/// that can't use WebGPU subgroups (see lower_subgroups).
#[no_mangle]
pub extern "C" fn translate_opts(ptr: *const u8, len: usize, binding_base: u32, formats_ptr: *const u8, formats_len: usize, flags: u32) -> u32 {
    let spirv = unsafe { std::slice::from_raw_parts(ptr, len) };
    let formats = if formats_len == 0 {
        String::new()
    } else {
        String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(formats_ptr, formats_len) }).into_owned()
    };
    let (ok, text) = match run(spirv, binding_base, &formats, flags) {
        Ok(w) => (1, w),
        Err(e) => (0, e),
    };
    unsafe {
        RESULT = text.into_bytes();
    }
    ok
}

#[no_mangle]
pub extern "C" fn result_ptr() -> *const u8 {
    unsafe { (*std::ptr::addr_of!(RESULT)).as_ptr() }
}

#[no_mangle]
pub extern "C" fn result_len() -> usize {
    unsafe { (*std::ptr::addr_of!(RESULT)).len() }
}
