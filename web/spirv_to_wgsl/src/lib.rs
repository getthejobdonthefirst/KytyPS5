//! SPIR-V to WGSL for the KytyPS5 web build.
//!
//! KytyPS5's shader recompiler turns PS5 shaders into SPIR-V; browsers only accept WGSL, so this
//! small wasm module runs naga's SPIR-V front end, validator and WGSL back end. The interface is
//! plain exports over linear memory, so no bindings generator is needed:
//!
//!   ptr = alloc(len); write SPIR-V bytes at ptr; ok = translate(ptr, len)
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
fn legalize(spirv: &[u8]) -> Result<Vec<u8>, String> {
    if spirv.len() % 4 != 0 || spirv.len() < 20 {
        return Err("SPIR-V: bad length".into());
    }
    let words: Vec<u32> = spirv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let mut out: Vec<u32> = words[..5].to_vec();
    let mut i = 5;
    while i < words.len() {
        let count = (words[i] >> 16) as usize;
        let op = words[i] & 0xffff;
        if count == 0 || i + count > words.len() {
            return Err("SPIR-V: truncated instruction".into());
        }
        let inst = &words[i..i + count];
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
            _ => false,
        };
        if !drop {
            out.extend_from_slice(inst);
        }
        i += count;
    }
    Ok(out.iter().flat_map(|w| w.to_le_bytes()).collect())
}

fn run(spirv: &[u8]) -> Result<String, String> {
    let spirv = legalize(spirv)?;
    let spirv = spirv.as_slice();
    let options = naga::front::spv::Options {
        adjust_coordinate_space: false,
        strict_capabilities: false,
        block_ctx_dump_prefix: None,
    };
    let module = naga::front::spv::parse_u8_slice(spirv, &options).map_err(|e| format!("SPIR-V: {e:?}"))?;
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .map_err(|e| format!("validation: {e:?}"))?;
    naga::back::wgsl::write_string(&module, &info, naga::back::wgsl::WriterFlags::empty())
        .map_err(|e| format!("WGSL: {e:?}"))
}

#[no_mangle]
pub extern "C" fn translate(ptr: *const u8, len: usize) -> u32 {
    let spirv = unsafe { std::slice::from_raw_parts(ptr, len) };
    let (ok, text) = match run(spirv) {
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
