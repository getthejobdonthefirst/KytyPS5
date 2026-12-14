//! SPIR-V to WGSL for the KytyPS5 web build.
//!
//! KytyPS5's shader recompiler turns PS5 shaders into SPIR-V; browsers only accept WGSL, so this
//! small wasm module runs naga's SPIR-V front end, validator and WGSL back end. The interface is
//! plain exports over linear memory, so no bindings generator is needed:
//!
//!   ptr = alloc(len); write SPIR-V bytes at ptr; ok = translate_at(ptr, len, binding_base)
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

/// WebGPU has no arrays of buffers, textures or samplers. KytyPS5 declares each resource kind as
/// one array binding, so every array element becomes its own binding, and all bindings are
/// renumbered densely per group. Indices into those arrays must be constant (or the array has one
/// element). New bindings start at binding_base, so stages of one pipeline can use separate
/// ranges of one group. Returns lines "group binding element new_binding" for the page's bind groups.
fn split_resource_arrays(module: &mut naga::Module, binding_base: u32) -> Result<Vec<String>, String> {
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
    for (group, binding, handle) in bound {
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
                    elements.push(module.global_variables.append(new_var, Default::default()));
                }
                split.insert(handle, elements);
            }
            _ => {
                map.push(format!("{group} {binding} 0 {}", *slot));
                module.global_variables[handle].binding = Some(naga::ResourceBinding { group, binding: *slot });
                *slot += 1;
            }
        }
    }
    if split.is_empty() {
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

fn run(spirv: &[u8], binding_base: u32) -> Result<String, String> {
    let spirv = legalize(spirv)?;
    let spirv = spirv.as_slice();
    let options = naga::front::spv::Options {
        adjust_coordinate_space: false,
        strict_capabilities: false,
        block_ctx_dump_prefix: None,
    };
    let mut module = naga::front::spv::parse_u8_slice(spirv, &options).map_err(|e| format!("SPIR-V: {e:?}"))?;
    let bindings = split_resource_arrays(&mut module, binding_base)?;
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .map_err(|e| format!("validation: {e:?}"))?;
    let wgsl = naga::back::wgsl::write_string(&module, &info, naga::back::wgsl::WriterFlags::empty())
        .map_err(|e| format!("WGSL: {e:?}"))?;
    // The binding map leads the text as one comment line: "group binding element new;..."
    Ok(format!("// kyty-bindings: {}\n{wgsl}", bindings.join(";")))
}

#[no_mangle]
pub extern "C" fn translate(ptr: *const u8, len: usize) -> u32 {
    translate_at(ptr, len, 0)
}

#[no_mangle]
pub extern "C" fn translate_at(ptr: *const u8, len: usize, binding_base: u32) -> u32 {
    let spirv = unsafe { std::slice::from_raw_parts(ptr, len) };
    let (ok, text) = match run(spirv, binding_base) {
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
