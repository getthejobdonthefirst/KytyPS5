#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInstructions.h"

namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter {
namespace {

uint32_t MeshArray(EmitterState& state, spv::StorageClass storage, uint32_t type, uint32_t count) {
	const auto array = state.builder.Type(spv::OpTypeArray, type, ConstantU32(state, count));
	return state.builder.DefineGlobalVariable(TypePointer(state, storage, array), storage);
}

uint32_t MeshElement(EmitterState& state, uint32_t variable, spv::StorageClass storage,
                     uint32_t type, uint32_t index) {
	const auto pointer = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain, TypePointer(state, storage, type), pointer,
	                          variable, index);
	return pointer;
}

uint32_t MeshLoad(EmitterState& state, uint32_t variable, spv::StorageClass storage, uint32_t type,
                  uint32_t index) {
	const auto pointer = MeshElement(state, variable, storage, type, index);
	const auto value   = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, type, value, pointer);
	return value;
}

uint32_t MeshOutputType(EmitterState& state, IR::StageOutputKind kind) {
	switch (kind) {
		case IR::StageOutputKind::Layer: return TypeU32(state);
		case IR::StageOutputKind::ClipDistance:
		case IR::StageOutputKind::CullDistance: return TypeF32(state);
		case IR::StageOutputKind::Position:
		case IR::StageOutputKind::Parameter: return TypeF32Vector(state, 4);
		default: EXIT("unsupported mesh output kind=%u\n", static_cast<uint32_t>(kind));
	}
}

uint32_t MeshPrimitiveType(EmitterState& state) {
	const auto size = state.input_info.vertex->mesh.output_primitive_size;
	return size == 1u ? TypeU32(state) : TypeU32Vector(state, size);
}

uint32_t MeshComputeElement(EmitterState& state, uint32_t buffer, uint32_t index) {
	const auto pointer = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain, TypeStorageBufferElementPointer(state), pointer,
	                          buffer, ConstantU32(state, 0), index);
	return pointer;
}

void MeshComputeStore(EmitterState& state, uint32_t index, uint32_t value) {
	state.builder.AddFunction(spv::OpStore, MeshComputeElement(state, state.mesh_compute_records, index),
	                          value);
}

// Profile::mesh_as_compute: after the guest program, each invocation stores the vertices and
// primitives it exported into its workgroup's record (MeshComputeLayout) instead of mesh outputs.
void EmitMeshComputeEntryPoint(EmitterState& state) {
	const auto& mesh   = state.input_info.vertex->mesh;
	const auto  layout = GetMeshComputeLayout(state.program.info.outputs, mesh.max_vertices,
	                                          mesh.max_primitives, mesh.output_primitive_id);
	state.builder.AddFunction(spv::OpFunction, TypeVoid(state), state.main_func,
	                          spv::FunctionControlMaskNone, TypeFunction(state));
	EmitLabel(state, state.builder.AllocateId());
	state.builder.AddFunction(spv::OpFunctionCall, TypeVoid(state), state.builder.AllocateId(),
	                          state.mesh_guest_func);
	EmitBarrier(state);
	const auto count = [&](uint32_t field, uint32_t limit) {
		const auto value = MeshLoad(state, state.mesh_allocation, spv::StorageClassWorkgroup,
		                            TypeU32(state), ConstantU32(state, field));
		return EmitGlsl<GLSLstd450UMin, IR::Type::U32>(state, value, ConstantU32(state, limit));
	};
	const auto vertices   = count(0, mesh.max_vertices);
	const auto primitives = count(1, mesh.max_primitives);
	// The record of this workgroup within its dispatch (EmitInputComponentU32 adds the dispatch's
	// first workgroup to WorkgroupId).
	const auto draw_word = [&](uint32_t index) {
		return MeshComputeLoad(state, state.mesh_compute_draw, ConstantU32(state, index));
	};
	const auto group = [&](uint32_t axis) {
		return EmitBinaryU32(state, spv::OpISub, EmitInputComponentU32(state, IR::StageInputKind::WorkgroupId, axis),
		                     draw_word(MeshComputeFirstGroupDword + axis));
	};
	const auto record =
	    EmitAddU32(state, group(0), EmitBinaryU32(state, spv::OpIMul, group(1), draw_word(MeshComputeGroupsDword)));
	const auto base = EmitBinaryU32(state, spv::OpIMul, record, ConstantU32(state, layout.record_dwords));
	const auto at   = [&](uint32_t offset, uint32_t index = 0) {
		const auto first = EmitAddU32(state, base, ConstantU32(state, offset));
		return index == 0 ? first : EmitAddU32(state, first, index);
	};
	const auto first = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpIEqual, TypeBool(state), first, EmitLocalInvocationIndex(state),
	                          ConstantU32(state, 0));
	EmitIfCondition(state, first, [&] {
		MeshComputeStore(state, at(0), vertices);
		MeshComputeStore(state, at(1), primitives);
	});
	for (uint32_t half = 0; half < state.lane_count; half++) {
		state.lane_half      = half;
		const auto index     = EmitLocalInvocationIndex(state);
		const auto is_vertex = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpULessThan, TypeBool(state), is_vertex, index, vertices);
		EmitIfCondition(state, is_vertex, [&] {
			const auto vertex = at(layout.vertices, EmitBinaryU32(state, spv::OpIMul, index,
			                                                      ConstantU32(state, layout.vertex_dwords)));
			for (size_t i = 0; i < layout.output_offsets.size() && i < state.outputs.size(); i++) {
				const auto& output = state.outputs[i];
				if (layout.output_offsets[i] == UINT32_MAX) {
					continue;
				}
				const auto type  = MeshOutputType(state, output.kind);
				const auto value = MeshLoad(state, output.mesh_data_variable, spv::StorageClassPrivate,
				                            type, ConstantU32(state, half));
				const bool vector = type != TypeF32(state);
				for (uint32_t component = 0; component < (vector ? 4u : 1u); component++) {
					auto scalar = value;
					if (vector) {
						scalar = state.builder.AllocateId();
						state.builder.AddFunction(spv::OpCompositeExtract, TypeF32(state), scalar, value,
						                          component);
					}
					const auto bits = state.builder.AllocateId();
					state.builder.AddFunction(spv::OpBitcast, TypeU32(state), bits, scalar);
					MeshComputeStore(state,
					                 EmitAddU32(state, vertex,
					                            ConstantU32(state, layout.output_offsets[i] + component)),
					                 bits);
				}
			}
		});
		const auto is_primitive = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpULessThan, TypeBool(state), is_primitive, index, primitives);
		EmitIfCondition(state, is_primitive, [&] {
			MeshComputeStore(state, at(layout.primitives, index),
			                 MeshLoad(state, state.mesh_primitive_data[0], spv::StorageClassPrivate,
			                          TypeU32(state), ConstantU32(state, half)));
			if (layout.primitive_ids != 0) {
				MeshComputeStore(state, at(layout.primitive_ids, index),
				                 MeshLoad(state, state.mesh_primitive_data[1], spv::StorageClassPrivate,
				                          TypeU32(state), ConstantU32(state, half)));
			}
		});
	}
	state.lane_half = 0;
	state.builder.AddFunction(spv::OpReturn);
	state.builder.AddFunction(spv::OpFunctionEnd);
}

} // namespace

uint32_t MeshComputeLoad(EmitterState& state, uint32_t buffer, uint32_t index) {
	const auto value = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, TypeU32(state), value, MeshComputeElement(state, buffer, index));
	return value;
}

void DefineMeshOutputs(EmitterState& state, uint32_t clip_distance_count,
                       uint32_t cull_distance_count) {
	const auto& mesh = state.input_info.vertex->mesh;
	if (state.profile.mesh_as_compute) {
		// No mesh outputs: the exports stay in the per-lane arrays until EmitMeshComputeEntryPoint
		// stores them.
		for (auto& output: state.outputs) {
			const bool shared = output.kind == IR::StageOutputKind::Layer;
			output.mesh_data_variable =
			    MeshArray(state, shared ? spv::StorageClassWorkgroup : spv::StorageClassPrivate,
			              MeshOutputType(state, output.kind), shared ? mesh.max_vertices : state.lane_count);
		}
		state.mesh_allocation = MeshArray(state, spv::StorageClassWorkgroup, TypeU32(state), 2);
		for (uint32_t component = 0; component < (mesh.output_primitive_id ? 2u : 1u); component++) {
			state.mesh_primitive_data[component] =
			    MeshArray(state, spv::StorageClassPrivate, TypeU32(state), state.lane_count);
		}
		return;
	}
	for (auto& output: state.outputs) {
		const auto type = MeshOutputType(state, output.kind);
		const bool clip = output.kind == IR::StageOutputKind::ClipDistance;
		const bool cull = output.kind == IR::StageOutputKind::CullDistance;
		auto& variable = clip ? state.clip_distance_variable
		                 : cull ? state.cull_distance_variable : output.variable_id;
		if (variable == 0) {
			const auto element_type = clip || cull
			                              ? state.builder.Type(spv::OpTypeArray, type,
			                                                   ConstantU32(state, clip ? clip_distance_count
			                                                                           : cull_distance_count))
			                              : type;
			variable = MeshArray(state, spv::StorageClassOutput, element_type,
			                     output.kind == IR::StageOutputKind::Layer ? mesh.max_primitives
			                                                             : mesh.max_vertices);
			state.interface_variables.push_back(variable);
			state.builder.AddName(variable, output.debug_name.c_str());
			if (output.kind == IR::StageOutputKind::Parameter) {
				state.builder.AddAnnotation(spv::OpDecorate, variable,
				                            spv::DecorationLocation, output.location);
			} else {
				const auto builtin = clip ? spv::BuiltInClipDistance
				                     : cull ? spv::BuiltInCullDistance
				                     : output.kind == IR::StageOutputKind::Layer ? spv::BuiltInLayer
				                                                                 : spv::BuiltInPosition;
				state.builder.AddAnnotation(spv::OpDecorate, variable, spv::DecorationBuiltIn, builtin);
			}
			if (output.kind == IR::StageOutputKind::Layer) {
				state.builder.AddAnnotation(spv::OpDecorate, variable, spv::DecorationPerPrimitiveEXT);
			}
		}
		output.variable_id = variable;
		// Only Layer is read by another invocation, through the primitive's provoking vertex.
		const bool shared = output.kind == IR::StageOutputKind::Layer;
		output.mesh_data_variable =
		    MeshArray(state, shared ? spv::StorageClassWorkgroup : spv::StorageClassPrivate, type,
		              shared ? mesh.max_vertices : state.lane_count);
	}
	state.mesh_allocation = MeshArray(state, spv::StorageClassWorkgroup, TypeU32(state), 2);
	state.mesh_primitive_data[0] =
	    MeshArray(state, spv::StorageClassPrivate, TypeU32(state), state.lane_count);
	state.mesh_primitives = MeshArray(state, spv::StorageClassOutput, MeshPrimitiveType(state),
	                                  mesh.max_primitives);
	const auto per_primitive = [&](uint32_t type, spv::BuiltIn builtin) {
		const auto variable = MeshArray(state, spv::StorageClassOutput, type, mesh.max_primitives);
		state.interface_variables.push_back(variable);
		state.builder.AddAnnotation(spv::OpDecorate, variable, spv::DecorationBuiltIn, builtin);
		state.builder.AddAnnotation(spv::OpDecorate, variable, spv::DecorationPerPrimitiveEXT);
		return variable;
	};
	state.mesh_cull = per_primitive(TypeBool(state), spv::BuiltInCullPrimitiveEXT);
	if (mesh.output_primitive_id) {
		state.mesh_primitive_data[1] =
		    MeshArray(state, spv::StorageClassPrivate, TypeU32(state), state.lane_count);
		state.mesh_primitive_id = per_primitive(TypeI32(state), spv::BuiltInPrimitiveId);
	}
	state.interface_variables.push_back(state.mesh_primitives);
	constexpr spv::BuiltIn indices[] = {spv::BuiltInPrimitivePointIndicesEXT,
	                                    spv::BuiltInPrimitiveLineIndicesEXT,
	                                    spv::BuiltInPrimitiveTriangleIndicesEXT};
	state.builder.AddAnnotation(spv::OpDecorate, state.mesh_primitives, spv::DecorationBuiltIn,
	                            indices[mesh.output_primitive_size - 1u]);
}

uint32_t MeshOutputPointer(EmitterState& state, IR::StageOutputKind kind, uint32_t index) {
	const auto output = std::ranges::find_if(state.outputs, [=](const OutputBinding& binding) {
		return binding.kind == kind && binding.index == index;
	});
	if (output == state.outputs.end()) {
		EXIT("mesh export has no output binding: kind=%u index=%u\n", static_cast<uint32_t>(kind),
		     index);
	}
	const bool shared = kind == IR::StageOutputKind::Layer;
	return MeshElement(
	    state, output->mesh_data_variable,
	    shared ? spv::StorageClassWorkgroup : spv::StorageClassPrivate, MeshOutputType(state, kind),
	    shared ? EmitLocalInvocationIndex(state) : ConstantU32(state, state.lane_half));
}

uint32_t MeshPrimitivePointer(EmitterState& state, uint32_t component) {
	return MeshElement(state, state.mesh_primitive_data[component], spv::StorageClassPrivate, TypeU32(state),
	                   ConstantU32(state, state.lane_half));
}

void EmitMeshAllocate(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state = ctx.state;
	const auto first = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpIEqual, TypeBool(state), first,
	                          EmitLocalInvocationIndex(state), ConstantU32(state, 0));
	EmitIfCondition(state, first, [&] {
		const auto allocation = ctx.Arg(inst, 0);
		for (uint32_t field = 0; field < 2; field++) {
			const auto value = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpBitFieldUExtract, TypeU32(state), value, allocation,
			                          ConstantU32(state, field * 12u),
			                          ConstantU32(state, field == 0 ? 10u : 11u));
			const auto pointer =
			    MeshElement(state, state.mesh_allocation, spv::StorageClassWorkgroup,
			                TypeU32(state), ConstantU32(state, field));
			state.builder.AddFunction(spv::OpStore, pointer, value);
		}
	});
}

void EmitMeshEntryPoint(EmitterState& state) {
	if (state.profile.mesh_as_compute) {
		EmitMeshComputeEntryPoint(state);
		return;
	}
	state.builder.AddFunction(spv::OpFunction, TypeVoid(state), state.main_func,
	                          spv::FunctionControlMaskNone, TypeFunction(state));
	EmitLabel(state, state.builder.AllocateId());
	state.builder.AddFunction(spv::OpFunctionCall, TypeVoid(state), state.builder.AllocateId(),
	                          state.mesh_guest_func);
	// All guest waves finish before the uniform Vulkan allocation and output stores.
	EmitBarrier(state);
	const auto vertices   = MeshLoad(state, state.mesh_allocation, spv::StorageClassWorkgroup,
	                                 TypeU32(state), ConstantU32(state, 0));
	const auto primitives = MeshLoad(state, state.mesh_allocation, spv::StorageClassWorkgroup,
	                                 TypeU32(state), ConstantU32(state, 1));
	state.builder.AddFunction(spv::OpSetMeshOutputsEXT, vertices,
	                          primitives); // OpSetMeshOutputsEXT
	for (uint32_t half = 0; half < state.lane_count; half++) {
		state.lane_half      = half;
		const auto index     = EmitLocalInvocationIndex(state);
		const auto is_vertex = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpULessThan, TypeBool(state), is_vertex, index, vertices);
		EmitIfCondition(state, is_vertex, [&] {
			for (const auto& output: state.outputs) {
				if (output.kind == IR::StageOutputKind::Layer) {
					continue;
				}
				const auto type  = MeshOutputType(state, output.kind);
				const auto value =
				    MeshLoad(state, output.mesh_data_variable, spv::StorageClassPrivate, type,
				             ConstantU32(state, half));
				uint32_t pointer;
				if (output.kind == IR::StageOutputKind::ClipDistance ||
				    output.kind == IR::StageOutputKind::CullDistance) {
					pointer = state.builder.AllocateId();
					state.builder.AddFunction(
					    spv::OpAccessChain, TypePointer(state, spv::StorageClassOutput, type), pointer,
					    output.variable_id, index, ConstantU32(state, output.index));
				} else {
					pointer = MeshElement(state, output.variable_id, spv::StorageClassOutput, type, index);
				}
				state.builder.AddFunction(spv::OpStore, pointer, value);
			}
		});
		const auto is_primitive = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpULessThan, TypeBool(state), is_primitive, index,
		                          primitives);
		EmitIfCondition(state, is_primitive, [&] {
			const auto packed = MeshLoad(state, state.mesh_primitive_data[0], spv::StorageClassPrivate,
			                             TypeU32(state), ConstantU32(state, half));
			const auto size = state.input_info.vertex->mesh.output_primitive_size;
			const auto type = MeshPrimitiveType(state);
			uint32_t   vertex[3] {};
			for (uint32_t component = 0; component < size; component++) {
				vertex[component] = state.builder.AllocateId();
				state.builder.AddFunction(
				    spv::OpBitFieldUExtract, TypeU32(state), vertex[component], packed,
				    ConstantU32(state, component * 10u), ConstantU32(state, 9));
			}
			auto primitive = vertex[0];
			if (size > 1u) {
				primitive = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpCompositeConstruct, type, primitive,
				                          std::span<const uint32_t>(vertex, size));
			}
			state.builder.AddFunction(
			    spv::OpStore,
			    MeshElement(state, state.mesh_primitives, spv::StorageClassOutput, type, index),
			    primitive);
			if (state.mesh_primitive_id) {
				const auto payload = MeshLoad(state, state.mesh_primitive_data[1], spv::StorageClassPrivate,
				                              TypeU32(state), ConstantU32(state, half));
				const auto id = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpBitcast, TypeI32(state), id, payload);
				state.builder.AddFunction(spv::OpStore,
				                          MeshElement(state, state.mesh_primitive_id, spv::StorageClassOutput,
				                                      TypeI32(state), index), id);
			}
			const auto null_bit =
			    EmitBinaryU32(state, spv::OpBitwiseAnd, packed, ConstantU32(state, 0x80000000u));
			const auto culled = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpINotEqual, TypeBool(state), culled, null_bit,
			                          ConstantU32(state, 0));
			state.builder.AddFunction(spv::OpStore,
			                          MeshElement(state, state.mesh_cull, spv::StorageClassOutput,
			                                      TypeBool(state), index),
			                          culled);
			for (const auto& output: state.outputs) {
				if (output.kind != IR::StageOutputKind::Layer) {
					continue;
				}
				const auto layer = MeshLoad(state, output.mesh_data_variable,
				                            spv::StorageClassWorkgroup, TypeU32(state),
				                            vertex[state.input_info.vertex->mesh.provoking_vertex]);
				const auto pointer = MeshElement(state, output.variable_id, spv::StorageClassOutput,
				                                 TypeU32(state), index);
				state.builder.AddFunction(spv::OpStore, pointer, layer);
			}
		});
	}
	state.lane_half = 0;
	state.builder.AddFunction(spv::OpReturn);
	state.builder.AddFunction(spv::OpFunctionEnd);
}

} // namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter

namespace Libs::Graphics::ShaderRecompiler::Spirv {

MeshComputeLayout GetMeshComputeLayout(const std::vector<IR::StageOutput>& outputs,
                                       uint32_t max_vertices, uint32_t max_primitives,
                                       bool primitive_ids) {
	MeshComputeLayout layout;
	for (const auto& output: outputs) {
		uint32_t size = 0;
		switch (output.kind) {
			case IR::StageOutputKind::Position:
			case IR::StageOutputKind::Parameter: size = 4; break;
			case IR::StageOutputKind::ClipDistance:
			case IR::StageOutputKind::CullDistance: size = 1; break;
			default: break;
		}
		layout.output_offsets.push_back(size != 0 ? layout.vertex_dwords : UINT32_MAX);
		layout.vertex_dwords += size;
	}
	layout.primitives    = 2;
	layout.primitive_ids = primitive_ids ? layout.primitives + max_primitives : 0u;
	layout.vertices      = layout.primitives + max_primitives * (primitive_ids ? 2u : 1u);
	layout.record_dwords = layout.vertices + max_vertices * layout.vertex_dwords;
	return layout;
}

} // namespace Libs::Graphics::ShaderRecompiler::Spirv
