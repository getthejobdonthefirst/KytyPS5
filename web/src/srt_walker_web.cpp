// Browser build of KytyPS5's SrtWalker.cpp.
//
// The desktop build analyzes a shader's resource plan (which user-data words, SRT memory reads
// and descriptor words decide its resources) and JIT-compiles that analysis to x86 with Xbyak.
// WebAssembly can't run generated x86, so this file keeps the analysis unchanged (Consume,
// Evaluate, Analyze and AnalyzeRead are copied from SrtWalker.cpp) and replaces the code
// generator with a small program that WalkSrt interprets with the same semantics: the same
// reachability passes, restarts, gating, bounds checks and scratch layout.

#include "graphics/shader/recompiler/ir/passes/SrtWalker.h"
#include "srt_walker_web.h"

#include "common/abi.h"
#include "common/assert.h"
#include <xbyak/xbyak.h>
#include "graphics/shader/recompiler/ir/ShaderIR.h"


#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <deque>
#include <map>
#include <unordered_set>

namespace Libs::Graphics::ShaderRecompiler::IR {

SrtRuntime SrtReadCapture::ObservedRuntime() {
	auto runtime = m_source;
	runtime.userdata = this;
	runtime.read_specialization_memory = m_source.read_specialization_memory != nullptr
	                                         ? Read : nullptr;
	return runtime;
}

bool SrtReadCapture::Read(void* userdata, uint64_t address, std::span<uint32_t> values) {
	auto& capture = *static_cast<SrtReadCapture*>(userdata);
	if (!capture.m_source.read_specialization_memory(capture.m_source.userdata, address, values)) {
		return false;
	}
	capture.m_ranges.emplace_back(address, values.size_bytes());
	return true;
}

namespace {

bool IsRawRead(const ResourcePlan& values, const Inst& inst) {
	const auto op = inst.GetOpcode();
	if (op != ValueOpcode::LoadAddressU32 && op != ValueOpcode::ReadConstBuffer &&
	    op != ValueOpcode::LoadBufferU32) {
		return false;
	}
	const auto index = inst.Flags<MemoryFlags>().index;
	if (index >= values.memory_info.size()) {
		return false;
	}
	const auto& memory = values.memory_info[index];
	if (op != ValueOpcode::LoadBufferU32) {
		return (op == ValueOpcode::LoadAddressU32 && memory.kind == ResourceKind::ScalarAddress) ||
		       (op == ValueOpcode::ReadConstBuffer && memory.kind == ResourceKind::ScalarBuffer);
	}
	if (inst.NumArgs() != 5u || memory.kind != ResourceKind::Buffer || memory.typed ||
	    memory.formatted || memory.coherent || memory.data_bits != 32u ||
	    memory.data_dwords != 1u || memory.idxen || memory.offen || memory.offset != 0u ||
	    inst.Arg(4).GetType() != Type::U1) {
		return false;
	}
	for (uint32_t arg = 1; arg <= 3; ++arg) {
		if (inst.Arg(arg).Resolve() != Value(0u)) return false;
	}
	return true;
}

bool IsDescriptorHandle(ValueOpcode opcode) {
	switch (opcode) {
		case ValueOpcode::GetBufferResource:
		case ValueOpcode::GetAddressResource:
		case ValueOpcode::GetImageResource:
		case ValueOpcode::GetSamplerResource: return true;
		default: return false;
	}
}

bool IsRuntimeSelect(ValueOpcode op) {
	return op == ValueOpcode::SelectU1 || op == ValueOpcode::SelectU32 ||
	       op == ValueOpcode::SelectF32;
}

bool IsRuntimeUniformOp(ValueOpcode op) {
	switch (op) {
		case ValueOpcode::ConditionRef:
		case ValueOpcode::BitCastU32F32:
		case ValueOpcode::BitCastF32U32:
		case ValueOpcode::ConvertU32F32:
		case ValueOpcode::ConvertS32F32:
		case ValueOpcode::ConvertF32U32:
		case ValueOpcode::CompositeConstructU64:
		case ValueOpcode::CompositeExtractU64:
		case ValueOpcode::CompositeConstructU32x2:
		case ValueOpcode::CompositeExtractU32x2:
		case ValueOpcode::BitFieldInsert:
		case ValueOpcode::BitFieldUExtract:
		case ValueOpcode::BitFieldSExtract:
		case ValueOpcode::IAdd32:
		case ValueOpcode::IAdd64:
		case ValueOpcode::ISub32:
		case ValueOpcode::ISub64:
		case ValueOpcode::IMul32:
		case ValueOpcode::UMulHi:
		case ValueOpcode::UMin32:
		case ValueOpcode::UMax32:
		case ValueOpcode::SMin32:
		case ValueOpcode::SMax32:
		case ValueOpcode::ShiftLeftLogical32:
		case ValueOpcode::ShiftLeftLogical64:
		case ValueOpcode::ShiftRightLogical32:
		case ValueOpcode::ShiftRightLogical64:
		case ValueOpcode::ShiftRightArithmetic32:
		case ValueOpcode::ShiftRightArithmetic64:
		case ValueOpcode::BitwiseAnd32:
		case ValueOpcode::BitwiseAnd64:
		case ValueOpcode::BitwiseOr32:
		case ValueOpcode::BitwiseXor32:
		case ValueOpcode::BitwiseNot32:
		case ValueOpcode::SelectU1:
		case ValueOpcode::SelectU32:
		case ValueOpcode::SelectF32:
		case ValueOpcode::ULessThan32:
		case ValueOpcode::ULessThanEqual32:
		case ValueOpcode::IEqual32:
		case ValueOpcode::IEqual64:
		case ValueOpcode::UGreaterThan32:
		case ValueOpcode::SGreaterThanEqual32:
		case ValueOpcode::INotEqual32:
		case ValueOpcode::INotEqual64:
		case ValueOpcode::LogicalOr:
		case ValueOpcode::LogicalAnd:
		case ValueOpcode::LogicalXor:
		case ValueOpcode::LogicalNot:
		case ValueOpcode::FPOrdLessThanEqual32:
		case ValueOpcode::FPOrdGreaterThanEqual32:
		case ValueOpcode::FPIsNan32:
		case ValueOpcode::FPMul32:
		case ValueOpcode::FPRecipIFlag32:
		case ValueOpcode::FPTrunc32: return true;
		default: return false;
	}
}

bool ImmediateBits(Value value, uint64_t& bits) {
	switch (value.GetType()) {
		case Type::U1: bits = value.U1(); return true;
		case Type::U8: bits = value.U8(); return true;
		case Type::U16: bits = value.U16(); return true;
		case Type::U32: bits = value.U32(); return true;
		case Type::U64: bits = value.U64(); return true;
		case Type::F32: bits = std::bit_cast<uint32_t>(value.F32Value()); return true;
		default: return false;
	}
}

// Scratch layout in bytes: per descriptor source its eight DWORDs and a known DWORD, one
// activity byte per source, then per image, then one qword per walked value (all ones when
// unknown). The walker's value slots, reachability, states, read bases and captured addresses
// follow.
constexpr uint32_t DescriptorStride = 9u * sizeof(uint32_t);

uint32_t ActiveOffset(const ResourcePlan& plan) {
	return static_cast<uint32_t>(plan.descriptor_sources.size()) * DescriptorStride;
}

uint32_t OutputOffset(const ResourcePlan& plan) {
	const auto active = plan.descriptor_sources.size() + plan.info.images.size();
	return (ActiveOffset(plan) + static_cast<uint32_t>(active) + 7u) & ~7u;
}

const uint8_t* Scratch(const ResourcePlan& plan) {
	return reinterpret_cast<const uint8_t*>(plan.srt_scratch.data());
}

class RuntimeValidator {
public:
	explicit RuntimeValidator(const ResourcePlan& program, RuntimeValueType type,
	                          bool wave_uniform = false)
	    : m_program(program), m_type(type), m_wave_uniform(wave_uniform) {}

	bool Run(Value value) { return Validate(value); }

private:
	bool ValidateArguments(const Inst& inst, bool require_uniform) {
		for (size_t index = 0; index < inst.NumArgs(); index++) {
			if (!Validate(inst.Arg(index), require_uniform)) return false;
		}
		return true;
	}

	bool Validate(Value value, bool require_uniform = true) {
		value = value.Resolve();
		// Host floating-point evaluation does not model shader rounding/denormal modes.
		if (m_type != RuntimeValueType::Any &&
		    TypesOverlap(value.GetType(), Type::F16 | Type::F32 | Type::F32x2)) {
			return false;
		}
		const auto* inst = value.TryInstruction();
		if (inst == nullptr) {
			if (!require_uniform) return true;
			switch (value.GetType()) {
				case Type::U1:
				case Type::U8:
				case Type::U16:
				case Type::U32:
				case Type::U64:
				case Type::F32: return true;
				default: return false;
			}
		}
		if (require_uniform && !m_active_mask.IsEmpty() && value == m_active_mask) return true;
		auto& validated = require_uniform ? m_validated_uniform : m_validated_dependencies;
		const bool cacheable = !require_uniform || m_active_mask.IsEmpty();
		if (cacheable && validated.contains(inst)) return true;
		if (!m_visiting.insert(inst).second) {
			return !require_uniform;
		}
		const auto lane_reads = m_lane_reads;
		const auto finish = [&](bool valid) {
			m_visiting.erase(inst);
			// A lane read can skip a cyclic operand under its own EXEC mask. Only
			// reuse uniform proofs which traversed the whole unmasked expression.
			if (valid && cacheable && (!require_uniform || lane_reads == m_lane_reads))
				validated.insert(inst);
			return valid;
		};
		const auto op = inst->GetOpcode();
		if (m_type == RuntimeValueType::ImmutableInteger &&
		    (op == ValueOpcode::ReadConst || BufferAccessOf(op) != BufferAccess::None ||
		     AddressOpcodeInfoOf(op).access != AddressAccess::None ||
		     ImageOpcodeInfoOf(op).access != ImageAccess::None ||
		     SharedAccessOf(op) != SharedAccess::None)) {
			return finish(false);
		}
		if (op == ValueOpcode::ReadConst) {
			const auto slot = inst->NumArgs() == 2 ? inst->Arg(1).Resolve() : Value {};
			if (inst->NumArgs() != 2 || inst->Arg(0).Resolve().TryInstruction() == nullptr ||
			    inst->Arg(0).Resolve().TryInstruction()->GetOpcode() !=
			        ValueOpcode::GetSrtResource ||
			    !slot.IsImmediate() || slot.GetType() != Type::U32 ||
			    slot.U32() >= m_program.srt_reads.size()) {
				return finish(false);
			}
			if (m_type != RuntimeValueType::Any) {
				const auto active_mask = m_active_mask;
				m_active_mask          = {};
				const bool valid       = Validate(m_program.srt_reads[slot.U32()].value);
				m_active_mask          = active_mask;
				if (!valid) return finish(false);
			}
		}
		if (!require_uniform) return finish(ValidateArguments(*inst, false));
		if (!m_active_mask.IsEmpty() && IsRuntimeSelect(op) && inst->NumArgs() == 3 &&
		    inst->Arg(0).Resolve() == m_active_mask) {
			// Empty EXEC reads lane zero, so ignored operands still require integer types.
			if (m_type != RuntimeValueType::Any && !Validate(inst->Arg(2), false)) {
				return finish(false);
			}
			return finish(Validate(inst->Arg(1)));
		}
		if (op == ValueOpcode::UndefU1 || op == ValueOpcode::UndefU32 || op == ValueOpcode::Void) {
			return finish(false);
		}
		if (op == ValueOpcode::GetUserData) {
			if (inst->NumArgs() != 1 || inst->Arg(0).GetType() != Type::ScalarReg) {
				return finish(false);
			}
			const auto reg = RegIndex(inst->Arg(0).ScalarRegister());
			if (reg < m_program.user_data_base ||
			    reg - m_program.user_data_base >= m_program.user_data_count) {
				return finish(false);
			}
			return finish(true);
		}
		if (op == ValueOpcode::GetShaderBase) {
			if (inst->NumArgs() != 0) {
				return finish(false);
			}
			return finish(true);
		}
		if (m_wave_uniform && op == ValueOpcode::GetBuiltin) {
			const auto axis = inst->NumArgs() == 2u ? inst->Arg(1).Resolve() : Value {};
			return finish(m_program.stage == ShaderType::Compute && inst->NumArgs() == 2u &&
			              inst->Arg(0) == Value(static_cast<uint32_t>(StageInputKind::WorkgroupId)) &&
			              axis.IsImmediate() && axis.GetType() == Type::U32 && axis.U32() < 3u);
		}
		if (op == ValueOpcode::Phi) {
			const auto invariant = ResolveInvariantPhi(m_program, value);
			if (invariant.IsEmpty() ||
			    (m_type != RuntimeValueType::Any && !ValidateArguments(*inst, false))) {
				return finish(false);
			}
			return finish(Validate(invariant));
		}
		if (op == ValueOpcode::ReadFirstLane) {
			++m_lane_reads;
			if (inst->NumArgs() != 2 || inst->Arg(0).GetType() != Type::U32 ||
			    inst->Arg(1).GetType() != Type::U1) {
				return finish(false);
			}
			if (m_type != RuntimeValueType::Any && !Validate(inst->Arg(1), false)) {
				return finish(false);
			}
			const auto active_mask = m_active_mask;
			m_active_mask          = inst->Arg(1).Resolve();
			const bool valid       = Validate(inst->Arg(0));
			m_active_mask          = active_mask;
			return finish(valid);
		}
		if (op == ValueOpcode::GetSrtResource) {
			if (inst->NumArgs() != 0) {
				return finish(false);
			}
			return finish(true);
		}
		if (op == ValueOpcode::LoadAddressU32 || op == ValueOpcode::ReadConstBuffer ||
		    op == ValueOpcode::LoadBufferU32) {
			const auto  expected = op == ValueOpcode::LoadAddressU32
			                           ? ValueOpcode::GetAddressResource
			                           : ValueOpcode::GetBufferResource;
			const auto* handle = inst->NumArgs() != 0 ? inst->Arg(0).ResolveInstruction() : nullptr;
			if (!IsRawRead(m_program, *inst) || handle == nullptr ||
			    handle->GetOpcode() != expected) {
				return finish(false);
			}
			if (op == ValueOpcode::LoadBufferU32) {
				const auto guard = inst->Arg(4).Resolve();
				return finish(Validate(inst->Arg(0)) &&
				              ((!m_active_mask.IsEmpty() && guard == m_active_mask) || Validate(guard)));
			}
		} else if (op == ValueOpcode::CompositeExtractU64) {
			const auto index = inst->NumArgs() == 2 ? inst->Arg(1).Resolve() : Value {};
			if (!index.IsImmediate() || index.GetType() != Type::U32 || index.U32() >= 2u) {
				return finish(false);
			}
		} else if (op == ValueOpcode::CompositeExtractU32x2) {
			const auto* source = inst->NumArgs() == 2 ? inst->Arg(0).ResolveInstruction() : nullptr;
			const auto  index  = inst->NumArgs() == 2 ? inst->Arg(1).Resolve() : Value {};
			if (source == nullptr || !index.IsImmediate() || index.GetType() != Type::U32 ||
			    index.U32() >= 2u || source->GetOpcode() != ValueOpcode::CompositeConstructU32x2) {
				return finish(false);
			}
		}
		if (IsDescriptorHandle(op)) {
			size_t expected = 4u;
			if (op == ValueOpcode::GetImageResource) {
				expected = 8u;
			} else if (op == ValueOpcode::GetAddressResource) {
				expected = 2u;
			}
			if (inst->NumArgs() != expected) {
				return finish(false);
			}
		} else if (op != ValueOpcode::ReadConst && op != ValueOpcode::ReadConstBuffer &&
		           op != ValueOpcode::LoadAddressU32 && !IsRuntimeUniformOp(op)) {
			return finish(false);
		}
		return finish(ValidateArguments(*inst, true));
	}

	const ResourcePlan&             m_program;
	RuntimeValueType                m_type;
	bool                            m_wave_uniform;
	Value                           m_active_mask;
	std::unordered_set<const Inst*> m_visiting;
	std::unordered_set<const Inst*> m_validated_dependencies;
	std::unordered_set<const Inst*> m_validated_uniform;
	size_t                          m_lane_reads = 0;
};

SrtGuestRead g_guest_read = nullptr;

// The analyzed walk, kept in ResourcePlan::srt_code.
struct WebWalker final: Xbyak::CodeGenerator {
	enum class Kind : uint8_t { Unknown, Constant, UserData, ShaderBase, Node };
	struct Operand {
		Kind     kind  = Kind::Unknown;
		uint64_t value = 0;

		bool operator==(const Operand& other) const = default;
	};
	struct Node {
		ValueOpcode           op = ValueOpcode::Phi;
		Operand               result;
		std::vector<Operand>  args;
		bool                  self = false;     // result is this node's own value
		bool                  flush = false;    // FP compares flush input denormals
		uint32_t              component = 0;    // CompositeExtractU64
		int64_t               immediate = 0;    // reads: the memory info's DWORD-aligned offset
		std::vector<uint32_t> phi_blocks;       // control Phis: predecessor per argument
	};

	bool                               resources = false;
	std::vector<Node>                  nodes;
	std::vector<Operand>               conditions, reads, outputs;
	std::vector<std::vector<Operand>>  descriptors;
	std::vector<std::vector<uint32_t>> gates, output_gates, rechecks;
	std::vector<uint8_t>               consumed; // per source: some resource reads its descriptor
};

class WalkerCompiler {
public:
	WalkerCompiler(ResourcePlan& plan, WebWalker& code): m_plan(plan), m_code(code), m_memo(1) {}

	void Compile(std::span<const Value> values);

private:
	using Kind    = WebWalker::Kind;
	using Operand = WebWalker::Operand;
	// masked: the operand depends on its context's EXEC mask, so it is not the root context's.
	struct Ref {
		Operand operand;
		bool    masked = false;
	};
	struct Node {
		const Inst*          inst    = nullptr;
		uint32_t             context = 0;
		Operand              result;
		std::vector<Operand> args;
		bool                 pending = true, referenced = false, masked = false;
	};

	bool Thunk(uint32_t index) const {
		const auto& node = m_nodes[index];
		return node.referenced || node.result == Operand {Kind::Node, index};
	}
	static bool MayBeUnknown(const Operand& operand) {
		return operand.kind == Kind::Unknown || operand.kind == Kind::Node;
	}

	uint32_t Context(Value mask) {
		mask = mask.Resolve();
		const auto found = std::ranges::find(m_masks, mask);
		if (found != m_masks.end()) return static_cast<uint32_t>(found - m_masks.begin());
		m_masks.push_back(mask);
		m_memo.emplace_back();
		return static_cast<uint32_t>(m_masks.size() - 1u);
	}

	void AddOutput(Value value, uint32_t gate);
	void Consume(std::vector<std::vector<uint32_t>>& gates);
	Ref Evaluate(Value value, uint32_t context);
	Operand Analyze(uint32_t index);
	Operand AnalyzeRead(Node& node, const auto& arg, Operand self);
	void Note(const Operand& operand) {
		if (operand.kind == Kind::UserData)
			m_plan.srt_user_data = std::max(m_plan.srt_user_data, static_cast<uint32_t>(operand.value) + 1u);
	}

	ResourcePlan&                                     m_plan;
	WebWalker&                                        m_code;
	std::vector<Value>                                m_masks {Value {}};
	std::deque<Node>                                  m_nodes;
	// Node index per value, per mask context.
	std::vector<std::unordered_map<const Inst*, uint32_t>> m_memo;
	std::unordered_map<const Inst*, Value>               m_invariant_phis;
	std::vector<Value>                                m_outputs;
	std::vector<std::vector<uint32_t>>                m_output_gates;
};

void WalkerCompiler::AddOutput(Value value, uint32_t gate) {
	const auto* inst = value.Resolve().TryInstruction();
	if (inst == nullptr) return;
	auto index = inst->WalkOutput();
	if (index >= m_outputs.size() || m_outputs[index].TryInstruction() != inst) {
		index = static_cast<uint32_t>(m_outputs.size());
		inst->SetWalkOutput(index);
		m_outputs.push_back(value.Resolve());
		m_output_gates.emplace_back();
	}
	m_output_gates[index].push_back(gate);
}

// Mirrors MaterializeResources: each descriptor it reads back is gated by the activity of the
// resource root that needs it, and so are an indirect root's selector values.
void WalkerCompiler::Consume(std::vector<std::vector<uint32_t>>& gates) {
	const auto& sources = m_plan.descriptor_sources;
	const auto  consume = [&](uint32_t root) {
		if (root >= sources.size()) return;
		const auto& indirect = sources[root].indirect_descriptor;
		if (!indirect) {
			gates[root].push_back(root);
			return;
		}
		const auto add = [&](uint32_t source) {
			if (source < sources.size()) gates[source].push_back(root);
		};
		if (indirect->sources.empty()) {
			add(indirect->table_source);
			if (indirect->selector) {
				add(indirect->selector->source);
				if (indirect->selector->rows) add(indirect->selector->rows->source);
			}
		}
		for (const auto source: indirect->sources) add(source);
		AddOutput(indirect->key_count, root);
		AddOutput(indirect->selector_first, root);
		AddOutput(indirect->selector_mask, root);
	};
	for (const auto& buffer: m_plan.info.buffers) consume(buffer.source);
	for (const auto& image: m_plan.info.images) consume(image.source);
	for (const auto& sampler: m_plan.info.samplers) {
		const auto* indirect = sampler.source < sources.size() && sources[sampler.source].indirect_descriptor
		    ? &*sources[sampler.source].indirect_descriptor : nullptr;
		if (indirect == nullptr || indirect->sources.empty()) {
			consume(sampler.source);
		} else if (indirect->sources[0] < sources.size()) {
			gates[indirect->sources[0]].push_back(indirect->sources[0]);
		}
	}
	const auto& fill = m_plan.uniform_fill;
	if (fill.fill.words != 0) {
		AddOutput(fill.pattern_size, UINT32_MAX);
		AddOutput(fill.element_count, UINT32_MAX);
		for (const auto value: fill.values) AddOutput(value, UINT32_MAX);
	}
}

WalkerCompiler::Ref WalkerCompiler::Evaluate(Value value, uint32_t context) {
	value = value.Resolve();
	if (value.IsEmpty()) return {};
	if (value.IsImmediate()) {
		uint64_t bits = 0;
		return ImmediateBits(value, bits) ? Ref {{Kind::Constant, bits}} : Ref {};
	}
	const auto mask = m_masks[context];
	if (context != 0 && value == mask) return {{Kind::Constant, 1u}, true};
	const auto* inst = value.TryInstruction();
	if (inst == nullptr) return {};
	const auto op = inst->GetOpcode();
	if (context != 0 && IsRuntimeSelect(op) && inst->NumArgs() == 3 && inst->Arg(0).Resolve() == mask) {
		return {Evaluate(inst->Arg(1), context).operand, true};
	}
	switch (op) {
		case ValueOpcode::BitCastU32F32:
		case ValueOpcode::BitCastF32U32:
		case ValueOpcode::ConditionRef: return Evaluate(inst->Arg(0), context);
		case ValueOpcode::CompositeExtractU32x2: {
			const auto* source = inst->Arg(0).ResolveInstruction();
			const auto  index  = inst->Arg(1).Resolve();
			if (source == nullptr || source->GetOpcode() != ValueOpcode::CompositeConstructU32x2 ||
			    !index.IsImmediate() || index.GetType() != Type::U32 || index.U32() >= 2u) return {};
			return Evaluate(source->Arg(index.U32()), context);
		}
		case ValueOpcode::ReadFirstLane:
			// The lane read does not depend on the EXEC mask it is read under.
			return {Evaluate(inst->Arg(0), Context(inst->Arg(1))).operand};
		case ValueOpcode::GetUserData: {
			const auto reg = RegIndex(inst->Arg(0).ScalarRegister());
			if (reg < m_plan.user_data_base || reg - m_plan.user_data_base >= m_plan.user_data_count) return {};
			return {{Kind::UserData, reg - m_plan.user_data_base}};
		}
		case ValueOpcode::GetShaderBase: return {{Kind::ShaderBase}};
		case ValueOpcode::Phi:
			if (!m_plan.control_phi_predecessors.contains(inst)) {
				const auto [invariant, inserted] = m_invariant_phis.try_emplace(inst);
				if (inserted) invariant->second = ResolveInvariantPhi(m_plan, value);
				return invariant->second.IsEmpty() ? Ref {} : Evaluate(invariant->second, context);
			}
			break;
		default: break;
	}
	const auto [found, inserted] = m_memo[context].try_emplace(inst, static_cast<uint32_t>(m_nodes.size()));
	const auto index = found->second;
	if (!inserted) {
		auto& node = m_nodes[index];
		if (!node.pending) return {node.result, node.masked};
		// A cycle: the thunk reads as unknown while it runs.
		node.referenced = true;
		return {{Kind::Node, index}, context != 0};
	}
	auto& node   = m_nodes.emplace_back();
	node.inst    = inst;
	node.context = context;
	node.result  = Analyze(index);
	node.pending = false;
	if (context != 0 && !node.masked && !node.referenced) {
		node.result = Evaluate(value, 0).operand;
		return {node.result};
	}
	return {node.result, node.masked};
}

WalkerCompiler::Operand WalkerCompiler::Analyze(uint32_t index) {
	auto&       node = m_nodes[index];
	const auto& inst = *node.inst;
	const auto  self = Operand {Kind::Node, index};
	const auto  arg  = [&](Value value) {
		const auto ref = Evaluate(value, node.context);
		node.masked |= ref.masked;
		return ref.operand;
	};
	const auto constant = [](uint64_t value) { return Operand {Kind::Constant, value}; };
	switch (inst.GetOpcode()) {
		case ValueOpcode::Phi: {
			bool known = false;
			for (size_t i = 0; i < inst.NumArgs(); ++i) {
				node.args.push_back(arg(inst.Arg(i)));
				known |= node.args.back().kind != Kind::Unknown;
			}
			return known ? self : Operand {};
		}
		case ValueOpcode::LoadAddressU32:
		case ValueOpcode::ReadConstBuffer:
		case ValueOpcode::LoadBufferU32: return AnalyzeRead(node, arg, self);
		case ValueOpcode::SelectU1:
		case ValueOpcode::SelectU32:
		case ValueOpcode::SelectF32: {
			const auto predicate = arg(inst.Arg(0));
			if (predicate.kind == Kind::Unknown) return {};
			if (predicate.kind == Kind::Constant) return arg(inst.Arg(predicate.value != 0u ? 1 : 2));
			node.args = {predicate, arg(inst.Arg(1)), arg(inst.Arg(2))};
			return node.args[1].kind == Kind::Unknown && node.args[2].kind == Kind::Unknown ? Operand {} : self;
		}
		case ValueOpcode::ULessThan32:
		case ValueOpcode::ULessThanEqual32: {
			// No U32 is below zero and every U32 is at least zero, including an unknown loop-carried
			// or varying lane value. args[0] is that zero-tested bound.
			const bool less  = inst.GetOpcode() == ValueOpcode::ULessThan32;
			const auto bound = arg(inst.Arg(less ? 1 : 0));
			if (bound.kind == Kind::Unknown) return {};
			if (bound.kind == Kind::Constant && static_cast<uint32_t>(bound.value) == 0u) return constant(!less);
			node.args = {bound, arg(inst.Arg(less ? 0 : 1))};
			return node.args[1].kind == Kind::Unknown && bound.kind == Kind::Constant ? Operand {} : self;
		}
		case ValueOpcode::LogicalOr:
		case ValueOpcode::LogicalAnd: {
			// A deciding operand, nonzero for Or and zero for And, fixes the result.
			const bool conjunction = inst.GetOpcode() == ValueOpcode::LogicalAnd;
			const auto decides     = [&](const Operand& x) {
				return x.kind == Kind::Constant && (x.value == 0u) == conjunction;
			};
			const auto a = arg(inst.Arg(0));
			if (decides(a)) return constant(!conjunction);
			const auto b = arg(inst.Arg(1));
			if (decides(b)) return constant(!conjunction);
			if (a.kind == Kind::Constant && b.kind == Kind::Constant) return constant(conjunction);
			if (a.kind == Kind::Constant && b.kind == Kind::Unknown) return {};
			// Only lanes satisfying the left EXEC factor can make a conjunction true, so an
			// unknown left side retries the right one under that factor as its mask.
			Operand refined;
			if (conjunction && MayBeUnknown(a)) {
				refined = Evaluate(inst.Arg(1), Context(inst.Arg(0))).operand;
				if (refined == b || (refined.kind == Kind::Constant && refined.value != 0u)) refined = {};
				if (a.kind == Kind::Unknown && refined.kind == Kind::Constant) return constant(0u);
			}
			if (a.kind == Kind::Unknown && refined.kind == Kind::Unknown &&
			    (b.kind == Kind::Unknown || b.kind == Kind::Constant)) return {};
			node.args = {a, b, refined};
			return self;
		}
		case ValueOpcode::CompositeExtractU64: {
			const auto component = inst.Arg(1).Resolve();
			if (!component.IsImmediate() || component.GetType() != Type::U32 || component.U32() >= 2u) return {};
			[[fallthrough]];
		}
		default:
			// The other runtime-uniform ops are strict; a U32x2 pair is only read through its extracts.
			if (!IsRuntimeUniformOp(inst.GetOpcode()) || inst.GetOpcode() == ValueOpcode::CompositeConstructU32x2)
				return {};
			for (size_t i = 0; i < inst.NumArgs(); ++i) {
				node.args.push_back(arg(inst.Arg(i)));
				if (node.args.back().kind == Kind::Unknown) return {};
			}
			return self;
	}
}

WalkerCompiler::Operand WalkerCompiler::AnalyzeRead(Node& node, const auto& arg, Operand self) {
	const auto& inst = *node.inst;
	const auto* handle = inst.Arg(0).ResolveInstruction();
	if (!IsRawRead(m_plan, inst) || handle == nullptr) return {};
	const bool vector = inst.GetOpcode() == ValueOpcode::LoadBufferU32;
	if (vector) {
		const auto guard = arg(inst.Arg(4));
		if (guard.kind == Kind::Unknown) return {};
		if (guard.kind == Kind::Constant && guard.value == 0u) return {Kind::Constant, 0u};
		node.args.push_back(guard);
	}
	const bool buffer = inst.GetOpcode() != ValueOpcode::LoadAddressU32;
	const auto offset = static_cast<int32_t>(m_plan.memory_info[inst.Flags<MemoryFlags>().index].offset);
	bool failed = buffer && (handle->NumArgs() != 4u || offset < 0);
	for (const auto& word: {handle->Arg(0), handle->Arg(1), inst.Arg(1)}) {
		node.args.push_back(arg(word));
		failed |= node.args.back().kind == Kind::Unknown;
	}
	for (uint32_t word = 2; buffer && !failed && word < 4u; ++word) {
		node.args.push_back(arg(handle->Arg(word)));
		failed |= node.args.back().kind == Kind::Unknown;
	}
	if (!failed) return self;
	// A disabled vector lane still reads zero.
	if (!vector || node.args[0].kind == Kind::Constant) return {};
	node.args.resize(1);
	return self;
}

void WalkerCompiler::Compile(std::span<const Value> values) {
	const auto& sources   = m_plan.descriptor_sources;
	const auto& blocks    = m_plan.control_flow;
	const bool  resources = values.empty();
	auto&       w         = m_code;
	w.resources           = resources;
	std::vector<std::vector<uint32_t>> gates(sources.size());
	if (resources) Consume(gates);
	for (const auto value: values) AddOutput(value, UINT32_MAX);
	w.descriptors.assign(sources.size(), {});
	if (resources) {
		for (const auto& block: blocks) w.conditions.push_back(Evaluate(block.condition, 0).operand);
		for (const auto& read: m_plan.srt_reads) w.reads.push_back(Evaluate(read.value, 0).operand);
		for (uint32_t source = 0; source < sources.size(); ++source) {
			if (gates[source].empty()) continue;
			for (uint32_t word = 0; word < sources[source].dword_count; ++word)
				w.descriptors[source].push_back(Evaluate(sources[source].dwords[word], 0).operand);
		}
	}
	for (const auto value: m_outputs) w.outputs.push_back(Evaluate(value, 0).operand);

	// Gates as Gate() normalizes them: sorted, unique, and empty when any entry is ungated.
	const auto normalize = [](std::vector<uint32_t> list) {
		std::ranges::sort(list);
		if (!list.empty() && list.back() == UINT32_MAX) return std::vector<uint32_t> {};
		list.erase(std::unique(list.begin(), list.end()), list.end());
		return list;
	};
	for (auto& list: gates) {
		w.consumed.push_back(!list.empty());
		w.gates.push_back(normalize(list));
	}
	for (auto& list: m_output_gates) w.output_gates.push_back(normalize(list));

	m_plan.srt_user_data = 0;
	w.nodes.resize(m_nodes.size());
	for (uint32_t index = 0; index < m_nodes.size(); ++index) {
		if (!Thunk(index)) continue;
		const auto& from = m_nodes[index];
		auto&       node = w.nodes[index];
		node.op          = from.inst->GetOpcode();
		node.result      = from.result;
		node.args        = from.args;
		node.self        = from.result == Operand {Kind::Node, index};
		Note(node.result);
		for (const auto& arg: node.args) Note(arg);
		if (node.op == ValueOpcode::FPOrdLessThanEqual32 || node.op == ValueOpcode::FPOrdGreaterThanEqual32)
			node.flush = from.inst->Flags<FPCompareFlags>().flush_input_denorms;
		if (node.op == ValueOpcode::CompositeExtractU64) node.component = from.inst->Arg(1).Resolve().U32();
		if (node.op == ValueOpcode::LoadAddressU32 || node.op == ValueOpcode::ReadConstBuffer ||
		    node.op == ValueOpcode::LoadBufferU32) {
			node.immediate = static_cast<int64_t>(static_cast<int32_t>(
			                     m_plan.memory_info[from.inst->Flags<MemoryFlags>().index].offset)) &
			                 ~int64_t {3};
		}
		if (node.op == ValueOpcode::Phi && node.self) node.phi_blocks = m_plan.control_phi_predecessors.at(from.inst);
	}
	for (const auto* list: {&w.conditions, &w.reads, &w.outputs})
		for (const auto& operand: *list) Note(operand);
	for (const auto& list: w.descriptors)
		for (const auto& operand: list) Note(operand);

	// A newly reached predecessor of an evaluated control Phi restarts the walk.
	w.rechecks.assign(blocks.size(), {});
	if (resources) {
		for (uint32_t index = 0; index < w.nodes.size(); ++index) {
			const auto& node = w.nodes[index];
			if (node.op != ValueOpcode::Phi || !node.self) continue;
			for (const auto block: node.phi_blocks) w.rechecks[block].push_back(index);
		}
	}
	const auto words = OutputOffset(m_plan) + static_cast<uint32_t>(m_outputs.size()) * 8u;
	m_plan.srt_scratch.assign((words + 7u) / 8u, 0u);
	m_plan.srt_captures = 0;
}

// Runs a WebWalker. Node states: 0 not run, 1 running or unknown, 2 known, 3 Phi with a value.
class WalkRunner {
public:
	WalkRunner(const ResourcePlan& plan, const WebWalker& w, const SrtRuntime& runtime,
	           std::vector<std::pair<uint64_t, uint64_t>>* reads)
	    : m_plan(plan), m_w(w), m_runtime(runtime), m_reads(reads),
	      m_slots(w.nodes.size()), m_states(w.nodes.size()), m_reach(plan.control_flow.size()) {}

	bool Run(std::vector<uint32_t>& flat);

private:
	using Kind    = WebWalker::Kind;
	using Operand = WebWalker::Operand;

	bool Fetch(const Operand& operand, uint64_t& value);
	void Exec(uint32_t index);
	bool Read(const WebWalker::Node& node, std::span<const Operand> args, uint64_t& value);
	bool Strict(const WebWalker::Node& node, uint64_t& value);
	bool Active(const std::vector<uint32_t>& gates) const {
		if (gates.empty()) return true;
		const auto* active = Scratch() + ActiveOffset(m_plan);
		return std::ranges::any_of(gates, [&](uint32_t g) { return active[g] != 0u; });
	}
	uint8_t* Scratch() const { return reinterpret_cast<uint8_t*>(m_plan.srt_scratch.data()); }

	const ResourcePlan&                         m_plan;
	const WebWalker&                            m_w;
	const SrtRuntime&                           m_runtime;
	std::vector<std::pair<uint64_t, uint64_t>>* m_reads;
	std::vector<uint64_t>                       m_slots;
	std::vector<uint8_t>                        m_states;
	std::vector<uint8_t>                        m_reach;
	std::vector<uint64_t>                       m_captured;
};

bool WalkRunner::Fetch(const Operand& operand, uint64_t& value) {
	switch (operand.kind) {
		case Kind::Unknown: return false;
		case Kind::Constant: value = operand.value; return true;
		case Kind::UserData: value = m_runtime.user_data[operand.value]; return true;
		case Kind::ShaderBase: value = m_runtime.shader_base; return true;
		case Kind::Node:
			Exec(static_cast<uint32_t>(operand.value));
			if (m_states[operand.value] != 2u) return false;
			value = m_slots[operand.value];
			return true;
	}
	return false;
}

void WalkRunner::Exec(uint32_t index) {
	if (m_states[index] != 0u) return;
	m_states[index] = 1;
	const auto& node  = m_w.nodes[index];
	const auto& args  = node.args;
	uint64_t    value = 0;
	const auto  store = [&](uint64_t v) {
		m_slots[index]  = v;
		m_states[index] = 2;
	};
	if (!node.self) {
		// A cycle referenced this value before it folded to another operand.
		if (Fetch(node.result, value)) store(value);
		return;
	}
	switch (node.op) {
		case ValueOpcode::Phi: {
			// Only predecessors reached by this walk contribute, and they must agree.
			for (size_t i = 0; i < args.size(); ++i) {
				if (m_reach[node.phi_blocks[i]] == 0u) continue;
				if (!Fetch(args[i], value)) return;
				if (m_states[index] == 1u) {
					m_slots[index]  = value;
					m_states[index] = 3;
				} else if (value != m_slots[index]) {
					return;
				}
			}
			if (m_states[index] == 3u) m_states[index] = 2;
			return;
		}
		case ValueOpcode::LoadAddressU32:
		case ValueOpcode::ReadConstBuffer:
		case ValueOpcode::LoadBufferU32:
			if (Read(node, args, value)) store(value);
			return;
		case ValueOpcode::SelectU1:
		case ValueOpcode::SelectU32:
		case ValueOpcode::SelectF32: {
			uint64_t predicate = 0;
			if (!Fetch(args[0], predicate) || !Fetch(args[predicate != 0u ? 1 : 2], value)) return;
			store(value);
			return;
		}
		case ValueOpcode::ULessThan32:
		case ValueOpcode::ULessThanEqual32: {
			const bool less  = node.op == ValueOpcode::ULessThan32;
			uint64_t   bound = 0, other = 0;
			if (!Fetch(args[0], bound)) return;
			if (static_cast<uint32_t>(bound) == 0u) {
				store(!less);
				return;
			}
			if (!Fetch(args[1], other)) return;
			// ULT tests other < bound, ULE bound <= other.
			const auto b = static_cast<uint32_t>(bound), o = static_cast<uint32_t>(other);
			store(less ? o < b : o >= b);
			return;
		}
		case ValueOpcode::LogicalOr:
		case ValueOpcode::LogicalAnd: {
			const bool conjunction = node.op == ValueOpcode::LogicalAnd;
			const auto decides     = [&](uint64_t v) { return (v == 0u) == conjunction; };
			uint64_t   a = 0, b = 0;
			if (Fetch(args[0], a)) {
				if (decides(a)) {
					store(!conjunction);
					return;
				}
				if (!Fetch(args[1], b)) return;
				store(b != 0u);
				return;
			}
			if (args[0].kind != Kind::Unknown && args[0].kind != Kind::Node) return;
			// Without the left side only a deciding right side, or a conjunction's zero
			// refined right side, is known.
			if (Fetch(args[1], b) && decides(b)) {
				store(!conjunction);
				return;
			}
			uint64_t refined = 0;
			if (args.size() < 3 || !Fetch(args[2], refined) || refined != 0u) return;
			store(!conjunction);
			return;
		}
		default:
			if (Strict(node, value)) store(value);
			return;
	}
}

// Raw scalar and uniform DWORD buffer loads; out-of-bounds reads are zero.
bool WalkRunner::Read(const WebWalker::Node& node, std::span<const Operand> args, uint64_t& value) {
	const bool vector = node.op == ValueOpcode::LoadBufferU32;
	value             = 0;
	if (vector) {
		uint64_t guard = 0;
		if (!Fetch(args[0], guard)) return false;
		if (guard == 0u) return true;
		args = args.subspan(1);
		if (args.empty()) return false;
	}
	std::array<uint64_t, 5> a {};
	for (size_t i = 0; i < args.size() && i < a.size(); ++i)
		if (!Fetch(args[i], a[i])) return false;
	const uint64_t base    = ((a[1] & 0xffffu) << 32u) | (a[0] & 0xfffffffcu);
	const uint64_t offset  = (a[2] & 0xfffffffcu) + static_cast<uint64_t>(node.immediate);
	const uint64_t address = base + offset;
	if (node.op == ValueOpcode::LoadAddressU32) {
		if ((address >> 48u) != 0u) return false;
	} else {
		const uint32_t hi = static_cast<uint32_t>(a[1]) >> 16u;
		if (vector) {
			// Only the uniform, unswizzled structured DWORD address is evaluated on the host.
			if ((hi & (1u << 15u)) != 0u) return false;
			if ((a[4] & ((1u << 23u) | 0xf0000000u)) != 0u) return false;
			if ((hi & 0x3fffu) == 0u || (a[4] & (0x7fu << 12u)) == 0u) return true;
		}
		const uint64_t stride = hi & 0x3fffu;
		uint64_t       size   = static_cast<uint32_t>(a[3]);
		if (vector && size == 0u) return true;
		if (stride != 0u) size *= stride;
		if (offset + 4u > size) return true;
	}
	uint32_t word = 0;
	if (g_guest_read != nullptr) {
		word = g_guest_read(address);
	} else {
#if defined(__wasm__)
		// No emulator attached: only the module's own memory is readable; the rest reads zero.
		const uint64_t limit = uint64_t {__builtin_wasm_memory_size(0)} * 65536u;
		if (address + 4u <= limit) std::memcpy(&word, reinterpret_cast<const void*>(address), 4);
#else
		std::memcpy(&word, reinterpret_cast<const void*>(address), 4);
#endif
	}
	m_captured.push_back(address);
	value = word;
	return true;
}

bool WalkRunner::Strict(const WebWalker::Node& node, uint64_t& value) {
	std::array<uint64_t, 4> r {};
	for (size_t i = 0; i < node.args.size(); ++i) {
		uint64_t v = 0;
		if (!Fetch(node.args[i], v)) return false;
		if (i < r.size()) r[i] = v;
	}
	const auto u32 = [](uint64_t v) { return static_cast<uint32_t>(v); };
	const auto s32 = [](uint64_t v) { return static_cast<int32_t>(static_cast<uint32_t>(v)); };
	const auto f32 = [](uint64_t v) { return std::bit_cast<float>(static_cast<uint32_t>(v)); };
	const auto bits = [](float f) { return uint64_t {std::bit_cast<uint32_t>(f)}; };
	// Field ops require offset + width <= 32.
	const auto field_ok = [](uint64_t offset, uint64_t width) { return offset + width <= 32u; };
	auto& [a, b, c, d] = r;
	switch (node.op) {
		case ValueOpcode::CompositeConstructU64: value = a | (b << 32u); return true;
		case ValueOpcode::CompositeExtractU64: value = node.component != 0u ? (a >> 32u) & 0xffffffffu : a & 0xffffffffu; return true;
		case ValueOpcode::IAdd32: value = u32(a + b); return true;
		case ValueOpcode::IAdd64: value = a + b; return true;
		case ValueOpcode::ISub32: value = u32(a - b); return true;
		case ValueOpcode::ISub64: value = a - b; return true;
		case ValueOpcode::IMul32: value = u32(a * b); return true;
		case ValueOpcode::UMulHi: value = (a * b) >> 32u; return true;
		case ValueOpcode::UMin32: value = std::min(u32(a), u32(b)); return true;
		case ValueOpcode::UMax32: value = std::max(u32(a), u32(b)); return true;
		case ValueOpcode::SMin32: value = u32(std::min(s32(a), s32(b))); return true;
		case ValueOpcode::SMax32: value = u32(std::max(s32(a), s32(b))); return true;
		case ValueOpcode::ConvertF32U32: value = bits(static_cast<float>(static_cast<int64_t>(a))); return true;
		case ValueOpcode::ConvertU32F32: {
			// The conversion saturates and maps NaN to zero.
			const float f = f32(a);
			value = !(f > 0.0f) ? 0u : f >= 4294967296.0f ? UINT32_MAX : static_cast<uint32_t>(f);
			return true;
		}
		case ValueOpcode::ConvertS32F32: {
			const float f = f32(a);
			value = std::isnan(f)          ? 0u
			        : f >= 2147483648.0f   ? uint64_t {INT32_MAX}
			        : f < -2147483648.0f   ? uint64_t {0x80000000u}
			                               : u32(static_cast<int32_t>(f));
			return true;
		}
		case ValueOpcode::FPMul32: value = bits(f32(a) * f32(b)); return true;
		case ValueOpcode::FPTrunc32: value = bits(std::trunc(f32(a))); return true;
		case ValueOpcode::FPRecipIFlag32: {
			// Normal positive powers of two have exact normal reciprocals in every FP mode.
			const uint32_t x = u32(a);
			if ((x & 0x807fffffu) != 0u) return false;
			const uint32_t e = x >> 23u;
			if (e == 0u || e >= 254u) return false;
			value = (254u - e) << 23u;
			return true;
		}
		case ValueOpcode::FPIsNan32: value = (u32(a) & 0x7fffffffu) > 0x7f800000u; return true;
		case ValueOpcode::FPOrdLessThanEqual32:
		case ValueOpcode::FPOrdGreaterThanEqual32: {
			uint32_t x = u32(a), y = u32(b);
			if (node.flush) {
				if ((x & 0x7fffffffu) < 0x00800000u) x &= 0x80000000u;
				if ((y & 0x7fffffffu) < 0x00800000u) y &= 0x80000000u;
			}
			const float fx = std::bit_cast<float>(x), fy = std::bit_cast<float>(y);
			value = node.op == ValueOpcode::FPOrdLessThanEqual32 ? fx <= fy : fx >= fy;
			return true;
		}
		case ValueOpcode::BitwiseAnd32: value = u32(a & b); return true;
		case ValueOpcode::BitwiseAnd64: value = a & b; return true;
		case ValueOpcode::BitwiseOr32: value = u32(a | b); return true;
		case ValueOpcode::BitwiseXor32: value = u32(a ^ b); return true;
		case ValueOpcode::BitwiseNot32: value = u32(~a); return true;
		case ValueOpcode::ShiftLeftLogical32: value = u32(u32(a) << (b & 31u)); return true;
		case ValueOpcode::ShiftLeftLogical64: value = a << (b & 63u); return true;
		case ValueOpcode::ShiftRightLogical32: value = u32(a) >> (b & 31u); return true;
		case ValueOpcode::ShiftRightLogical64: value = a >> (b & 63u); return true;
		case ValueOpcode::ShiftRightArithmetic32: value = u32(s32(a) >> (b & 31u)); return true;
		case ValueOpcode::ShiftRightArithmetic64: value = static_cast<uint64_t>(static_cast<int64_t>(a) >> (b & 63u)); return true;
		case ValueOpcode::BitFieldUExtract: {
			if (!field_ok(b, c)) return false;
			const uint64_t mask = (uint64_t {1} << c) - 1u;
			value = (a >> b) & mask;
			return true;
		}
		case ValueOpcode::BitFieldSExtract: {
			if (!field_ok(b, c)) return false;
			const uint64_t mask = (uint64_t {1} << c) - 1u;
			value = (a >> b) & mask;
			if (c != 0u && ((value >> (c - 1u)) & 1u) != 0u) value = u32(value | ~mask);
			return true;
		}
		case ValueOpcode::BitFieldInsert: {
			if (!field_ok(c, d)) return false;
			const uint64_t mask = ((uint64_t {1} << d) - 1u) << c;
			value = u32((a & ~mask) | ((b << c) & mask));
			return true;
		}
		case ValueOpcode::IEqual32: value = u32(a) == u32(b); return true;
		case ValueOpcode::INotEqual32: value = u32(a) != u32(b); return true;
		case ValueOpcode::IEqual64: value = a == b; return true;
		case ValueOpcode::INotEqual64: value = a != b; return true;
		case ValueOpcode::UGreaterThan32: value = u32(a) > u32(b); return true;
		case ValueOpcode::SGreaterThanEqual32: value = s32(a) >= s32(b); return true;
		case ValueOpcode::LogicalXor: value = (a != 0u) != (b != 0u); return true;
		case ValueOpcode::LogicalNot: value = a == 0u; return true;
		default: EXIT("unexpected SRT walker opcode\n");
	}
	return false;
}

bool WalkRunner::Run(std::vector<uint32_t>& flat) {
	const auto& blocks  = m_plan.control_flow;
	const auto& sources = m_plan.descriptor_sources;
	uint8_t*    scratch = Scratch();
	if (!m_w.resources) {
		std::ranges::fill(m_reach, 1u);
	} else if (!blocks.empty()) {
		// Reachability grows monotonically. A newly reached predecessor of an evaluated control
		// Phi restarts the walk with fresh values; a retreating edge resumes at its target.
		m_reach[0] = 1;
		uint32_t block = 0;
		while (block < blocks.size()) {
			enum class Next { Go, Jump, Reset } next = Next::Go;
			uint32_t jump = 0;
			const auto mark = [&](uint32_t target) {
				if (next != Next::Go || target >= blocks.size()) return;
				if (m_reach[target] != 0u) return;
				m_reach[target] = 1;
				for (const auto phi: m_w.rechecks[target]) {
					if (m_states[phi] != 0u) {
						next = Next::Reset;
						return;
					}
				}
				if (target <= block) {
					next = Next::Jump;
					jump = target;
				}
			};
			if (m_reach[block] != 0u) {
				const auto& successors = blocks[block].successors;
				const auto& condition  = m_w.conditions[block];
				uint64_t    taken      = 0;
				if (condition.kind == Kind::Constant) {
					const size_t pick = condition.value != 0u ? 0 : 1;
					if (pick < successors.size()) mark(successors[pick]);
				} else if (condition.kind != Kind::Unknown && Fetch(condition, taken)) {
					const size_t pick = taken != 0u ? 0 : 1;
					if (pick < successors.size()) mark(successors[pick]);
				} else {
					for (const auto successor: successors) mark(successor);
				}
			}
			if (next == Next::Reset) {
				std::ranges::fill(m_states, 0u);
				m_captured.clear();
				block = 0;
			} else if (next == Next::Jump) {
				block = jump;
			} else {
				++block;
			}
		}
	}
	if (m_w.resources) {
		const auto read = [&](uint32_t slot) {
			const auto offset = slot < m_w.reads.size() ? m_plan.srt_reads[slot].flat_offset : UINT32_MAX;
			uint64_t   value  = 0;
			if (offset >= m_w.reads.size() || !Fetch(m_w.reads[slot], value)) return false;
			flat[offset] = static_cast<uint32_t>(value);
			return true;
		};
		if (blocks.empty()) {
			for (uint32_t slot = 0; slot < m_w.reads.size(); ++slot)
				if (!read(slot)) return false;
		}
		for (uint32_t block = 0; block < blocks.size(); ++block) {
			if (m_reach[block] == 0u) continue;
			for (const auto slot: blocks[block].srt_reads)
				if (!read(slot)) return false;
		}
		// A source or image no block lists is always active.
		for (uint32_t index = 0; index < sources.size() + m_plan.info.images.size(); ++index) {
			const bool     image  = index >= sources.size();
			const uint32_t id     = image ? index - static_cast<uint32_t>(sources.size()) : index;
			bool           listed = false;
			uint8_t        active = 0;
			for (uint32_t block = 0; block < blocks.size(); ++block) {
				const auto& list = image ? blocks[block].images : blocks[block].sources;
				if (std::ranges::find(list, id) == list.end()) continue;
				active |= m_reach[block];
				listed = true;
			}
			scratch[ActiveOffset(m_plan) + index] = listed ? active : 1u;
		}
		for (uint32_t source = 0; source < sources.size(); ++source) {
			if (!m_w.consumed[source]) continue;
			auto*      words = reinterpret_cast<uint32_t*>(scratch + source * DescriptorStride);
			words[8]         = 0;
			if (!Active(m_w.gates[source])) continue;
			bool known = true;
			for (uint32_t word = 0; known && word < m_w.descriptors[source].size(); ++word) {
				uint64_t value = 0;
				known          = Fetch(m_w.descriptors[source][word], value);
				words[word]    = static_cast<uint32_t>(value);
			}
			if (known) words[8] = 1;
		}
	}
	for (uint32_t index = 0; index < m_w.outputs.size(); ++index) {
		uint64_t out   = UINT64_MAX;
		uint64_t value = 0;
		if (Active(m_w.output_gates[index]) && Fetch(m_w.outputs[index], value)) out = value & 0xffffffffu;
		std::memcpy(scratch + OutputOffset(m_plan) + index * 8u, &out, sizeof(out));
	}
	if (m_reads != nullptr) {
		for (const auto address: m_captured) m_reads->emplace_back(address, uint64_t {sizeof(uint32_t)});
	}
	return true;
}

} // namespace

void SetSrtGuestRead(SrtGuestRead read) { g_guest_read = read; }

void CompileSrtWalker(ResourcePlan& plan, std::span<const Value> values) {
	auto walker = std::make_unique<WebWalker>();
	WalkerCompiler(plan, *walker).Compile(values);
	plan.srt_code = std::move(walker);
}

bool WalkSrt(const ResourcePlan& plan, const SrtRuntime& runtime, std::vector<uint32_t>& flat,
             std::vector<std::pair<uint64_t, uint64_t>>* reads) {
	if (plan.srt_code == nullptr || runtime.user_data.size() < plan.srt_user_data) return false;
	flat.assign(plan.srt_reads.size(), 0u);
	const auto& walker = static_cast<const WebWalker&>(*plan.srt_code);
	return WalkRunner(plan, walker, runtime, reads).Run(flat);
}

bool WalkedValue(const ResourcePlan& plan, Value value, uint32_t& result) {
	value = value.Resolve();
	uint64_t bits = 0;
	if (value.IsImmediate()) {
		if (!ImmediateBits(value, bits)) return false;
		result = static_cast<uint32_t>(bits);
		return true;
	}
	const auto* inst = value.TryInstruction();
	if (inst == nullptr) return false;
	EXIT_IF(inst->WalkOutput() == UINT32_MAX);
	std::memcpy(&bits, Scratch(plan) + OutputOffset(plan) + inst->WalkOutput() * 8u, sizeof(bits));
	result = static_cast<uint32_t>(bits);
	return bits <= UINT32_MAX;
}

bool WalkedDescriptor(const ResourcePlan& plan, uint32_t source, DescriptorValue& result) {
	if (source >= plan.descriptor_sources.size()) return false;
	std::array<uint32_t, 9> words {};
	std::memcpy(words.data(), Scratch(plan) + source * DescriptorStride, DescriptorStride);
	if (words[8] == 0u) return false;
	result = {};
	result.dword_count = plan.descriptor_sources[source].dword_count;
	std::copy_n(words.begin(), result.dword_count, result.dwords.begin());
	return true;
}

bool WalkedActive(const ResourcePlan& plan, uint32_t source) {
	return Scratch(plan)[ActiveOffset(plan) + source] != 0u;
}

bool WalkedImageActive(const ResourcePlan& plan, uint32_t image) {
	return Scratch(plan)[ActiveOffset(plan) + plan.descriptor_sources.size() + image] != 0u;
}

bool ValidateRuntimeValue(const ResourcePlan& program, Value value, RuntimeValueType type) {
	return RuntimeValidator(program, type).Run(value);
}

bool ValidateWaveUniformValue(const ResourcePlan& program, Value value) {
	return RuntimeValidator(program, RuntimeValueType::Any, true).Run(value);
}

uint32_t SrtWalkerLoadLength(uint64_t) { return 0; }

} // namespace Libs::Graphics::ShaderRecompiler::IR
