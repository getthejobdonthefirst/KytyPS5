// The video decoders for the KytyPS5 web proof of concept: KytyPS5's src/libs/libVdecsw.cpp,
// libVideoDec2.cpp and their shared backend, videoDec2Decoder.cpp.
//
// Both libraries keep KytyPS5's structs, checks, error codes, memory sizes and queues. KytyPS5
// decodes the pictures with FFmpeg, which the web build doesn't have. Here the backend reads what
// FFmpeg reports from the stream's own headers: the H.264 and HEVC sequence parameter sets and
// slice headers, and the VP9 frame headers and superframes. Each picture comes out when FFmpeg's
// would, in display order (by the timestamps the game gives, held back as many pictures as the
// stream says it reorders), with its size, timestamps, attached data and picture information, in
// KytyPS5's NV12 layout, and black. Games pace their videos by those pictures, so a cutscene
// plays for its length and ends as it would, without its picture. What differs:
//
// - Pictures are black, like the silent MP3, AAC and Opus audio (hle_audio.cpp).
// - A stream that reorders pictures without saying how far (H.264 without bitstream restriction
//   information) is held back by as much as its timestamps have needed so far; FFmpeg guesses
//   from the picture order counts, and drops a picture that comes too late, where this keeps it.
// - Pictures are never marked corrupt, and an H.264 picture is a key frame only when it's IDR.

#include "hle_internal.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <deque>
#include <memory>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace WebHle {
namespace {

#define HLE(name) Action name(const uint64_t* a, uint64_t* r)

// An int result, as the guest reads it from eax.
Action Ret(uint64_t* r, uint64_t v) {
	*r = static_cast<uint32_t>(v);
	return Action::Return;
}

constexpr uint64_t kOk               = 0;
constexpr uint64_t kTimestampInvalid = UINT64_MAX;
constexpr uint32_t kCodecAvc         = 1;
constexpr uint32_t kCodecHevc        = 974921;
constexpr uint32_t kCodecVp9         = 2382845;

uint64_t AlignUp(uint64_t v, uint64_t alignment) {
	return (v + alignment - 1) & ~(alignment - 1);
}

// ===================================================================================
// The decoder backend (Libs::VideoDec2::Decoder)
// ===================================================================================

enum class Result { Ok, ApiFail, AccessUnit, FrameBufferSize, OversizeDecode, InputFull, NoFrame };

struct Config {
	uint32_t codec_type         = 0;
	int32_t  max_width          = -1;
	int32_t  max_height         = -1;
	uint32_t max_pending_frames = 2;
};

struct Input {
	uint64_t data = 0, size = 0;
	uint64_t pts = kTimestampInvalid, dts = kTimestampInvalid, attached_data = 0;
};

struct FrameBuffer {
	uint64_t data = 0, size = 0;
};

struct Output {
	bool     valid = false, last_frame = false, error_frame = false, buffer_accepted = false;
	uint32_t codec_type = 0, width = 0, pitch = 0, pitch_in_bytes = 0, height = 0;
	uint64_t buffer = 0, buffer_size = 0;
};

// What MakePictureInfo takes from FFmpeg's frame. FFmpeg crops the frame itself, so the crop
// fields stay 0; the colour fields are FFmpeg's (2 is "unspecified").
struct PictureInfo {
	uint64_t pts = kTimestampInvalid, dts = kTimestampInvalid, attached_data = 0;
	uint32_t codec_type = 0, width = 0, height = 0;
	uint32_t crop_left = 0, crop_right = 0, crop_top = 0, crop_bottom = 0;
	uint32_t profile = 0, level = 0;
	uint16_t sar_width = 0, sar_height = 0;
	uint8_t  color_range = 0, color_primaries = 2, color_trc = 2, color_space = 2;
	uint8_t  bit_depth = 8;
	bool     key_frame = false;
};

// Decoder::AvcPictureInfo and Vp9PictureInfo, as the guest has them.
struct AvcPictureInfo {
	uint64_t this_size;
	uint8_t  is_valid;
	uint64_t pts_data, dts_data, attached_data;
	uint8_t  idr_picture_flag, profile_idc, level_idc;
	uint32_t pic_width_in_mbs_minus1, pic_height_in_map_units_minus1;
	uint8_t  frame_mbs_only_flag;
	uint8_t  frame_cropping_flag;
	uint32_t frame_crop_left_offset, frame_crop_right_offset, frame_crop_top_offset, frame_crop_bottom_offset;
	uint8_t  aspect_ratio_info_present_flag, aspect_ratio_idc;
	uint16_t sar_width, sar_height;
	uint8_t  video_signal_type_present_flag, video_format, video_full_range_flag, colour_description_present_flag,
	    colour_primaries, transfer_characteristics, matrix_coefficients;
	uint8_t  timing_info_present_flag;
	uint32_t num_units_in_tick, time_scale;
	uint8_t  fixed_frame_rate_flag;
	uint8_t  bitstream_restriction_flag, max_dec_frame_buffering;
	uint8_t  pic_struct_present_flag, pic_struct, field_pic_flag, bottom_field_flag;
	uint8_t  sequence_parameter_set_present_flag, picture_parameter_set_present_flag, au_delimiter_present_flag,
	    end_of_sequence_present_flag, end_of_stream_present_flag, filler_data_present_flag,
	    picture_timing_sei_present_flag, buffering_period_sei_present_flag;
	uint8_t constraint_set0_flag, constraint_set1_flag, constraint_set2_flag, constraint_set3_flag,
	    constraint_set4_flag, constraint_set5_flag;
};
static_assert(sizeof(AvcPictureInfo) == 120);

struct Vp9PictureInfo {
	uint64_t this_size;
	uint8_t  is_valid;
	uint64_t pts_data, dts_data, attached_data;
	uint32_t profile, level, key_frame_flag, intra_only;
	uint8_t  bit_depth, color_range;
	uint32_t color_space, num_frames, frame_width, frame_height, render_width, render_height;
};
static_assert(sizeof(Vp9PictureInfo) == 88);

AvcPictureInfo MakeAvcPictureInfo(const PictureInfo& decoded, uint64_t size) {
	AvcPictureInfo picture {};
	picture.this_size                      = size;
	picture.is_valid                       = 1;
	picture.pts_data                       = decoded.pts;
	picture.dts_data                       = decoded.dts;
	picture.attached_data                  = decoded.attached_data;
	picture.idr_picture_flag               = decoded.key_frame ? 1 : 0;
	picture.profile_idc                    = static_cast<uint8_t>(decoded.profile);
	picture.level_idc                      = static_cast<uint8_t>(decoded.level);
	picture.pic_width_in_mbs_minus1        = (decoded.width + 15u) / 16u - 1u;
	picture.pic_height_in_map_units_minus1 = (decoded.height + 15u) / 16u - 1u;
	picture.frame_mbs_only_flag            = 1;
	picture.frame_cropping_flag =
	    decoded.crop_left != 0 || decoded.crop_right != 0 || decoded.crop_top != 0 || decoded.crop_bottom != 0 ? 1 : 0;
	picture.frame_crop_left_offset         = decoded.crop_left;
	picture.frame_crop_right_offset        = decoded.crop_right;
	picture.frame_crop_top_offset          = decoded.crop_top;
	picture.frame_crop_bottom_offset       = decoded.crop_bottom;
	picture.aspect_ratio_info_present_flag = decoded.sar_width != 0 && decoded.sar_height != 0 ? 1 : 0;
	picture.aspect_ratio_idc               = picture.aspect_ratio_info_present_flag != 0 ? 255 : 0;
	picture.sar_width                      = decoded.sar_width;
	picture.sar_height                     = decoded.sar_height;
	picture.video_signal_type_present_flag = 1;
	picture.video_format                   = 5;
	picture.video_full_range_flag          = decoded.color_range == 2 ? 1 : 0;
	picture.colour_description_present_flag =
	    decoded.color_primaries != 0 || decoded.color_trc != 0 || decoded.color_space != 0 ? 1 : 0;
	picture.colour_primaries         = decoded.color_primaries;
	picture.transfer_characteristics = decoded.color_trc;
	picture.matrix_coefficients      = decoded.color_space;
	return picture;
}

Vp9PictureInfo MakeVp9PictureInfo(const PictureInfo& decoded) {
	Vp9PictureInfo picture {};
	picture.this_size      = sizeof(Vp9PictureInfo);
	picture.is_valid       = 1;
	picture.pts_data       = decoded.pts;
	picture.dts_data       = decoded.dts;
	picture.attached_data  = decoded.attached_data;
	picture.profile        = decoded.profile;
	picture.key_frame_flag = decoded.key_frame ? 1 : 0;
	picture.bit_depth      = decoded.bit_depth;
	picture.color_range    = decoded.color_range == 2 ? 1 : 0;
	picture.frame_width    = decoded.width;
	picture.frame_height   = decoded.height;
	picture.render_width   = decoded.width;
	picture.render_height  = decoded.height;
	return picture;
}

// --- Reading the stream's headers ---

// MSB-first bits, with H.264/HEVC exp-Golomb codes. Reading past the end gives zeros and clears Ok().
class Bits {
public:
	Bits(const uint8_t* data, size_t size): m_data(data), m_size(size) {}

	uint32_t U(int n) {
		uint32_t v = 0;
		for (int i = 0; i < n; i++) {
			v = (v << 1u) | Bit();
		}
		return v;
	}
	bool     Flag() { return Bit() != 0; }
	void     Skip(size_t n) { m_pos += n; }
	uint32_t Ue() {
		int zeros = 0;
		while (Bit() == 0) {
			if (++zeros > 31 || !m_ok) {
				m_ok = false;
				return 0;
			}
		}
		return zeros == 0 ? 0 : static_cast<uint32_t>((uint64_t {1} << zeros) - 1 + U(zeros));
	}
	int32_t Se() {
		const uint32_t k = Ue();
		return (k & 1u) != 0 ? static_cast<int32_t>((k + 1) / 2) : -static_cast<int32_t>(k / 2);
	}
	[[nodiscard]] bool Ok() const { return m_ok && m_pos <= m_size * 8; }

private:
	uint32_t Bit() {
		if (m_pos >= m_size * 8) {
			m_ok = false;
			m_pos++;
			return 0;
		}
		const uint32_t b = (m_data[m_pos / 8] >> (7 - m_pos % 8)) & 1u;
		m_pos++;
		return b;
	}

	const uint8_t* m_data;
	size_t         m_size;
	size_t         m_pos = 0;
	bool           m_ok  = true;
};

// The payload of an H.264 or HEVC NAL unit without its emulation prevention bytes, up to `max` bytes.
std::vector<uint8_t> Rbsp(const uint8_t* p, size_t n, size_t max) {
	std::vector<uint8_t> out;
	out.reserve(std::min(n, max));
	int zeros = 0;
	for (size_t i = 0; i < n && out.size() < max; i++) {
		if (zeros >= 2 && p[i] == 3) {
			zeros = 0;
			continue;
		}
		zeros = p[i] == 0 ? zeros + 1 : 0;
		out.push_back(p[i]);
	}
	return out;
}

struct Nal {
	const uint8_t* data;
	size_t         size;
};

// The NAL units of an Annex B byte stream (start codes 00 00 01, or 00 00 00 01).
std::vector<Nal> SplitAnnexB(const uint8_t* p, size_t n) {
	std::vector<Nal> nals;
	size_t           i     = 0;
	size_t           start = SIZE_MAX;
	while (i + 3 <= n) {
		if (p[i] == 0 && p[i + 1] == 0 && p[i + 2] == 1) {
			if (start != SIZE_MAX) {
				size_t end = i;
				while (end > start && p[end - 1] == 0) { // trailing zeros belong to the next start code
					end--;
				}
				nals.push_back({p + start, end - start});
			}
			i += 3;
			start = i;
			continue;
		}
		i++;
	}
	if (start != SIZE_MAX && start < n) {
		nals.push_back({p + start, n - start});
	}
	return nals;
}

// FFmpeg's ff_h2645_pixel_aspect: the sample aspect ratios of aspect_ratio_idc 0 to 16.
constexpr uint16_t kPixelAspect[17][2] = {{0, 1},   {1, 1},   {12, 11}, {10, 11}, {16, 11}, {40, 33},
                                          {24, 11}, {20, 11}, {32, 11}, {80, 33}, {18, 11}, {15, 11},
                                          {64, 33}, {160, 99}, {4, 3},  {3, 2},   {2, 1}};

// The sequence parameters FFmpeg reports pictures with.
struct SequenceInfo {
	bool     valid        = false;
	uint32_t profile      = 0, level = 0;
	uint32_t width        = 0, height = 0; // cropped
	uint8_t  bit_depth    = 8;             // FFmpeg's 10 for 4:2:0 at 10 bits; any other format is converted to 8
	uint16_t sar_width    = 0, sar_height = 1;
	uint8_t  color_range  = 0, color_primaries = 2, color_trc = 2, color_space = 2;
	bool     reorder_set  = false; // the stream says how far it reorders
	uint32_t reorder      = 0;
	uint32_t log2_max_frame_num = 4;
	bool     frame_mbs_only     = true;
	bool     separate_planes    = false;
};

void SkipScalingList(Bits* b, int size) {
	int last = 8, next = 8;
	for (int j = 0; j < size; j++) {
		if (next != 0) {
			next = (last + b->Se() + 256) % 256;
		}
		last = next == 0 ? last : next;
	}
}

void SkipHrd(Bits* b) {
	const uint32_t count = b->Ue() + 1;
	b->U(8); // bit rate and CPB size scales
	for (uint32_t i = 0; i < count && i < 32; i++) {
		b->Ue();
		b->Ue();
		b->Flag();
	}
	b->U(20); // four delay lengths
}

// The H.264 sequence parameter set (7.3.2.1.1), with the VUI (E.1.1). False if it doesn't parse.
bool ParseAvcSps(const std::vector<uint8_t>& rbsp, uint32_t* id, SequenceInfo* s) {
	Bits           b(rbsp.data(), rbsp.size());
	const uint32_t profile_idc = b.U(8);
	b.U(8); // constraint flags
	const uint32_t level_idc = b.U(8);
	*id                      = b.Ue();
	uint32_t chroma_format = 1, depth_luma = 8;
	if (profile_idc == 100 || profile_idc == 110 || profile_idc == 122 || profile_idc == 244 || profile_idc == 44 ||
	    profile_idc == 83 || profile_idc == 86 || profile_idc == 118 || profile_idc == 128 || profile_idc == 138 ||
	    profile_idc == 139 || profile_idc == 134 || profile_idc == 135) {
		chroma_format = b.Ue();
		if (chroma_format == 3) {
			s->separate_planes = b.Flag();
		}
		depth_luma = b.Ue() + 8;
		b.Ue(); // chroma bit depth
		b.Flag();
		if (b.Flag()) { // seq_scaling_matrix_present_flag
			for (int i = 0; i < (chroma_format != 3 ? 8 : 12); i++) {
				if (b.Flag()) {
					SkipScalingList(&b, i < 6 ? 16 : 64);
				}
			}
		}
	}
	s->log2_max_frame_num = b.Ue() + 4;
	const uint32_t poc_type = b.Ue();
	if (poc_type == 0) {
		b.Ue();
	} else if (poc_type == 1) {
		b.Flag();
		b.Se();
		b.Se();
		const uint32_t cycle = b.Ue();
		for (uint32_t i = 0; i < cycle && i < 256; i++) {
			b.Se();
		}
	}
	b.Ue(); // max_num_ref_frames
	b.Flag();
	const uint32_t width_mbs  = b.Ue() + 1;
	const uint32_t height_mus = b.Ue() + 1;
	s->frame_mbs_only         = b.Flag();
	if (!s->frame_mbs_only) {
		b.Flag();
	}
	b.Flag(); // direct_8x8_inference_flag
	uint32_t crop[4] = {};
	if (b.Flag()) {
		for (auto& c: crop) {
			c = b.Ue();
		}
	}
	if (b.Flag()) { // vui_parameters_present_flag
		if (b.Flag()) {
			const uint32_t idc = b.U(8);
			if (idc < 17) {
				s->sar_width  = kPixelAspect[idc][0];
				s->sar_height = kPixelAspect[idc][1];
			} else if (idc == 255) {
				s->sar_width  = static_cast<uint16_t>(b.U(16));
				s->sar_height = static_cast<uint16_t>(b.U(16));
				if (s->sar_height == 0) {
					s->sar_height = 1; // as FFmpeg makes it
				}
			}
		}
		if (b.Flag()) {
			b.Flag();
		}
		if (b.Flag()) { // video_signal_type_present_flag
			b.U(3);
			s->color_range = b.Flag() ? 2 : 1;
			if (b.Flag()) {
				s->color_primaries = static_cast<uint8_t>(b.U(8));
				s->color_trc       = static_cast<uint8_t>(b.U(8));
				s->color_space     = static_cast<uint8_t>(b.U(8));
			}
		}
		if (b.Flag()) {
			b.Ue();
			b.Ue();
		}
		if (b.Flag()) { // timing
			b.U(32);
			b.U(32);
			b.Flag();
		}
		const bool nal_hrd = b.Flag();
		if (nal_hrd) {
			SkipHrd(&b);
		}
		const bool vcl_hrd = b.Flag();
		if (vcl_hrd) {
			SkipHrd(&b);
		}
		if (nal_hrd || vcl_hrd) {
			b.Flag();
		}
		b.Flag(); // pic_struct_present_flag
		if (b.Flag()) { // bitstream_restriction_flag
			b.Flag();
			for (int i = 0; i < 4; i++) {
				b.Ue();
			}
			s->reorder     = b.Ue();
			s->reorder_set = true;
			b.Ue();
		}
	}
	if (!b.Ok() || chroma_format > 3 || width_mbs > 1024 || height_mus > 1024) {
		return false;
	}
	const uint32_t sub_w  = chroma_format == 1 || chroma_format == 2 ? 2 : 1;
	const uint32_t sub_h  = chroma_format == 1 ? 2 : 1;
	const uint32_t unit_x = chroma_format == 0 || s->separate_planes ? 1 : sub_w;
	const uint32_t unit_y = (chroma_format == 0 || s->separate_planes ? 1 : sub_h) * (s->frame_mbs_only ? 1 : 2);
	const uint32_t width  = width_mbs * 16;
	const uint32_t height = height_mus * 16 * (s->frame_mbs_only ? 1 : 2);
	const uint64_t crop_x = uint64_t {unit_x} * (uint64_t {crop[0]} + crop[1]);
	const uint64_t crop_y = uint64_t {unit_y} * (uint64_t {crop[2]} + crop[3]);
	s->width              = crop_x < width ? width - static_cast<uint32_t>(crop_x) : width;
	s->height             = crop_y < height ? height - static_cast<uint32_t>(crop_y) : height;
	s->profile            = profile_idc;
	s->level              = level_idc;
	s->bit_depth          = depth_luma == 10 && chroma_format == 1 ? 10 : 8;
	s->valid              = true;
	return true;
}

// HEVC's profile_tier_level (7.3.3): the general profile and level.
void ParseHevcPtl(Bits* b, uint32_t sub_layers_minus1, uint32_t* profile, uint32_t* level) {
	b->U(3); // profile space, tier
	*profile = b->U(5);
	b->Skip(32 + 48);
	*level = b->U(8);
	bool profile_present[8] = {}, level_present[8] = {};
	for (uint32_t i = 0; i < sub_layers_minus1; i++) {
		profile_present[i] = b->Flag();
		level_present[i]   = b->Flag();
	}
	if (sub_layers_minus1 > 0) {
		b->Skip(2 * (8 - sub_layers_minus1));
	}
	for (uint32_t i = 0; i < sub_layers_minus1; i++) {
		b->Skip((profile_present[i] ? 88 : 0) + (level_present[i] ? 8 : 0));
	}
}

// The HEVC sequence parameter set (7.3.2.2), up to the reordering of its highest sub-layer.
bool ParseHevcSps(const std::vector<uint8_t>& rbsp, uint32_t* id, SequenceInfo* s) {
	Bits b(rbsp.data(), rbsp.size());
	b.U(4); // sps_video_parameter_set_id
	const uint32_t sub_layers_minus1 = b.U(3);
	b.Flag();
	if (sub_layers_minus1 > 6) {
		return false;
	}
	ParseHevcPtl(&b, sub_layers_minus1, &s->profile, &s->level);
	*id                          = b.Ue();
	const uint32_t chroma_format = b.Ue();
	if (chroma_format == 3) {
		s->separate_planes = b.Flag();
	}
	const uint32_t width  = b.Ue();
	const uint32_t height = b.Ue();
	uint32_t       win[4] = {};
	if (b.Flag()) { // conformance_window_flag
		for (auto& w: win) {
			w = b.Ue();
		}
	}
	const uint32_t depth_luma = b.Ue() + 8;
	b.Ue(); // chroma bit depth
	b.Ue(); // log2_max_pic_order_cnt_lsb_minus4
	const bool ordering_info = b.Flag();
	for (uint32_t i = ordering_info ? 0 : sub_layers_minus1; i <= sub_layers_minus1; i++) {
		b.Ue();
		s->reorder = b.Ue(); // the highest sub-layer's is kept
		b.Ue();
	}
	s->reorder_set = true;
	if (!b.Ok() || *id > 15 || chroma_format > 3 || width == 0 || height == 0 || width > 16888 || height > 16888) {
		return false;
	}
	const uint32_t sub_w  = (chroma_format == 1 || chroma_format == 2) && !s->separate_planes ? 2 : 1;
	const uint32_t sub_h  = chroma_format == 1 && !s->separate_planes ? 2 : 1;
	const uint64_t crop_x = uint64_t {sub_w} * (uint64_t {win[0]} + win[1]);
	const uint64_t crop_y = uint64_t {sub_h} * (uint64_t {win[2]} + win[3]);
	s->width              = crop_x < width ? width - static_cast<uint32_t>(crop_x) : width;
	s->height             = crop_y < height ? height - static_cast<uint32_t>(crop_y) : height;
	s->bit_depth          = depth_luma == 10 && chroma_format == 1 ? 10 : 8;
	s->valid              = true;
	return true;
}

// The pictures an access unit holds, each with the sequence information it was coded with.
struct ParsedPicture {
	SequenceInfo seq;
	bool         key_frame = false;
};

class StreamParser {
public:
	explicit StreamParser(uint32_t codec): m_codec(codec) {}

	// The pictures that start in `data`. False for data FFmpeg refuses.
	bool Parse(const uint8_t* data, size_t size, std::vector<ParsedPicture>* pictures) {
		switch (m_codec) {
			case kCodecAvc: return ParseAvc(data, size, pictures);
			case kCodecHevc: return ParseHevc(data, size, pictures);
			default: return ParseVp9(data, size, pictures);
		}
	}

	// avcodec_flush_buffers: parameter sets stay, references and pending fields go.
	void Flush() {
		m_pending_field = -1;
		m_vp9_refs      = {};
	}

private:
	bool ParseAvc(const uint8_t* data, size_t size, std::vector<ParsedPicture>* pictures) {
		bool refused = false;
		for (const Nal& nal: SplitAnnexB(data, size)) {
			if (nal.size < 2) {
				continue;
			}
			const uint32_t type = nal.data[0] & 0x1fu;
			if (type == 7) { // SPS
				SequenceInfo s;
				uint32_t     id = 0;
				if (ParseAvcSps(Rbsp(nal.data + 1, nal.size - 1, 4096), &id, &s) && id < m_avc_sps.size()) {
					m_avc_sps[id] = s;
				}
			} else if (type == 8) { // PPS: its id, then the SPS it uses
				const auto     rbsp = Rbsp(nal.data + 1, nal.size - 1, 16);
				Bits           b(rbsp.data(), rbsp.size());
				const uint32_t pps = b.Ue();
				const uint32_t sps = b.Ue();
				if (b.Ok() && pps < m_avc_pps.size() && sps < m_avc_sps.size()) {
					m_avc_pps[pps] = static_cast<int>(sps);
				}
			} else if (type == 1 || type == 5) { // a slice
				const auto     rbsp = Rbsp(nal.data + 1, nal.size - 1, 32);
				Bits           b(rbsp.data(), rbsp.size());
				const uint32_t first_mb = b.Ue();
				b.Ue(); // slice_type
				const uint32_t pps = b.Ue();
				if (!b.Ok() || pps >= m_avc_pps.size() || m_avc_pps[pps] < 0 ||
				    !m_avc_sps[static_cast<size_t>(m_avc_pps[pps])].valid) {
					refused = true; // "non-existing PPS referenced"
					continue;
				}
				const SequenceInfo& s = m_avc_sps[static_cast<size_t>(m_avc_pps[pps])];
				if (first_mb != 0) {
					continue;
				}
				if (s.separate_planes) {
					b.U(2);
				}
				b.U(static_cast<int>(s.log2_max_frame_num));
				if (!s.frame_mbs_only && b.Flag()) { // a field: the second of a pair completes the frame
					const int parity = b.Flag() ? 1 : 0;
					if (m_pending_field >= 0 && m_pending_field != parity) {
						m_pending_field = -1;
						continue;
					}
					m_pending_field = parity;
				} else {
					m_pending_field = -1;
				}
				pictures->push_back({s, type == 5});
			}
		}
		return !(refused && pictures->empty()); // FFmpeg's "no frame!"
	}

	bool ParseHevc(const uint8_t* data, size_t size, std::vector<ParsedPicture>* pictures) {
		bool refused = false;
		for (const Nal& nal: SplitAnnexB(data, size)) {
			if (nal.size < 3 || ((nal.data[0] & 1u) != 0 || (nal.data[1] >> 3u) != 0)) {
				continue; // only the base layer
			}
			const uint32_t type = (nal.data[0] >> 1u) & 0x3fu;
			if (type == 33) { // SPS
				SequenceInfo s;
				uint32_t     id = 0;
				if (ParseHevcSps(Rbsp(nal.data + 2, nal.size - 2, 4096), &id, &s)) {
					m_hevc_sps[id] = s;
				}
			} else if (type == 34) { // PPS
				const auto     rbsp = Rbsp(nal.data + 2, nal.size - 2, 16);
				Bits           b(rbsp.data(), rbsp.size());
				const uint32_t pps = b.Ue();
				const uint32_t sps = b.Ue();
				if (b.Ok() && pps < m_hevc_pps.size() && sps < m_hevc_sps.size()) {
					m_hevc_pps[pps] = static_cast<int>(sps);
				}
			} else if (type <= 21 && (type <= 9 || type >= 16)) { // a slice segment
				const auto rbsp     = Rbsp(nal.data + 2, nal.size - 2, 16);
				Bits       b(rbsp.data(), rbsp.size());
				const bool first    = b.Flag();
				const bool irap     = type >= 16;
				if (irap) {
					b.Flag(); // no_output_of_prior_pics_flag
				}
				const uint32_t pps = b.Ue();
				if (!b.Ok() || pps >= m_hevc_pps.size() || m_hevc_pps[pps] < 0 ||
				    !m_hevc_sps[static_cast<size_t>(m_hevc_pps[pps])].valid) {
					refused = true;
					continue;
				}
				if (first) {
					pictures->push_back({m_hevc_sps[static_cast<size_t>(m_hevc_pps[pps])], irap});
				}
			}
		}
		return !(refused && pictures->empty());
	}

	struct Vp9Ref {
		uint32_t width = 0, height = 0;
		bool     key       = false;
		uint8_t  bit_depth = 8;
	};

	// A VP9 packet: one frame, or a superframe (its index at the end) holding several.
	bool ParseVp9(const uint8_t* data, size_t size, std::vector<ParsedPicture>* pictures) {
		if (size == 0) {
			return false;
		}
		const uint8_t marker = data[size - 1];
		if ((marker & 0xe0u) == 0xc0u) {
			const uint32_t frames = (marker & 7u) + 1;
			const uint32_t bytes  = ((marker >> 3u) & 3u) + 1;
			const size_t   index  = 2 + size_t {bytes} * frames;
			if (size >= index && data[size - index] == marker) {
				const uint8_t* p      = data + size - index + 1;
				size_t         offset = 0;
				for (uint32_t f = 0; f < frames; f++) {
					uint32_t frame_size = 0;
					for (uint32_t i = 0; i < bytes; i++) {
						frame_size |= uint32_t {p[f * bytes + i]} << (8 * i);
					}
					if (frame_size > size - index - offset) {
						return false;
					}
					if (!ParseVp9Frame(data + offset, frame_size, pictures)) {
						return false;
					}
					offset += frame_size;
				}
				return true;
			}
		}
		return ParseVp9Frame(data, size, pictures);
	}

	// The uncompressed header of one frame (6.2): what it shows and the reference slots it refreshes.
	bool ParseVp9Frame(const uint8_t* data, size_t size, std::vector<ParsedPicture>* pictures) {
		Bits b(data, size);
		if (b.U(2) != 2) { // frame_marker
			return false;
		}
		uint32_t profile = b.U(1);
		profile |= b.U(1) << 1u;
		if (profile == 3) {
			b.Flag();
		}
		if (b.Flag()) { // show_existing_frame
			const Vp9Ref& ref = m_vp9_refs[b.U(3)];
			if (ref.width == 0) {
				return false;
			}
			pictures->push_back({Vp9Sequence(profile, ref.width, ref.height, ref.bit_depth), ref.key});
			return b.Ok();
		}
		const bool key        = !b.Flag(); // frame_type 0
		const bool show_frame = b.Flag();
		const bool error_res  = b.Flag();
		uint32_t   refresh    = 0xff;
		uint32_t   width = 0, height = 0;
		if (key) {
			if (b.U(24) != 0x498342 || !Vp9ColorConfig(&b, profile)) {
				return false;
			}
			width  = b.U(16) + 1;
			height = b.U(16) + 1;
		} else {
			const bool intra_only = show_frame ? false : b.Flag();
			if (!error_res) {
				b.U(2); // reset_frame_context
			}
			if (intra_only) {
				if (b.U(24) != 0x498342) {
					return false;
				}
				if (profile > 0) {
					if (!Vp9ColorConfig(&b, profile)) {
						return false;
					}
				} else {
					m_vp9_bit_depth = 8;
					m_vp9_range     = 0;
				}
				refresh = b.U(8);
				width   = b.U(16) + 1;
				height  = b.U(16) + 1;
			} else {
				refresh = b.U(8);
				uint32_t idx[3];
				for (auto& i: idx) {
					i = b.U(3);
					b.Flag(); // sign bias
				}
				bool found = false;
				for (const uint32_t i: idx) {
					if (b.Flag()) {
						if (m_vp9_refs[i].width == 0) {
							return false; // "Requested reference not available"
						}
						width  = m_vp9_refs[i].width;
						height = m_vp9_refs[i].height;
						found  = true;
						break;
					}
				}
				if (!found) {
					width  = b.U(16) + 1;
					height = b.U(16) + 1;
				}
				for (const uint32_t i: idx) {
					if (m_vp9_refs[i].width == 0) {
						return false;
					}
				}
			}
		}
		if (!b.Ok()) {
			return false;
		}
		for (uint32_t i = 0; i < 8; i++) {
			if ((refresh & (1u << i)) != 0) {
				m_vp9_refs[i] = {width, height, key, m_vp9_bit_depth};
			}
		}
		if (show_frame) {
			pictures->push_back({Vp9Sequence(profile, width, height, m_vp9_bit_depth), key});
		}
		return true;
	}

	bool Vp9ColorConfig(Bits* b, uint32_t profile) {
		uint32_t depth = 8;
		if (profile >= 2) {
			depth = b->Flag() ? 12 : 10;
		}
		const uint32_t color_space = b->U(3);
		bool           subsampled  = true;
		uint32_t       range       = 1;
		if (color_space != 7) { // not RGB
			range = b->U(1);
			if (profile == 1 || profile == 3) {
				subsampled = b->U(2) == 3;
				b->Flag();
			}
		} else if (profile == 1 || profile == 3) {
			subsampled = false;
			b->Flag();
		} else {
			return false; // RGB needs profile 1 or 3
		}
		m_vp9_bit_depth = depth == 10 && subsampled ? 10 : 8;
		m_vp9_range     = range;
		return true;
	}

	[[nodiscard]] SequenceInfo Vp9Sequence(uint32_t profile, uint32_t width, uint32_t height, uint8_t depth) const {
		SequenceInfo s;
		s.valid       = true;
		s.profile     = profile;
		s.width       = width;
		s.height      = height;
		s.bit_depth   = depth;
		s.color_range = m_vp9_range != 0 ? 2 : 1;
		s.reorder_set = true;
		return s;
	}

	uint32_t                     m_codec;
	std::array<SequenceInfo, 32> m_avc_sps {};
	std::array<int, 256>         m_avc_pps = MakeUnset<256>();
	std::array<SequenceInfo, 16> m_hevc_sps {};
	std::array<int, 64>          m_hevc_pps = MakeUnset<64>();
	int                          m_pending_field = -1;
	std::array<Vp9Ref, 8>        m_vp9_refs {};
	uint8_t                      m_vp9_bit_depth = 8;
	uint32_t                     m_vp9_range     = 0;

	template <size_t N>
	static std::array<int, N> MakeUnset() {
		std::array<int, N> a {};
		a.fill(-1);
		return a;
	}
};

// --- The decoder instance (videoDec2Decoder.cpp's Instance) ---

struct StoredPicture {
	const void* owner = nullptr;
	PictureInfo info;
};
std::unordered_map<uint64_t, StoredPicture> g_picture_infos; // by frame buffer

class Instance {
public:
	explicit Instance(const Config& config): m_config(config), m_parser(config.codec_type) {}
	~Instance() { ClearPictureMetadata(); }
	Instance(const Instance&)            = delete;
	Instance& operator=(const Instance&) = delete;

	[[nodiscard]] uint32_t CodecType() const { return m_config.codec_type; }

	Result Submit(const Input& input, uint32_t* produced) {
		*produced = 0;
		if (m_finalized) {
			return Result::ApiFail;
		}
		DrainFrames(nullptr);
		if (m_frames.size() >= m_config.max_pending_frames) {
			return Result::InputFull;
		}
		std::vector<uint8_t> data(static_cast<size_t>(std::min<uint64_t>(input.size, 64u << 20)));
		if (data.empty() || kyty_cpu_read(input.data, data.data(), data.size()) != 0) {
			return Result::AccessUnit;
		}
		std::vector<ParsedPicture> pictures;
		if (!m_parser.Parse(data.data(), data.size(), &pictures)) {
			return Result::AccessUnit;
		}
		for (const ParsedPicture& p: pictures) {
			AddPicture(p, input);
		}
		DrainFrames(produced);
		return Result::Ok;
	}

	Result Receive(const FrameBuffer& frame_buffer, Output* output) {
		*output = {};
		DrainFrames(nullptr);
		if (m_frames.empty()) {
			return Result::NoFrame;
		}
		const Result result = CopyFrame(m_frames.front(), frame_buffer, output);
		if (result != Result::Ok) {
			return result;
		}
		output->last_frame = m_finalized && m_eof && m_frames.size() == 1u;
		m_frames.pop_front();
		return Result::Ok;
	}

	Result Finalize() { return EndStream(); }

	Result Decode(const Input& input, const FrameBuffer& frame_buffer, Output* output) {
		*output           = {};
		uint32_t produced = 0;
		Result   result   = Submit(input, &produced);
		if (result == Result::InputFull) { // the combined API gives an output buffer with each access unit
			result = Receive(frame_buffer, output);
			if (result != Result::Ok) {
				return result;
			}
			return Submit(input, &produced);
		}
		if (result != Result::Ok) {
			return result;
		}
		result = Receive(frame_buffer, output);
		return result == Result::NoFrame ? Result::Ok : result;
	}

	Result Flush(const FrameBuffer& frame_buffer, Output* output) {
		const Result ended = EndStream(); // a full output queue defers the end of the stream
		if (ended != Result::Ok && ended != Result::InputFull) {
			return ended;
		}
		const Result result = Receive(frame_buffer, output);
		if (m_eof && m_frames.empty()) { // decoding resumes once the last frame is out
			RestartSequence();
		}
		return result == Result::NoFrame ? Result::Ok : result;
	}

	void Reset() {
		RestartSequence();
		m_frames.clear();
		ClearPictureMetadata();
	}

private:
	// A picture enters the decoder's display queue, which gives out the earliest once it holds
	// more than the stream reorders.
	void AddPicture(const ParsedPicture& p, const Input& input) {
		PictureInfo info;
		info.pts             = input.pts;
		info.dts             = input.dts;
		info.attached_data   = input.attached_data;
		info.codec_type      = m_config.codec_type;
		info.width           = p.seq.width;
		info.height          = p.seq.height;
		info.profile         = p.seq.profile;
		info.level           = p.seq.level;
		info.sar_width       = p.seq.sar_width;
		info.sar_height      = p.seq.sar_height;
		info.color_range     = p.seq.color_range;
		info.color_primaries = p.seq.color_primaries;
		info.color_trc       = p.seq.color_trc;
		info.color_space     = p.seq.color_space;
		info.bit_depth       = p.seq.bit_depth;
		info.key_frame       = p.key_frame;
		if (p.seq.reorder_set) {
			m_reorder = std::max(m_reorder, std::min<uint32_t>(p.seq.reorder, 16));
		} else if (info.pts != kTimestampInvalid && m_last_out_pts != kTimestampInvalid && info.pts < m_last_out_pts &&
		           m_reorder < 16) {
			m_reorder++; // it came out too early: hold one more
		}
		m_display.push_back(info);
		while (m_display.size() > m_reorder) {
			Bump();
		}
	}

	// Gives out the earliest picture of the display queue.
	void Bump() {
		auto first = m_display.begin();
		for (auto it = m_display.begin(); it != m_display.end(); ++it) {
			if (it->pts != kTimestampInvalid && first->pts != kTimestampInvalid && it->pts < first->pts) {
				first = it;
			}
		}
		if (first->pts != kTimestampInvalid) {
			m_last_out_pts = first->pts;
		}
		m_ready.push_back(*first);
		m_display.erase(first);
	}

	// Takes the decoder's finished pictures, as many as the pending queue holds.
	void DrainFrames(uint32_t* produced) {
		while (!m_eof && m_frames.size() < m_config.max_pending_frames) {
			if (m_ready.empty()) {
				if (!m_finalized) {
					return; // EAGAIN
				}
				m_eof = true; // AVERROR_EOF
				return;
			}
			m_frames.push_back(m_ready.front());
			m_ready.pop_front();
			if (produced != nullptr) {
				++*produced;
			}
		}
	}

	Result EndStream() {
		if (m_finalized) {
			return Result::Ok;
		}
		DrainFrames(nullptr);
		while (!m_display.empty()) {
			Bump();
		}
		m_finalized = true;
		DrainFrames(nullptr);
		return Result::Ok;
	}

	void RestartSequence() {
		m_display.clear();
		m_ready.clear();
		m_parser.Flush();
		m_last_out_pts = kTimestampInvalid;
		m_finalized = m_eof = false;
	}

	// The picture, black, in KytyPS5's layout: NV12 with a 256-byte pitch, 10-bit samples in the
	// low bits of 16-bit words.
	Result CopyFrame(const PictureInfo& picture, const FrameBuffer& frame_buffer, Output* output) {
		if (picture.width == 0 || picture.height == 0) {
			return Result::ApiFail;
		}
		if ((m_config.max_width > 0 && picture.width > static_cast<uint32_t>(m_config.max_width)) ||
		    (m_config.max_height > 0 && picture.height > static_cast<uint32_t>(m_config.max_height))) {
			return Result::OversizeDecode;
		}
		const uint32_t sample_size = picture.bit_depth > 8 ? 2u : 1u;
		const uint32_t width = picture.width, height = picture.height;
		const auto     pitch       = static_cast<uint32_t>(AlignUp(uint64_t {width} * sample_size, 256));
		const uint64_t chroma_rows = (uint64_t {height} + 1u) / 2u;
		const uint64_t required    = uint64_t {pitch} * height + uint64_t {pitch} * chroma_rows;
		if (required > frame_buffer.size) {
			return Result::FrameBufferSize;
		}
		const bool full_range = picture.color_range == 2;
		if (m_image.size() != required || m_image_width != width || m_image_height != height ||
		    m_image_depth != sample_size || m_image_full_range != full_range) {
			m_image.assign(static_cast<size_t>(required), 0);
			const uint32_t luma = full_range ? 0 : 16, chroma = 128;
			const uint32_t chroma_samples = (width + 1) / 2 * 2;
			for (uint64_t y = 0; y < height + chroma_rows; y++) {
				uint8_t*       row     = m_image.data() + y * pitch;
				const bool     is_luma = y < height;
				const uint32_t count   = is_luma ? width : std::min(chroma_samples, pitch / sample_size);
				const uint32_t value   = is_luma ? luma : chroma;
				for (uint32_t x = 0; x < count; x++) {
					if (sample_size == 1) {
						row[x] = static_cast<uint8_t>(value);
					} else {
						const auto v = static_cast<uint16_t>(value << 2u);
						std::memcpy(row + 2 * x, &v, 2);
					}
				}
			}
			m_image_width      = width;
			m_image_height     = height;
			m_image_depth      = sample_size;
			m_image_full_range = full_range;
		}
		if (!WriteBytes(frame_buffer.data, m_image.data(), m_image.size())) {
			return Result::ApiFail;
		}
		output->valid           = true;
		output->error_frame     = false;
		output->buffer_accepted = true;
		output->codec_type      = m_config.codec_type;
		output->width           = width;
		output->pitch           = pitch / sample_size;
		output->pitch_in_bytes  = pitch;
		output->height          = height;
		output->buffer          = frame_buffer.data;
		output->buffer_size     = frame_buffer.size;
		g_picture_infos[frame_buffer.data] = {this, picture};
		m_picture_buffers.insert(frame_buffer.data);
		return Result::Ok;
	}

	void ClearPictureMetadata() {
		for (const uint64_t buffer: m_picture_buffers) {
			const auto it = g_picture_infos.find(buffer);
			if (it != g_picture_infos.end() && it->second.owner == this) {
				g_picture_infos.erase(it);
			}
		}
		m_picture_buffers.clear();
	}

	Config                       m_config;
	StreamParser                 m_parser;
	std::deque<PictureInfo>      m_display; // decoded, waiting for their turn to be shown
	std::deque<PictureInfo>      m_ready;   // given out by the decoder, not yet taken
	std::deque<PictureInfo>      m_frames;  // KytyPS5's pending frames
	uint32_t                     m_reorder      = 0;
	uint64_t                     m_last_out_pts = kTimestampInvalid;
	bool                         m_finalized    = false;
	bool                         m_eof          = false;
	std::vector<uint8_t>         m_image;
	uint32_t                     m_image_width      = 0;
	uint32_t                     m_image_height     = 0;
	uint32_t                     m_image_depth      = 0;
	bool                         m_image_full_range = false;
	std::unordered_set<uint64_t> m_picture_buffers;
};

bool IsCodecSupported(uint32_t codec_type) {
	return codec_type == kCodecAvc || codec_type == kCodecHevc || codec_type == kCodecVp9;
}

std::unique_ptr<Instance> CreateInstance(const Config& config) {
	if (!IsCodecSupported(config.codec_type) || config.max_pending_frames < 2u) {
		return nullptr;
	}
	return std::make_unique<Instance>(config);
}

bool GetPictureInfo(uint64_t frame_buffer, PictureInfo* info) {
	const auto it = g_picture_infos.find(frame_buffer);
	if (it == g_picture_infos.end()) {
		return false;
	}
	*info = it->second.info;
	return true;
}

// The guest's input data and frame buffer structs, which both libraries share.
struct GuestInputData {
	uint64_t this_size, au_data, au_size, pts, dts, attached_data;
};
static_assert(sizeof(GuestInputData) == 48);

struct GuestMemoryInfo {
	uint64_t this_size, cpu_memory_size, cpu_memory, gpu_memory_size, gpu_memory, cpu_gpu_memory_size, cpu_gpu_memory,
	    max_frame_buffer_size;
	uint32_t frame_buffer_alignment, reserved0;
};
static_assert(sizeof(GuestMemoryInfo) == 72);

struct GuestComputeMemoryInfo {
	uint64_t this_size, cpu_gpu_memory_size, cpu_gpu_memory;
};
static_assert(sizeof(GuestComputeMemoryInfo) == 24);

struct GuestComputeConfigInfo {
	uint64_t this_size;
	uint16_t pipe_id, queue_id;
	uint8_t  check_memory_type, reserved0;
	uint16_t reserved1;
};
static_assert(sizeof(GuestComputeConfigInfo) == 16);

// ===================================================================================
// Vdecsw (src/libs/libVdecsw.cpp): the software H.264 decoder with separate input and output
// ===================================================================================

constexpr uint64_t VdFail(uint32_t error) {
	return 0x81510000u | error;
}
constexpr uint32_t kVdApiFail = 0x0100, kVdStructSize = 0x0101, kVdArgumentPointer = 0x0102,
                   kVdDecoderInstance = 0x0103, kVdMemorySize = 0x0104, kVdMemoryPointer = 0x0105,
                   kVdFrameBufferSize = 0x0106, kVdFrameBufferPointer = 0x0107, kVdFrameBufferAlignment = 0x0108,
                   kVdAccessUnitSize = 0x010d, kVdAccessUnitPointer = 0x010e, kVdOutputInfo = 0x010f,
                   kVdComputeQueue = 0x0110, kVdInputQueueFull = 0x0113, kVdOutputBufferFull = 0x0114,
                   kVdInputQueueEmpty = 0x0116, kVdDecodePending = 0x0117, kVdOutputBufferEmpty = 0x0118,
                   kVdConfigInfo = 0x0200, kVdComputePipeId = 0x0201, kVdComputeQueueId = 0x0202,
                   kVdResourceType = 0x0203, kVdCodecType = 0x0204, kVdInputQueueDepth = 0x0206,
                   kVdDpbFrameCount = 0x0209, kVdFrameWidthHeight = 0x020a, kVdExtraConfigInfo = 0x020b,
                   kVdAccessUnit = 0x0301, kVdOversizeDecode = 0x0302;

// KytyPS5 builds its State in the decoder's CPU memory and its ComputeQueue in the queue's memory.
constexpr uint64_t kVdStateSize        = 240; // sizeof(State) on x86-64
constexpr uint64_t kVdStateAlign       = 8;
constexpr uint64_t kVdComputeQueueSize = 8; // {uint16_t pipe, queue; uint32_t decoders}
constexpr uint64_t kVdComputeQueueAlign = 4;

struct VdConfigInfo {
	uint64_t this_size;
	uint32_t resource_type, codec_type, profile, max_level;
	int32_t  max_width, max_height, max_dpb_frames;
	uint32_t input_queue_depth;
	uint64_t compute_queue, cpu_affinity_mask;
	int32_t  cpu_thread_priority;
	uint8_t  optimize_progressive, check_memory_type, reserved0;
	int8_t   extra_dpb_frames;
	uint64_t extra_config;
	uint8_t  disable_sync_input;
	uint8_t  pad[3];
	uint32_t max_pending_sync;
};
static_assert(sizeof(VdConfigInfo) == 80);
static_assert(offsetof(VdConfigInfo, extra_dpb_frames) == 63);
static_assert(offsetof(VdConfigInfo, disable_sync_input) == 72);

struct VdInputResult {
	uint64_t this_size, decoded_au;
	uint32_t output_frame_count, reserved0;
};
static_assert(sizeof(VdInputResult) == 24);

struct VdFrameBuffer {
	uint64_t this_size, data, size;
};
static_assert(sizeof(VdFrameBuffer) == 24);

struct VdOutputInfo {
	uint64_t this_size;
	uint8_t  valid, last_frame, error_frame, picture_count;
	uint32_t codec_type, width, pitch, height;
	uint8_t  discarded_frame;
	uint8_t  pad[3];
	uint64_t frame_buffer, frame_buffer_size;
	uint32_t format, pitch_in_bytes;
};
static_assert(sizeof(VdOutputInfo) == 56);
static_assert(offsetof(VdOutputInfo, discarded_frame) == 28);
static_assert(offsetof(VdOutputInfo, frame_buffer) == 32);

struct VdState {
	VdConfigInfo                 config {};
	std::unique_ptr<Instance>    decoder;
	std::deque<VdInputResult>    completed_inputs;
	std::optional<VdFrameBuffer> output_buffer;
};
std::unordered_set<uint64_t>                          g_vd_queues;
std::unordered_map<uint64_t, std::unique_ptr<VdState>> g_vd_decoders;

uint64_t VdResult(Result result) {
	switch (result) {
		case Result::Ok: return kOk;
		case Result::ApiFail: return VdFail(kVdApiFail);
		case Result::AccessUnit: return VdFail(kVdAccessUnit);
		case Result::FrameBufferSize: return VdFail(kVdFrameBufferSize);
		case Result::OversizeDecode: return VdFail(kVdOversizeDecode);
		case Result::InputFull: return VdFail(kVdOutputBufferFull);
		case Result::NoFrame: return VdFail(kVdDecodePending);
	}
	return VdFail(kVdApiFail);
}

// ValidateConfig; `config` is read when it isn't null.
uint64_t VdValidateConfig(uint64_t addr, VdConfigInfo* config) {
	if (addr == 0) {
		return VdFail(kVdArgumentPointer);
	}
	ReadStruct(addr, config);
	if (config->this_size != sizeof(VdConfigInfo)) {
		return VdFail(kVdStructSize);
	}
	if (config->resource_type != 1) {
		return VdFail(kVdResourceType);
	}
	if (config->codec_type != 1) {
		return VdFail(kVdCodecType);
	}
	if (config->reserved0 != 0) {
		return VdFail(kVdConfigInfo);
	}
	if (config->extra_config != 0) {
		return VdFail(kVdExtraConfigInfo);
	}
	if (config->input_queue_depth < 1 || config->input_queue_depth > 8) {
		return VdFail(kVdInputQueueDepth);
	}
	if (config->max_dpb_frames < 1 || config->extra_dpb_frames < 0) {
		return VdFail(kVdDpbFrameCount);
	}
	if (config->max_width <= 0 || config->max_height <= 0) {
		return VdFail(kVdFrameWidthHeight);
	}
	return kOk;
}

// AVC output: 256-byte pitch, 16-line maximum height, and 4096 bytes of metadata.
uint64_t VdFrameSize(const VdConfigInfo& config) {
	const uint64_t pitch  = AlignUp(static_cast<uint64_t>(config.max_width), 256);
	const uint64_t height = AlignUp(static_cast<uint64_t>(config.max_height), 16);
	return pitch * height * 3 / 2 + 4096;
}

VdState* VdFind(uint64_t handle) {
	const auto it = g_vd_decoders.find(handle);
	return it != g_vd_decoders.end() ? it->second.get() : nullptr;
}

HLE(VdQueryComputeMemoryInfo) { // (ComputeMemoryInfo*)
	if (a[0] == 0) {
		return Ret(r, VdFail(kVdArgumentPointer));
	}
	if (Read64(a[0]) != sizeof(GuestComputeMemoryInfo)) {
		return Ret(r, VdFail(kVdStructSize));
	}
	Write64(a[0] + 8, kVdComputeQueueSize);
	return Ret(r, kOk);
}
HLE(VdAllocateComputeQueue) { // (const ComputeConfigInfo*, const ComputeMemoryInfo*, ComputeQueue** out)
	if (a[0] == 0 || a[1] == 0 || a[2] == 0) {
		return Ret(r, VdFail(kVdArgumentPointer));
	}
	GuestComputeConfigInfo config {};
	GuestComputeMemoryInfo memory {};
	ReadStruct(a[0], &config);
	ReadStruct(a[1], &memory);
	if (config.this_size != sizeof(config) || memory.this_size != sizeof(memory)) {
		return Ret(r, VdFail(kVdStructSize));
	}
	if (config.reserved0 != 0 || config.reserved1 != 0) {
		return Ret(r, VdFail(kVdConfigInfo));
	}
	if (config.pipe_id > 4) {
		return Ret(r, VdFail(kVdComputePipeId));
	}
	if (config.queue_id > 7) {
		return Ret(r, VdFail(kVdComputeQueueId));
	}
	if (memory.cpu_gpu_memory_size < kVdComputeQueueSize) {
		return Ret(r, VdFail(kVdMemorySize));
	}
	if (memory.cpu_gpu_memory == 0 || memory.cpu_gpu_memory % kVdComputeQueueAlign != 0) {
		return Ret(r, VdFail(kVdMemoryPointer));
	}
	for (const uint64_t queue: g_vd_queues) {
		const uint32_t ids = Read32(queue);
		if ((ids & 0xffffu) == config.pipe_id && (ids >> 16u) == config.queue_id) {
			return Ret(r, VdFail(kVdComputeQueue));
		}
		if (queue == memory.cpu_gpu_memory) {
			return Ret(r, VdFail(kVdComputeQueue));
		}
	}
	const uint32_t queue[2] = {config.pipe_id | (uint32_t {config.queue_id} << 16u), 0};
	if (!WriteBytes(memory.cpu_gpu_memory, queue, sizeof(queue))) {
		return Ret(r, VdFail(kVdMemoryPointer));
	}
	g_vd_queues.insert(memory.cpu_gpu_memory);
	Write64(a[2], memory.cpu_gpu_memory);
	return Ret(r, kOk);
}
HLE(VdReleaseComputeQueue) { // (ComputeQueue*)
	if (!g_vd_queues.contains(a[0]) || Read32(a[0] + 4) != 0) {
		return Ret(r, VdFail(kVdComputeQueue));
	}
	g_vd_queues.erase(a[0]);
	return Ret(r, kOk);
}
HLE(VdQueryDecoderMemoryInfo) { // (const ConfigInfo*, MemoryInfo*)
	VdConfigInfo config {};
	if (const uint64_t error = VdValidateConfig(a[0], &config); error != kOk) {
		return Ret(r, error);
	}
	if (a[1] == 0) {
		return Ret(r, VdFail(kVdArgumentPointer));
	}
	GuestMemoryInfo memory {};
	ReadStruct(a[1], &memory);
	if (memory.this_size != sizeof(memory)) {
		return Ret(r, VdFail(kVdStructSize));
	}
	memory.cpu_memory_size        = kVdStateSize;
	memory.gpu_memory_size        = 0; // the backend needs no guest GPU workspace
	memory.cpu_gpu_memory_size    = 0;
	memory.max_frame_buffer_size  = VdFrameSize(config);
	memory.frame_buffer_alignment = 256;
	memory.reserved0              = 0;
	WriteStruct(a[1], memory);
	return Ret(r, kOk);
}
HLE(VdCreateDecoder) { // (const ConfigInfo*, const MemoryInfo*, State** out)
	VdConfigInfo config {};
	if (const uint64_t error = VdValidateConfig(a[0], &config); error != kOk) {
		return Ret(r, error);
	}
	if (a[1] == 0 || a[2] == 0) {
		return Ret(r, VdFail(kVdArgumentPointer));
	}
	GuestMemoryInfo memory {};
	ReadStruct(a[1], &memory);
	if (memory.this_size != sizeof(memory)) {
		return Ret(r, VdFail(kVdStructSize));
	}
	if (memory.cpu_memory_size < kVdStateSize) {
		return Ret(r, VdFail(kVdMemorySize));
	}
	if (memory.cpu_memory == 0 || memory.cpu_memory % kVdStateAlign != 0) {
		return Ret(r, VdFail(kVdMemoryPointer));
	}
	if (!g_vd_queues.contains(config.compute_queue)) {
		return Ret(r, VdFail(kVdComputeQueue));
	}
	if (g_vd_decoders.contains(memory.cpu_memory)) {
		return Ret(r, VdFail(kVdMemoryPointer));
	}
	const uint32_t dpb     = static_cast<uint32_t>(config.max_dpb_frames) + static_cast<uint32_t>(config.extra_dpb_frames);
	auto           decoder = CreateInstance({config.codec_type, config.max_width, config.max_height, std::max(2u, dpb)});
	if (decoder == nullptr) {
		return Ret(r, VdFail(kVdApiFail));
	}
	auto state     = std::make_unique<VdState>();
	state->config  = config;
	state->decoder = std::move(decoder);
	g_vd_decoders.emplace(memory.cpu_memory, std::move(state));
	Write32(config.compute_queue + 4, Read32(config.compute_queue + 4) + 1);
	Write64(a[2], memory.cpu_memory);
	return Ret(r, kOk);
}
HLE(VdDeleteDecoder) { // (State*)
	const auto it = g_vd_decoders.find(a[0]);
	if (it == g_vd_decoders.end()) {
		return Ret(r, VdFail(kVdDecoderInstance));
	}
	const uint64_t queue = it->second->config.compute_queue;
	g_vd_decoders.erase(it);
	Write32(queue + 4, Read32(queue + 4) - 1);
	return Ret(r, kOk);
}
HLE(VdSetDecodeInput) { // (State*, const InputData*)
	VdState* state = VdFind(a[0]);
	if (state == nullptr) {
		return Ret(r, VdFail(kVdDecoderInstance));
	}
	if (a[1] == 0) {
		return Ret(r, VdFail(kVdArgumentPointer));
	}
	GuestInputData input {};
	ReadStruct(a[1], &input);
	if (input.this_size != sizeof(input)) {
		return Ret(r, VdFail(kVdStructSize));
	}
	if (input.au_data == 0) {
		return Ret(r, VdFail(kVdAccessUnitPointer));
	}
	if (input.au_size == 0) {
		return Ret(r, VdFail(kVdAccessUnitSize));
	}
	const auto& config = state->config;
	if (config.disable_sync_input == 0 &&
	    state->completed_inputs.size() >= uint64_t {config.input_queue_depth} + config.max_pending_sync) {
		return Ret(r, VdFail(kVdInputQueueFull));
	}
	uint32_t     produced = 0;
	const Result result =
	    state->decoder->Submit({input.au_data, input.au_size, input.pts, input.dts, input.attached_data}, &produced);
	if (result != Result::Ok) {
		return Ret(r, VdResult(result));
	}
	if (config.disable_sync_input == 0) {
		state->completed_inputs.push_back({sizeof(VdInputResult), input.au_data, produced, 0});
	}
	return Ret(r, kOk);
}
HLE(VdTrySyncDecodeInput) { // (State*, InputResult*)
	VdState* state = VdFind(a[0]);
	if (state == nullptr) {
		return Ret(r, VdFail(kVdDecoderInstance));
	}
	if (a[1] == 0) {
		return Ret(r, VdFail(kVdArgumentPointer));
	}
	if (Read64(a[1]) != sizeof(VdInputResult)) {
		return Ret(r, VdFail(kVdStructSize));
	}
	if (state->config.disable_sync_input != 0) {
		return Ret(r, VdFail(kVdApiFail));
	}
	if (state->completed_inputs.empty()) {
		return Ret(r, VdFail(kVdInputQueueEmpty));
	}
	WriteStruct(a[1], state->completed_inputs.front());
	state->completed_inputs.pop_front();
	return Ret(r, kOk);
}
HLE(VdSetDecodeOutput) { // (State*, FrameBuffer*)
	VdState* state = VdFind(a[0]);
	if (state == nullptr) {
		return Ret(r, VdFail(kVdDecoderInstance));
	}
	if (a[1] == 0) {
		return Ret(r, VdFail(kVdArgumentPointer));
	}
	VdFrameBuffer buffer {};
	ReadStruct(a[1], &buffer);
	if (buffer.this_size != sizeof(buffer)) {
		return Ret(r, VdFail(kVdStructSize));
	}
	if (buffer.data == 0) {
		return Ret(r, VdFail(kVdFrameBufferPointer));
	}
	if (buffer.data % 256 != 0) {
		return Ret(r, VdFail(kVdFrameBufferAlignment));
	}
	if (buffer.size < VdFrameSize(state->config)) {
		return Ret(r, VdFail(kVdFrameBufferSize));
	}
	if (state->output_buffer) {
		return Ret(r, VdFail(kVdOutputBufferFull));
	}
	state->output_buffer = buffer;
	return Ret(r, kOk);
}
HLE(VdTrySyncDecodeOutput) { // (State*, OutputInfo*)
	VdState* state = VdFind(a[0]);
	if (state == nullptr) {
		return Ret(r, VdFail(kVdDecoderInstance));
	}
	if (a[1] == 0) {
		return Ret(r, VdFail(kVdArgumentPointer));
	}
	if (Read64(a[1]) != sizeof(VdOutputInfo)) {
		return Ret(r, VdFail(kVdStructSize));
	}
	if (!state->output_buffer) {
		return Ret(r, VdFail(kVdOutputBufferEmpty));
	}
	const VdFrameBuffer& buffer = *state->output_buffer;
	Output               decoded {};
	const Result         result = state->decoder->Receive({buffer.data, buffer.size}, &decoded);
	if (result != Result::Ok) {
		return Ret(r, VdResult(result));
	}
	VdOutputInfo out {};
	out.this_size         = sizeof(out);
	out.valid             = 1;
	out.last_frame        = decoded.last_frame ? 1 : 0;
	out.error_frame       = decoded.error_frame ? 1 : 0;
	out.picture_count     = 1;
	out.codec_type        = decoded.codec_type;
	out.width             = decoded.width;
	out.pitch             = decoded.pitch;
	out.height            = decoded.height;
	out.frame_buffer      = decoded.buffer;
	out.frame_buffer_size = decoded.buffer_size;
	out.pitch_in_bytes    = decoded.pitch_in_bytes;
	WriteStruct(a[1], out);
	state->output_buffer.reset();
	return Ret(r, kOk);
}
HLE(VdFinalizeDecodeSequence) { // (State*)
	VdState* state = VdFind(a[0]);
	if (state == nullptr) {
		return Ret(r, VdFail(kVdDecoderInstance));
	}
	return Ret(r, VdResult(state->decoder->Finalize()));
}
HLE(VdResetDecoder) { // (State*)
	VdState* state = VdFind(a[0]);
	if (state == nullptr) {
		return Ret(r, VdFail(kVdDecoderInstance));
	}
	state->decoder->Reset();
	state->completed_inputs.clear();
	state->output_buffer.reset();
	return Ret(r, kOk);
}
HLE(VdGetAvcPictureInfo) { // (const OutputInfo*, AvcPictureInfo* first, AvcPictureInfo* second)
	if (a[0] == 0 || a[1] == 0) {
		return Ret(r, VdFail(kVdArgumentPointer));
	}
	VdOutputInfo output {};
	ReadStruct(a[0], &output);
	if (output.this_size != sizeof(output) || Read64(a[1]) != sizeof(AvcPictureInfo) ||
	    (a[2] != 0 && Read64(a[2]) != sizeof(AvcPictureInfo))) {
		return Ret(r, VdFail(kVdStructSize));
	}
	if (output.valid == 0 || output.codec_type != 1 || output.picture_count == 0) {
		return Ret(r, VdFail(kVdOutputInfo));
	}
	PictureInfo decoded;
	if (!GetPictureInfo(output.frame_buffer, &decoded) || decoded.codec_type != 1) {
		return Ret(r, VdFail(kVdOutputInfo));
	}
	WriteStruct(a[1], MakeAvcPictureInfo(decoded, sizeof(AvcPictureInfo)));
	if (a[2] != 0) {
		AvcPictureInfo second {};
		second.this_size = sizeof(second);
		WriteStruct(a[2], second);
	}
	return Ret(r, kOk);
}

// ===================================================================================
// Videodec2 (src/libs/libVideoDec2.cpp): H.264, HEVC and VP9, an access unit in and a picture out
// ===================================================================================

constexpr uint64_t kV2ApiFail            = 0x811d0100u;
constexpr uint64_t kV2StructSize         = 0x811d0101u;
constexpr uint64_t kV2ArgumentPointer    = 0x811d0102u;
constexpr uint64_t kV2DecoderInstance    = 0x811d0103u;
constexpr uint64_t kV2MemorySize         = 0x811d0104u;
constexpr uint64_t kV2MemoryPointer      = 0x811d0105u;
constexpr uint64_t kV2FrameBufferSize    = 0x811d0106u;
constexpr uint64_t kV2FrameBufferPointer = 0x811d0107u;
constexpr uint64_t kV2AccessUnitSize     = 0x811d010du;
constexpr uint64_t kV2AccessUnitPointer  = 0x811d010eu;
constexpr uint64_t kV2OutputInfo         = 0x811d010fu;
constexpr uint64_t kV2ComputeQueue       = 0x811d0110u;
constexpr uint64_t kV2ConfigInfo         = 0x811d0200u;
constexpr uint64_t kV2ComputePipeId      = 0x811d0201u;
constexpr uint64_t kV2ComputeQueueId     = 0x811d0202u;
constexpr uint64_t kV2ResourceType       = 0x811d0203u;
constexpr uint64_t kV2CodecType          = 0x811d0204u;
constexpr uint64_t kV2InputQueueDepth    = 0x811d0206u;
constexpr uint64_t kV2DpbFrameCount      = 0x811d0209u;
constexpr uint64_t kV2FrameWidthHeight   = 0x811d020au;
constexpr uint64_t kV2AccessUnit         = 0x811d0301u;
constexpr uint64_t kV2OversizeDecode     = 0x811d0302u;

constexpr uint32_t kV2HevcProfileMain10 = 2;
constexpr uint32_t kV2Vp9Profile2       = 2;
constexpr uint64_t kV2MinMemorySize     = 16ull << 20;
constexpr uint64_t kV2ComputeMemorySize = 0x495300;

struct V2ConfigInfo {
	uint64_t this_size;
	uint32_t resource_type, codec_type, profile, max_level;
	int32_t  max_frame_width, max_frame_height, max_dpb_frame_count;
	uint32_t decode_input_queue_depth;
	uint64_t compute_queue, cpu_affinity_mask;
	int32_t  cpu_thread_priority;
	uint8_t  optimize_progressive_video, check_memory_type, reserved0, reserved1;
	uint64_t extra_config_info;
};
static_assert(sizeof(V2ConfigInfo) == 72);

struct V2OutputInfo {
	uint64_t this_size;
	uint8_t  is_valid, is_error_frame, picture_count, is_discarded_frame;
	uint32_t codec_type, frame_width, frame_pitch, frame_height;
	uint32_t pad;
	uint64_t frame_buffer, frame_buffer_size;
	uint32_t frame_format, frame_pitch_in_bytes;
};
static_assert(sizeof(V2OutputInfo) == 56);

struct V2FrameBuffer {
	uint64_t this_size, frame_buffer, frame_buffer_size;
	uint8_t  is_accepted;
	uint8_t  pad[7];
};
static_assert(sizeof(V2FrameBuffer) == 32);

std::unordered_map<uint64_t, std::unique_ptr<Instance>> g_v2_decoders; // by handle

bool V2OutputInfoSizeValid(uint64_t size) {
	return size == sizeof(V2OutputInfo) || (size | 8u) == sizeof(V2OutputInfo);
}

Instance* V2Find(uint64_t handle) {
	const auto it = g_v2_decoders.find(handle);
	return it != g_v2_decoders.end() ? it->second.get() : nullptr;
}

uint64_t V2Result(Result result) {
	switch (result) {
		case Result::Ok: return kOk;
		case Result::InputFull:
		case Result::NoFrame:
		case Result::ApiFail: return kV2ApiFail;
		case Result::AccessUnit: return kV2AccessUnit;
		case Result::FrameBufferSize: return kV2FrameBufferSize;
		case Result::OversizeDecode: return kV2OversizeDecode;
	}
	return kV2ApiFail;
}

// FillNoPictureOutput, then ApplyDecodedOutput: the output info as it goes back to the guest.
void V2WriteOutput(uint64_t info_addr, V2OutputInfo info, const V2FrameBuffer& frame_buffer, uint32_t codec_type,
                   const Output& decoded) {
	info.is_valid           = 0;
	info.is_error_frame     = 0;
	info.picture_count      = 0;
	info.is_discarded_frame = 0;
	info.codec_type         = codec_type;
	info.frame_width        = 0;
	info.frame_pitch        = 0;
	info.frame_height       = 0;
	info.frame_buffer       = frame_buffer.frame_buffer;
	info.frame_buffer_size  = frame_buffer.frame_buffer_size;
	const bool full         = info.this_size == sizeof(V2OutputInfo);
	if (full) {
		info.frame_format         = 0;
		info.frame_pitch_in_bytes = 0;
	}
	if (decoded.valid) {
		info.is_valid          = 1;
		info.is_error_frame    = decoded.error_frame ? 1 : 0;
		info.picture_count     = 1;
		info.codec_type        = decoded.codec_type;
		info.frame_width       = decoded.width;
		info.frame_pitch       = decoded.pitch;
		info.frame_height      = decoded.height;
		info.frame_buffer      = decoded.buffer;
		info.frame_buffer_size = decoded.buffer_size;
		if (full) {
			info.frame_pitch_in_bytes = decoded.pitch_in_bytes;
		}
	}
	WriteBytes(info_addr, &info, full ? sizeof(info) : 48);
}

uint64_t V2ValidateConfig(const V2ConfigInfo& config, bool require_compute_queue) {
	if (config.resource_type != 1) {
		return kV2ResourceType;
	}
	if (!IsCodecSupported(config.codec_type)) {
		return kV2CodecType;
	}
	if (config.reserved0 != 0 || config.reserved1 != 0) {
		return kV2ConfigInfo;
	}
	if (config.decode_input_queue_depth == 0) {
		return kV2InputQueueDepth;
	}
	if (config.max_dpb_frame_count < -1 || config.max_dpb_frame_count == 0) {
		return kV2DpbFrameCount;
	}
	if (config.max_frame_width < -1 || config.max_frame_height < -1 || config.max_frame_width == 0 ||
	    config.max_frame_height == 0) {
		return kV2FrameWidthHeight;
	}
	if (require_compute_queue && config.compute_queue == 0) {
		return kV2ComputeQueue;
	}
	return kOk;
}

// Without extra configuration, the 10-bit profiles decode at 10 bits.
bool V2HasTenBitOutput(const V2ConfigInfo& config) {
	if (config.codec_type == kCodecVp9) {
		return config.extra_config_info != 0 ? static_cast<int8_t>(Read32(config.extra_config_info + 8) & 0xffu) > 8
		                                     : config.profile == kV2Vp9Profile2;
	}
	if (config.codec_type != kCodecHevc || config.profile != kV2HevcProfileMain10) {
		return false;
	}
	if (config.extra_config_info == 0) {
		return true;
	}
	const uint32_t depths = Read32(config.extra_config_info + 12); // max_bit_depth_luma, max_bit_depth_chroma
	return (depths & 0xffu) != 8 || ((depths >> 8u) & 0xffu) != 8;
}

// Semi-planar output with a 256-byte pitch, 2 bytes per 10-bit sample and the height aligned to
// 16 lines (64 for VP9), then 4096 bytes of picture information (8192 for VP9).
uint64_t V2FrameBufferSize(const V2ConfigInfo& config) {
	if (config.max_frame_width <= 0 || config.max_frame_height <= 0) {
		return kV2MinMemorySize;
	}
	const auto width  = static_cast<uint64_t>(config.max_frame_width);
	const auto height = static_cast<uint64_t>(config.max_frame_height);
	const bool vp9    = config.codec_type == kCodecVp9;
	const auto pitch  = AlignUp(V2HasTenBitOutput(config) ? 2 * width : width, 256);
	return pitch * AlignUp(height, vp9 ? 64 : 16) * 3 / 2 + (vp9 ? 8192 : 4096);
}

HLE(V2QueryComputeMemoryInfo) { // (ComputeMemoryInfo*)
	if (a[0] == 0) {
		return Ret(r, kV2ArgumentPointer);
	}
	if (Read64(a[0]) != sizeof(GuestComputeMemoryInfo)) {
		return Ret(r, kV2StructSize);
	}
	Write64(a[0] + 8, kV2ComputeMemorySize);
	Write64(a[0] + 16, 0);
	return Ret(r, kOk);
}
HLE(V2AllocateComputeQueue) { // (const ComputeConfigInfo*, const ComputeMemoryInfo*, ComputeQueue* out)
	if (a[0] == 0 || a[1] == 0 || a[2] == 0) {
		return Ret(r, kV2ArgumentPointer);
	}
	GuestComputeConfigInfo config {};
	GuestComputeMemoryInfo memory {};
	ReadStruct(a[0], &config);
	ReadStruct(a[1], &memory);
	if (config.this_size != sizeof(config) || memory.this_size != sizeof(memory)) {
		return Ret(r, kV2StructSize);
	}
	if (config.reserved0 != 0 || config.reserved1 != 0) {
		return Ret(r, kV2ConfigInfo);
	}
	if (config.pipe_id > 4) {
		return Ret(r, kV2ComputePipeId);
	}
	if (config.queue_id > 7) {
		return Ret(r, kV2ComputeQueueId);
	}
	if (memory.cpu_gpu_memory_size < kV2ComputeMemorySize) {
		return Ret(r, kV2MemorySize);
	}
	if (memory.cpu_gpu_memory == 0) {
		return Ret(r, kV2MemoryPointer);
	}
	Write64(a[2], memory.cpu_gpu_memory);
	return Ret(r, kOk);
}
HLE(V2ReleaseComputeQueue) { // (ComputeQueue)
	return Ret(r, a[0] != 0 ? kOk : kV2ComputeQueueId);
}
HLE(V2QueryDecoderMemoryInfo) { // (const ConfigInfo*, MemoryInfo*)
	if (a[0] == 0 || a[1] == 0) {
		return Ret(r, kV2ArgumentPointer);
	}
	V2ConfigInfo    config {};
	GuestMemoryInfo memory {};
	ReadStruct(a[0], &config);
	ReadStruct(a[1], &memory);
	if (config.this_size != sizeof(config) || memory.this_size != sizeof(memory)) {
		return Ret(r, kV2StructSize);
	}
	if (const uint64_t error = V2ValidateConfig(config, false); error != kOk) {
		return Ret(r, error);
	}
	memory.cpu_memory_size        = kV2MinMemorySize;
	memory.cpu_memory             = 0;
	memory.gpu_memory_size        = kV2MinMemorySize;
	memory.gpu_memory             = 0;
	memory.cpu_gpu_memory_size    = kV2MinMemorySize;
	memory.cpu_gpu_memory         = 0;
	memory.max_frame_buffer_size  = V2FrameBufferSize(config);
	memory.frame_buffer_alignment = 0x100;
	memory.reserved0              = 0;
	WriteStruct(a[1], memory);
	return Ret(r, kOk);
}
HLE(V2CreateDecoder) { // (const ConfigInfo*, const MemoryInfo*, Decoder* out)
	if (a[0] == 0 || a[1] == 0 || a[2] == 0) {
		return Ret(r, kV2ArgumentPointer);
	}
	V2ConfigInfo    config {};
	GuestMemoryInfo memory {};
	ReadStruct(a[0], &config);
	ReadStruct(a[1], &memory);
	if (config.this_size != sizeof(config) || memory.this_size != sizeof(memory)) {
		return Ret(r, kV2StructSize);
	}
	if (const uint64_t error = V2ValidateConfig(config, true); error != kOk) {
		return Ret(r, error);
	}
	if (memory.cpu_memory_size < kV2MinMemorySize || memory.gpu_memory_size < kV2MinMemorySize ||
	    memory.cpu_gpu_memory_size < kV2MinMemorySize || memory.max_frame_buffer_size < V2FrameBufferSize(config)) {
		return Ret(r, kV2MemorySize);
	}
	if (memory.cpu_memory == 0 || memory.gpu_memory == 0 || memory.cpu_gpu_memory == 0) {
		return Ret(r, kV2MemoryPointer);
	}
	auto           decoder = CreateInstance({config.codec_type, config.max_frame_width, config.max_frame_height});
	const uint64_t handle  = decoder != nullptr ? AllocObject(64) : 0; // KytyPS5's handle is its decoder object
	if (handle == 0) {
		return Ret(r, kV2ApiFail);
	}
	g_v2_decoders.emplace(handle, std::move(decoder));
	Write64(a[2], handle);
	return Ret(r, kOk);
}
HLE(V2DeleteDecoder) { // (Decoder)
	return Ret(r, g_v2_decoders.erase(a[0]) != 0 ? kOk : kV2DecoderInstance);
}
// Reads the frame buffer and output info, as Decode and Flush check them. kOk or an error.
uint64_t V2ReadOutputArgs(uint64_t fb_addr, uint64_t info_addr, V2FrameBuffer* frame_buffer, V2OutputInfo* info) {
	ReadStruct(fb_addr, frame_buffer);
	ReadStruct(info_addr, info);
	if (frame_buffer->this_size != sizeof(V2FrameBuffer) || !V2OutputInfoSizeValid(info->this_size)) {
		return kV2StructSize;
	}
	return kOk;
}
HLE(V2Decode) { // (Decoder, const InputData*, FrameBuffer*, OutputInfo*)
	Instance* decoder = V2Find(a[0]);
	if (decoder == nullptr) {
		return Ret(r, kV2DecoderInstance);
	}
	if (a[1] == 0 || a[2] == 0 || a[3] == 0) {
		return Ret(r, kV2ArgumentPointer);
	}
	GuestInputData input {};
	V2FrameBuffer  frame_buffer {};
	V2OutputInfo   info {};
	ReadStruct(a[1], &input);
	const uint64_t sizes = V2ReadOutputArgs(a[2], a[3], &frame_buffer, &info);
	if (input.this_size != sizeof(input) || sizes != kOk) {
		return Ret(r, kV2StructSize);
	}
	if (input.au_size == 0) {
		return Ret(r, kV2AccessUnitSize);
	}
	if (input.au_data == 0) {
		return Ret(r, kV2AccessUnitPointer);
	}
	if (frame_buffer.frame_buffer_size == 0) {
		return Ret(r, kV2FrameBufferSize);
	}
	if (frame_buffer.frame_buffer == 0) {
		return Ret(r, kV2FrameBufferPointer);
	}
	Output       decoded {};
	const Result result = decoder->Decode({input.au_data, input.au_size, input.pts, input.dts, input.attached_data},
	                                      {frame_buffer.frame_buffer, frame_buffer.frame_buffer_size}, &decoded);
	const uint8_t accepted = decoded.buffer_accepted ? 1 : 0;
	WriteBytes(a[2] + offsetof(V2FrameBuffer, is_accepted), &accepted, 1);
	V2WriteOutput(a[3], info, frame_buffer, decoder->CodecType(), decoded);
	return Ret(r, V2Result(result));
}
HLE(V2Flush) { // (Decoder, FrameBuffer*, OutputInfo*)
	Instance* decoder = V2Find(a[0]);
	if (decoder == nullptr) {
		return Ret(r, kV2DecoderInstance);
	}
	if (a[1] == 0 || a[2] == 0) {
		return Ret(r, kV2ArgumentPointer);
	}
	V2FrameBuffer frame_buffer {};
	V2OutputInfo  info {};
	if (const uint64_t error = V2ReadOutputArgs(a[1], a[2], &frame_buffer, &info); error != kOk) {
		return Ret(r, error);
	}
	if (frame_buffer.frame_buffer_size == 0) {
		return Ret(r, kV2FrameBufferSize);
	}
	if (frame_buffer.frame_buffer == 0) {
		return Ret(r, kV2FrameBufferPointer);
	}
	Output       decoded {};
	const Result result = decoder->Flush({frame_buffer.frame_buffer, frame_buffer.frame_buffer_size}, &decoded);
	const uint8_t accepted = decoded.buffer_accepted ? 1 : 0;
	WriteBytes(a[1] + offsetof(V2FrameBuffer, is_accepted), &accepted, 1);
	V2WriteOutput(a[2], info, frame_buffer, decoder->CodecType(), decoded);
	return Ret(r, V2Result(result));
}
HLE(V2Reset) { // (Decoder)
	Instance* decoder = V2Find(a[0]);
	if (decoder == nullptr) {
		return Ret(r, kV2DecoderInstance);
	}
	decoder->Reset();
	return Ret(r, kOk);
}
// The fields every picture information struct starts with: its size, whether it's valid, then
// the timestamps and attached data. kOk, or STRUCT_SIZE for a size out of 40 to 256.
uint64_t V2FillCommon(uint64_t dest, const PictureInfo& decoded, bool valid) {
	const uint64_t size = Read64(dest);
	if (size < 40 || size > 256) {
		return kV2StructSize;
	}
	std::vector<uint8_t> bytes(static_cast<size_t>(size - 8), 0);
	bytes[0] = valid ? 1 : 0;
	if (valid) {
		std::memcpy(bytes.data() + 8, &decoded.pts, 8);
		std::memcpy(bytes.data() + 16, &decoded.dts, 8);
		std::memcpy(bytes.data() + 24, &decoded.attached_data, 8);
	}
	WriteBytes(dest + 8, bytes.data(), bytes.size());
	return kOk;
}
HLE(V2GetPictureInfo) { // (const OutputInfo*, void* first picture info, void* second picture info)
	if (a[0] == 0 || a[1] == 0) {
		return Ret(r, kV2ArgumentPointer);
	}
	V2OutputInfo info {};
	ReadStruct(a[0], &info);
	if (!V2OutputInfoSizeValid(info.this_size)) {
		return Ret(r, kV2StructSize);
	}
	if (info.is_valid == 0 || info.picture_count == 0 || info.frame_buffer == 0) {
		return Ret(r, kV2OutputInfo);
	}
	PictureInfo decoded;
	if (!GetPictureInfo(info.frame_buffer, &decoded) || decoded.codec_type != info.codec_type) {
		return Ret(r, kV2OutputInfo);
	}
	if (info.codec_type == kCodecAvc) {
		const uint64_t requested = Read64(a[1]);
		if (requested != sizeof(AvcPictureInfo) && (requested | 16u) != sizeof(AvcPictureInfo)) {
			return Ret(r, kV2StructSize);
		}
		const AvcPictureInfo picture = MakeAvcPictureInfo(decoded, requested);
		WriteBytes(a[1], &picture, requested);
	} else if (info.codec_type == kCodecVp9) {
		if (Read64(a[1]) != sizeof(Vp9PictureInfo)) {
			return Ret(r, kV2StructSize);
		}
		WriteStruct(a[1], MakeVp9PictureInfo(decoded));
	} else { // HEVC: the common fields, then the size and bit depths
		if (const uint64_t error = V2FillCommon(a[1], decoded, true); error != kOk) {
			return Ret(r, error);
		}
		if (Read64(a[1]) >= 56) {
			const uint32_t size[2]  = {decoded.width, decoded.height};
			const uint8_t  depth[2] = {static_cast<uint8_t>(decoded.bit_depth - 8),
			                           static_cast<uint8_t>(decoded.bit_depth - 8)};
			WriteBytes(a[1] + 40, size, sizeof(size));
			WriteBytes(a[1] + 48, depth, sizeof(depth));
		}
	}
	if (a[2] != 0) {
		if (const uint64_t error = V2FillCommon(a[2], decoded, false); error != kOk) {
			return Ret(r, error);
		}
	}
	return Ret(r, kOk);
}

} // namespace

// The NIDs, as KytyPS5 registers them (src/libs/libVdecsw.cpp, src/libs/libVideoDec2.cpp).
const HandlerTable& VideoDecTable() {
	static const HandlerTable table = {
	    // Vdecsw
	    {"0moTubWCsTM", VdQueryComputeMemoryInfo},
	    {"hIgrg5h4V6s", VdAllocateComputeQueue},
	    {"A+2M7EivuOU", VdQueryDecoderMemoryInfo},
	    {"+L5ArV1tPGA", VdCreateDecoder},
	    {"ecUtPX+dBYk", VdDeleteDecoder},
	    {"fX-zOOefbbs", VdReleaseComputeQueue},
	    {"aqMiF0AgUYI", VdSetDecodeInput},
	    {"veb-YBrOqo0", VdResetDecoder},
	    {"kMBw37oH8nI", VdTrySyncDecodeOutput},
	    {"rgtMCOpyBSc", VdSetDecodeOutput},
	    {"ihNT-uuEAr4", VdGetAvcPictureInfo},
	    {"5Y6nZqIZvBg", VdFinalizeDecodeSequence},
	    {"l4sQYy5wPkc", VdTrySyncDecodeInput},
	    // Videodec2
	    {"RnDibcGCPKw", V2QueryComputeMemoryInfo},
	    {"eD+X2SmxUt4", V2AllocateComputeQueue},
	    {"UvtA3FAiF4Y", V2ReleaseComputeQueue},
	    {"qqMCwlULR+E", V2QueryDecoderMemoryInfo},
	    {"CNNRoRYd8XI", V2CreateDecoder},
	    {"jwImxXRGSKA", V2DeleteDecoder},
	    {"852F5+q6+iM", V2Decode},
	    {"l1hXwscLuCY", V2Flush},
	    {"wJXikG6QFN8", V2Reset},
	    {"NtXRa3dRzU0", V2GetPictureInfo},
	    {"kjrLbcyhEiw", V2GetPictureInfo},
	};
	return table;
}

void ResetVideoDec() {
	g_vd_decoders.clear();
	g_vd_queues.clear();
	g_v2_decoders.clear();
	g_picture_infos.clear();
}

} // namespace WebHle
