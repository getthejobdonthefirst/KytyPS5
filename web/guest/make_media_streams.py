#!/usr/bin/env python3
"""Writes media_streams.h for media_test.c: small H.264, HEVC and VP9 streams cut into the access
units a game hands the video decoders, with what FFmpeg (ffprobe) reports about them.

The streams come from FFmpeg's encoders (libx264, libx265, libvpx-vp9), so this needs ffmpeg and
ffprobe; the header it writes is kept in the repository, so building the test doesn't.

  python3 make_media_streams.py            # writes media_streams.h next to this script
"""

import json
import os
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def run(*args):
    subprocess.run(args, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def probe(path, *what):
    out = subprocess.run(["ffprobe", "-v", "error", *what, "-of", "json", path], check=True,
                         capture_output=True).stdout
    return json.loads(out)


def split_on_aud(data, is_aud):
    """Offsets of the access units of an Annex B stream that starts each one with an AUD."""
    starts = []
    i = 0
    while i + 4 <= len(data):
        if data[i] == 0 and data[i + 1] == 0 and data[i + 2] == 1:
            nal = i + 3
            begin = i - 1 if i > 0 and data[i - 1] == 0 else i
            if is_aud(data[nal:nal + 2]):
                starts.append(begin)
            i = nal
            continue
        i += 1
    return [(s, (starts[k + 1] if k + 1 < len(starts) else len(data)) - s) for k, s in enumerate(starts)]


def display_order(path, units):
    """The display index of each access unit (in decode order) and the key flag of each picture."""
    frames = probe(path, "-show_frames", "-show_entries", "frame=pkt_pos,key_frame")["frames"]
    display = [None] * len(units)
    keys = []
    for index, frame in enumerate(frames):
        pos = int(frame["pkt_pos"])
        unit = next(k for k, (o, n) in enumerate(units) if o <= pos < o + n)
        assert display[unit] is None, "two pictures from one access unit"
        display[unit] = index
        keys.append(int(frame["key_frame"]))
    assert None not in display, "an access unit without a picture"
    return display, keys


def ivf_packets(data):
    header = struct.unpack("<H", data[6:8])[0]
    pos, packets = header, []
    while pos + 12 <= len(data):
        size, _pts = struct.unpack("<IQ", data[pos:pos + 12])
        packets.append(data[pos + 12:pos + 12 + size])
        pos += 12 + size
    return packets


def write_ivf(path, packets, width, height):
    with open(path, "wb") as f:
        f.write(b"DKIF" + struct.pack("<HHIHHIIII", 0, 32, 0x30395056, width, height, 30, 1, len(packets), 0))
        for i, packet in enumerate(packets):
            f.write(struct.pack("<IQ", len(packet), i) + packet)


def c_bytes(name, data):
    lines = []
    for i in range(0, len(data), 24):
        lines.append("\t" + "".join("0x%02x," % b for b in data[i:i + 24]))
    return "static const u8 %s[%d] = {\n%s\n};\n" % (name, len(data), "\n".join(lines))


def c_u32(name, values):
    return "static const u32 %s[%d] = {%s};\n" % (name, len(values), ", ".join(str(v) for v in values))


def main():
    tmp = tempfile.mkdtemp()
    avc, hevc, vp9 = (os.path.join(tmp, n) for n in ("avc.h264", "hevc.h265", "vp9.ivf"))
    # H.264 High, 176x100 (cropped from 176x112), a 4:3 sample aspect ratio, BT.709, B-frames and
    # a second IDR picture.
    run("ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=size=176x100:rate=30", "-frames:v", "10",
        "-vf", "setsar=4/3", "-c:v", "libx264", "-preset", "veryfast", "-profile:v", "high",
        "-pix_fmt", "yuv420p", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
        "-color_range", "tv", "-x264-params",
        "aud=1:keyint=6:min-keyint=6:scenecut=0:bframes=2:b-pyramid=none:b-adapt=0:crf=40", "-f", "h264", avc)
    # HEVC Main 10, 160x90 (cropped from 160x96), B-frames.
    run("ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=size=160x90:rate=30", "-frames:v", "8",
        "-c:v", "libx265", "-pix_fmt", "yuv420p10le", "-x265-params",
        "log-level=error:aud=1:keyint=8:bframes=2:b-adapt=0:crf=40:repeat-headers=1", "-f", "hevc", hevc)
    # VP9 profile 0, 130x74, two passes so that it has hidden alternate reference frames, which
    # libvpx sends in superframes.
    source = "testsrc2=size=130x74:rate=30:duration=0.6667"
    common = ["-pix_fmt", "yuv420p", "-c:v", "libvpx-vp9", "-b:v", "40k", "-passlogfile",
              os.path.join(tmp, "pass"), "-deadline", "good", "-cpu-used", "4", "-auto-alt-ref", "1",
              "-lag-in-frames", "25"]
    run("ffmpeg", "-y", "-f", "lavfi", "-i", source, *common, "-pass", "1", "-f", "null", os.devnull)
    run("ffmpeg", "-y", "-f", "lavfi", "-i", source, *common, "-pass", "2", vp9)

    out = ["// Written by make_media_streams.py from FFmpeg's encoders; media_test.c checks the video",
           "// decoders with these streams and what ffprobe reports about them.", ""]

    # H.264
    data = open(avc, "rb").read()
    units = split_on_aud(data, lambda h: len(h) > 0 and (h[0] & 0x1f) == 9)
    display, keys = display_order(avc, units)
    s = probe(avc, "-show_streams")["streams"][0]
    profiles = {"High": 100, "Main": 77, "Baseline": 66, "Constrained Baseline": 66}
    sar = [int(v) for v in s["sample_aspect_ratio"].split(":")]
    assert s["color_primaries"] == s["color_transfer"] == s["color_space"] == "bt709" and s["color_range"] == "tv"
    out.append(c_bytes("kAvcStream", data))
    out.append(c_u32("kAvcUnitOffset", [o for o, _ in units]))
    out.append(c_u32("kAvcUnitSize", [n for _, n in units]))
    out.append(c_u32("kAvcUnitDisplay", display))
    out.append(c_u32("kAvcKey", keys))
    out.append("#define AVC_UNITS %d\n#define AVC_WIDTH %d\n#define AVC_HEIGHT %d\n#define AVC_PROFILE %d\n"
               "#define AVC_LEVEL %d\n#define AVC_SAR_W %d\n#define AVC_SAR_H %d\n#define AVC_BT709 1\n"
               "#define AVC_REORDER %d\n" % (len(units), s["width"], s["height"], profiles[s["profile"]],
                                             s["level"], sar[0], sar[1], s["has_b_frames"]))

    # HEVC
    data = open(hevc, "rb").read()
    units = split_on_aud(data, lambda h: len(h) > 1 and ((h[0] >> 1) & 0x3f) == 35)
    display, keys = display_order(hevc, units)
    s = probe(hevc, "-show_streams")["streams"][0]
    assert s["pix_fmt"] == "yuv420p10le"
    out.append(c_bytes("kHevcStream", data))
    out.append(c_u32("kHevcUnitOffset", [o for o, _ in units]))
    out.append(c_u32("kHevcUnitSize", [n for _, n in units]))
    out.append(c_u32("kHevcUnitDisplay", display))
    out.append(c_u32("kHevcKey", keys))
    out.append("#define HEVC_UNITS %d\n#define HEVC_WIDTH %d\n#define HEVC_HEIGHT %d\n#define HEVC_BIT_DEPTH 10\n"
               "#define HEVC_REORDER %d\n" % (len(units), s["width"], s["height"], s["has_b_frames"]))

    # VP9: each packet shows one picture. A last packet, written here, shows reference slot 0
    # again (show_existing_frame), which libvpx doesn't make on its own.
    packets = ivf_packets(open(vp9, "rb").read())
    superframes = sum(1 for p in packets if (p[-1] & 0xe0) == 0xc0)
    assert superframes > 0, "no superframes: libvpx made no hidden frames"
    packets.append(bytes([0x88]))
    s = probe(vp9, "-show_streams")["streams"][0]
    shown_again = os.path.join(tmp, "vp9_shown_again.ivf")
    write_ivf(shown_again, packets, s["width"], s["height"])
    # The picture shown again has the key flag of the one in the slot (FFmpeg copies the frame).
    frames = probe(shown_again, "-show_frames", "-show_entries", "frame=key_frame")["frames"]
    keys = [int(f["key_frame"]) for f in frames]
    assert len(frames) == len(packets) and s["profile"] == "Profile 0" and s["color_range"] == "tv"
    data = b"".join(packets)
    offsets = [sum(len(p) for p in packets[:k]) for k in range(len(packets))]
    out.append(c_bytes("kVp9Stream", data))
    out.append(c_u32("kVp9UnitOffset", offsets))
    out.append(c_u32("kVp9UnitSize", [len(p) for p in packets]))
    out.append(c_u32("kVp9Key", keys))
    out.append("#define VP9_UNITS %d\n#define VP9_SUPERFRAMES %d\n#define VP9_WIDTH %d\n#define VP9_HEIGHT %d\n"
               % (len(packets), superframes, s["width"], s["height"]))

    path = os.path.join(HERE, "media_streams.h")
    with open(path, "w") as f:
        f.write("\n".join(out))
    print("wrote", path, file=sys.stderr)


if __name__ == "__main__":
    main()
