#!/usr/bin/env node

import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  compileStamped,
  objectIsCurrent,
  objectStamp,
  removeObjectManifest,
  writeObjectManifest,
} from "./build-stamp.js";
import { assertInsideBuild, prepareEmscriptenEnv, resolveFfmpegDir } from "./toolchain.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");

const FFMPEG_DIR = resolveFfmpegDir(ROOT);
const OUT_DIR = assertInsideBuild(ROOT, path.join(ROOT, "build", "game", "ffmpeg-xma"));
const INC_DIR = assertInsideBuild(ROOT, path.join(OUT_DIR, "inc"));
const AVUTIL_INC_DIR = assertInsideBuild(ROOT, path.join(INC_DIR, "libavutil"));
const OBJ_DIR = assertInsideBuild(ROOT, path.join(OUT_DIR, "obj"));

function writeIfChanged(filePath, content) {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  if (!fs.existsSync(filePath) || fs.readFileSync(filePath, "utf8") !== content) {
    fs.writeFileSync(filePath, content, "utf8");
  }
}

function generateConfigHeaders() {
  const configH = `
#ifndef FFMPEG_CONFIG_H
#define FFMPEG_CONFIG_H
#define FFMPEG_CONFIGURATION "--disable-gpl --disable-nonfree --disable-everything --enable-decoder=xma1 --enable-decoder=xma2 --disable-asm --target-os=none --arch=wasm32"
#define FFMPEG_LICENSE "LGPL version 2.1 or later"
#define CONFIG_GPL 0
#define CONFIG_GPLV3 0
#define CONFIG_LGPLV3 0
#define CONFIG_NONFREE 0
#define CONFIG_SMALL 0
#define CONFIG_GRAY 0
#define CONFIG_HARDCODED_TABLES 0
#define CONFIG_SAFE_BITSTREAM_READER 1
#define CONFIG_MEMORY_POISONING 0
#define CONFIG_FTRAPV 0
#define CONFIG_PIC 0
#define CONFIG_THUMB 0
#define CONFIG_DWT 0
#define CONFIG_ERROR_RESILIENCE 0
#define CONFIG_FAAN 0
#define CONFIG_FAST_UNALIGNED 1
#define CONFIG_LZO 0
#define CONFIG_MDCT15 0
#define CONFIG_MPEGVIDEO 0
#define CONFIG_ME_CMP 0
#define CONFIG_RDFT 0
#define CONFIG_FFT 0
#define CONFIG_MDCT 0
#define CONFIG_SINEWIN 1
#define CONFIG_WMA_FREQS 1
#define CONFIG_XMA1_DECODER 1
#define CONFIG_XMA2_DECODER 1
#define CONFIG_WMAPRO_DECODER 0
#define ARCH_AARCH64 0
#define ARCH_ALPHA 0
#define ARCH_ARM 0
#define ARCH_AVR32 0
#define ARCH_AVR32_AP 0
#define ARCH_AVR32_UC 0
#define ARCH_BFIN 0
#define ARCH_IA64 0
#define ARCH_LOONGARCH 0
#define ARCH_LOONGARCH32 0
#define ARCH_LOONGARCH64 0
#define ARCH_M68K 0
#define ARCH_MIPS 0
#define ARCH_MIPS64 0
#define ARCH_PARISC 0
#define ARCH_PPC 0
#define ARCH_PPC64 0
#define ARCH_RISCV 0
#define ARCH_S390 0
#define ARCH_SH4 0
#define ARCH_SPARC 0
#define ARCH_SPARC64 0
#define ARCH_TILEGX 0
#define ARCH_TILEPRO 0
#define ARCH_X86 0
#define ARCH_X86_32 0
#define ARCH_X86_64 0
#define HAVE_ALTIVEC 0
#define HAVE_ARMV5TE 0
#define HAVE_ARMV6 0
#define HAVE_ARMV6T2 0
#define HAVE_ARMV8 0
#define HAVE_DOTPROD 0
#define HAVE_I8MM 0
#define HAVE_NEON 0
#define HAVE_VFP 0
#define HAVE_VFPV3 0
#define HAVE_SETEND 0
#define HAVE_MIPSDSP 0
#define HAVE_MIPSDSPR2 0
#define HAVE_MSA 0
#define HAVE_LOONGSON2 0
#define HAVE_LOONGSON3 0
#define HAVE_MMI 0
#define HAVE_LSX 0
#define HAVE_LASX 0
#define HAVE_MMX 0
#define HAVE_MMXEXT 0
#define HAVE_SSE 0
#define HAVE_SSE2 0
#define HAVE_SSE3 0
#define HAVE_SSSE3 0
#define HAVE_SSE4 0
#define HAVE_SSE42 0
#define HAVE_AVX 0
#define HAVE_AVX2 0
#define HAVE_AVX512 0
#define HAVE_AVX512ICL 0
#define HAVE_FMA3 0
#define HAVE_FMA4 0
#define HAVE_XOP 0
#define HAVE_RVV 0
#define HAVE_BIGENDIAN 0
#define HAVE_FAST_64BIT 0
#define HAVE_FAST_CLZ 1
#define HAVE_FAST_CMOV 0
#define HAVE_FAST_FLOAT16 0
#define HAVE_LOCAL_ALIGNED 1
#define HAVE_SIMD_ALIGN_16 1
#define HAVE_SIMD_ALIGN_32 0
#define HAVE_SIMD_ALIGN_64 0
#define HAVE_ALIGNED_MALLOC 0
#define HAVE_POSIX_MEMALIGN 1
#define HAVE_MEMALIGN 1
#define HAVE_ARC4RANDOM_BUF 0
#define HAVE_CLOCK_GETTIME 1
#define HAVE_CLOSESOCKET 0
#define HAVE_EXP2 1
#define HAVE_EXP2F 1
#define HAVE_EXPF 1
#define HAVE_HYPOT 1
#define HAVE_ISFINITE 1
#define HAVE_ISINF 1
#define HAVE_ISNAN 1
#define HAVE_LDEXPF 1
#define HAVE_LLRINT 1
#define HAVE_LLRINTF 1
#define HAVE_LOG2 1
#define HAVE_LOG2F 1
#define HAVE_LOG10F 1
#define HAVE_LRINT 1
#define HAVE_LRINTF 1
#define HAVE_POWF 1
#define HAVE_RINT 1
#define HAVE_ROUND 1
#define HAVE_ROUNDF 1
#define HAVE_SINF 1
#define HAVE_TRUNC 1
#define HAVE_TRUNCF 1
#define HAVE_CBRT 1
#define HAVE_CBRTF 1
#define HAVE_COPYSIGN 1
#define HAVE_ERF 1
#define HAVE_SINH 1
#define HAVE_COSH 1
#define HAVE_TANH 1
#define HAVE_ATANF 1
#define HAVE_ATAN2F 1
#define HAVE_ASIN 1
#define HAVE_ACOS 1
#define HAVE_COSF 1
#define HAVE_THREADS 1
#define HAVE_PTHREADS 1
#define HAVE_W32THREADS 0
#define HAVE_OS2THREADS 0
#define HAVE_ATOMICS_GCC 1
#define HAVE_ATOMICS_WIN32 0
#define HAVE_ATOMICS_SUNCC 0
#define HAVE_ATOMIC_CAS_PTR 0
#define HAVE_SYS_PARAM_H 1
#define HAVE_UNISTD_H 1
#define HAVE_MALLOC_H 1
#define HAVE_INTRINSICS_NEON 0
#define HAVE_INLINE_ASM 0
#define HAVE_SYMVER 0
#define HAVE_PRAGMA_DEPRECATED 0
#define EXTERN_PREFIX ""
#define EXTERN_ASM
#define SLIBSUF ".so"
#define av_restrict restrict
#endif
`;

  const configComponentsH = `
#ifndef FFMPEG_CONFIG_COMPONENTS_H
#define FFMPEG_CONFIG_COMPONENTS_H
#define CONFIG_XMA1_DECODER 1
#define CONFIG_XMA2_DECODER 1
#define CONFIG_WMAPRO_DECODER 0
#endif
`;

  const avconfigH = `
#ifndef AVUTIL_AVCONFIG_H
#define AVUTIL_AVCONFIG_H
#define AV_HAVE_BIGENDIAN 0
#define AV_HAVE_FAST_UNALIGNED 1
#endif
`;

  const entryC = `

#include <stdlib.h>
#include <string.h>
#include <stdarg.h>

#include "libavutil/mem.h"
#include "libavutil/log.h"
#include "libavutil/audio_fifo.h"
#include "libavutil/bprint.h"
#include "libavcodec/avcodec.h"

void av_log(void *avcl, int level, const char *fmt, ...) { (void)avcl; (void)level; (void)fmt; }
void avpriv_request_sample(void *avc, const char *msg, ...) { (void)avc; (void)msg; }
void av_frame_unref(AVFrame *frame) {
  if (frame) {
    frame->nb_samples = 0;
  }
}
AVFrame *av_frame_alloc(void) { return NULL; }
void av_frame_free(AVFrame **frame) { (void)frame; }
int ff_get_buffer(AVCodecContext *avctx, AVFrame *frame, int flags) {
  (void)avctx; (void)frame; (void)flags;
  return AVERROR(ENOSYS);
}
void av_channel_layout_uninit(AVChannelLayout *channel_layout) { (void)channel_layout; }
int av_channel_layout_from_mask(AVChannelLayout *channel_layout, uint64_t mask) {
  (void)channel_layout; (void)mask;
  return 0;
}
AVAudioFifo *av_audio_fifo_alloc(enum AVSampleFormat sample_fmt, int channels, int nb_samples) {
  (void)sample_fmt; (void)channels; (void)nb_samples;
  return NULL;
}
void av_audio_fifo_free(AVAudioFifo *af) { (void)af; }
void av_audio_fifo_reset(AVAudioFifo *af) { (void)af; }
int av_audio_fifo_size(AVAudioFifo *af) { (void)af; return 0; }
int av_audio_fifo_write(AVAudioFifo *af, void * const *data, int nb_samples) {
  (void)af; (void)data; (void)nb_samples;
  return 0;
}
int av_audio_fifo_read(AVAudioFifo *af, void * const *data, int nb_samples) {
  (void)af; (void)data; (void)nb_samples;
  return 0;
}
int av_get_cpu_flags(void) { return 0; }
void av_bprintf(AVBPrint *buf, const char *fmt, ...) { (void)buf; (void)fmt; }
void av_bprint_init(AVBPrint *buf, unsigned size_init, unsigned size_max) {
  (void)buf; (void)size_init; (void)size_max;
}
int av_bprint_finalize(AVBPrint *buf, char **ret_str) {
  (void)buf;
  if (ret_str) *ret_str = NULL;
  return 0;
}
int av_strcasecmp(const char *a, const char *b) {
  while (*a && *b) {
    unsigned char ca = (unsigned char)*a++;
    unsigned char cb = (unsigned char)*b++;
    if (ca >= 'A' && ca <= 'Z') ca += 32;
    if (cb >= 'A' && cb <= 'Z') cb += 32;
    if (ca != cb) return (int)ca - (int)cb;
  }
  return (int)(unsigned char)*a - (int)(unsigned char)*b;
}

#include "libavcodec/wmaprodec.c"

typedef struct EhFfXmaHandle {
  AVCodecContext avctx;
  uint8_t extradata[34];
  WMAProDecodeCtx dec;
  int sample_rate;
  int channels;
} EhFfXmaHandle;

void *eh_ff_xma_create(int sample_rate, int channels) {
  if (channels < 1 || channels > 2) return NULL;
  EhFfXmaHandle *h = (EhFfXmaHandle *)av_mallocz(sizeof(EhFfXmaHandle));
  if (!h) return NULL;

  h->sample_rate = sample_rate;
  h->channels = channels;
  h->avctx.codec_id = AV_CODEC_ID_XMA2;
  h->avctx.sample_rate = sample_rate;
  h->avctx.ch_layout.nb_channels = channels;
  h->avctx.block_align = 2048;
  h->extradata[0] = 1;
  h->extradata[1] = 0;
  h->avctx.extradata = h->extradata;
  h->avctx.extradata_size = 34;

  if (decode_init(&h->dec, &h->avctx, 0) < 0) {
    av_free(h);
    return NULL;
  }
  h->dec.skip_frame = 0;
  h->dec.packet_loss = 0;
  return h;
}

void eh_ff_xma_flush(void *handle) {
  EhFfXmaHandle *h = (EhFfXmaHandle *)handle;
  if (!h) return;
  flush(&h->dec);
  h->dec.skip_frame = 0;
  h->dec.packet_loss = 0;
}

void eh_ff_xma_destroy(void *handle) {
  EhFfXmaHandle *h = (EhFfXmaHandle *)handle;
  if (!h) return;
  decode_end(&h->dec);
  av_free(h);
}

int eh_ff_xma_decode_frame(void *handle,
                           const uint8_t *frame_bytes,
                           int bit_offset,
                           int frame_bits,
                           float *out_ch0,
                           float *out_ch1) {
  EhFfXmaHandle *h = (EhFfXmaHandle *)handle;
  if (!h || !frame_bytes || frame_bits < 15 || !out_ch0) return -1;
  const int off_bits = bit_offset & 7;
  const int total_bits = off_bits + frame_bits;
  const int byte_len = (total_bits + 7) >> 3;
  if (byte_len <= 0 || byte_len + AV_INPUT_BUFFER_PADDING_SIZE > (int)sizeof(h->dec.frame_data)) {
    return -1;
  }

  WMAProDecodeCtx *s = &h->dec;
  memcpy(s->frame_data, frame_bytes, (size_t)byte_len);
  memset(s->frame_data + byte_len, 0, AV_INPUT_BUFFER_PADDING_SIZE);
  s->frame_offset = off_bits;
  s->num_saved_bits = total_bits;
  s->packet_loss = 0;
  if (init_get_bits(&s->gb, s->frame_data, s->num_saved_bits) < 0) {
    return -1;
  }
  if (off_bits > 0) {
    skip_bits(&s->gb, off_bits);
  }

  AVFrame frame;
  memset(&frame, 0, sizeof(frame));
  frame.nb_samples = 512;
  frame.data[0] = (uint8_t *)out_ch0;
  frame.data[1] = (uint8_t *)(out_ch1 ? out_ch1 : out_ch0);
  frame.extended_data = frame.data;

  int got_frame = 0;
  decode_frame(s, &frame, &got_frame);
  return got_frame ? 512 : 0;
}
`;

  writeIfChanged(path.join(INC_DIR, "config.h"), configH);
  writeIfChanged(path.join(INC_DIR, "config_components.h"), configComponentsH);
  writeIfChanged(path.join(AVUTIL_INC_DIR, "avconfig.h"), avconfigH);
  const entryPath = path.join(OUT_DIR, "eh_ff_xma_entry.c");
  writeIfChanged(entryPath, entryC);
  return entryPath;
}

function main() {
  if (!fs.existsSync(path.join(FFMPEG_DIR, "libavcodec", "wmaprodec.c"))) {
    throw new Error(`Missing FFmpeg 7.1.1 source at ${FFMPEG_DIR}`);
  }
  fs.mkdirSync(OBJ_DIR, { recursive: true });
  const entryC = generateConfigHeaders();

  const tc = prepareEmscriptenEnv(ROOT);
  const env = { ...tc.env, EMCC_CORES: process.env.EMCC_CORES || "6" };

  const sources = [
    entryC,
    path.join(FFMPEG_DIR, "libavcodec", "sinewin.c"),
    path.join(FFMPEG_DIR, "libavcodec", "vlc.c"),
    path.join(FFMPEG_DIR, "libavcodec", "wma.c"),
    path.join(FFMPEG_DIR, "libavcodec", "wma_common.c"),
    path.join(FFMPEG_DIR, "libavcodec", "wma_freqs.c"),
    path.join(FFMPEG_DIR, "libavcodec", "bitstream.c"),
    path.join(FFMPEG_DIR, "libavutil", "tx.c"),
    path.join(FFMPEG_DIR, "libavutil", "tx_float.c"),
    path.join(FFMPEG_DIR, "libavutil", "tx_double.c"),
    path.join(FFMPEG_DIR, "libavutil", "tx_int32.c"),
    path.join(FFMPEG_DIR, "libavutil", "float_dsp.c"),
    path.join(FFMPEG_DIR, "libavutil", "mem.c"),
    path.join(FFMPEG_DIR, "libavutil", "reverse.c"),
    path.join(FFMPEG_DIR, "libavutil", "mathematics.c"),
  ];

  const cFlags = [
    "-std=c11",
    "-O2",
    "-pthread",
    "-msimd128",
    "-fwasm-exceptions",
    "-mllvm",
    "-wasm-enable-sjlj",
    "-DHAVE_AV_CONFIG_H",
    "-D_ISOC99_SOURCE",
    "-D_FILE_OFFSET_BITS=64",
    "-D_LARGEFILE_SOURCE",
    "-D__builtin_return_address(level)=((void*)0)",
    "-I",
    INC_DIR,
    "-I",
    FFMPEG_DIR,
    "-I",
    path.join(FFMPEG_DIR, "libavcodec"),
    "-I",
    path.join(FFMPEG_DIR, "libavutil"),
    "-Wno-deprecated-declarations",
    "-Wno-unused-function",
    "-Wno-unused-const-variable",
    "-Wno-parentheses",
    "-Wno-switch",
    "-Wno-pointer-sign",
    "-Wno-shift-negative-value",
  ];

  removeObjectManifest(OBJ_DIR);
  const manifestRel = [];
  let recompiled = 0;

  for (const src of sources) {
    const baseName = path.basename(src, ".c");
    const out = path.join(OBJ_DIR, baseName + ".o");
    const stamp = objectStamp(ROOT, src, cFlags);
    if (!objectIsCurrent(out, stamp)) {
      console.log(`[ffmpeg-xma] Compiling ${path.basename(src)}...`);
      compileStamped(out, stamp, () => {
        const res = spawnSync(tc.pyExe, [tc.emccPy, "-c", src, "-o", out, ...cFlags], {
          env,
          encoding: "utf8",
          maxBuffer: 16 * 1024 * 1024,
        });
        if (res.status !== 0) {
          throw new Error(`FFmpeg XMA compile failed (${path.basename(src)}):\n${res.stderr}`);
        }
        const nm = spawnSync(tc.llvmNm, ["-u", out], { env, encoding: "utf8" });
        if (nm.status !== 0 || nm.stdout.includes("emscripten_return_address")) {
          throw new Error(`emscripten_return_address check failed on ${path.basename(src)}`);
        }
      });
      recompiled++;
    }
    manifestRel.push(path.relative(ROOT, out).replace(/\\/g, "/"));
  }
  writeObjectManifest(OBJ_DIR, manifestRel);
  const receiptPath = assertInsideBuild(ROOT, path.join(OUT_DIR, "ffmpeg-xma-receipt.json"));
  fs.writeFileSync(
    receiptPath,
    JSON.stringify(
      {
        schemaVersion: 1,
        builtAt: new Date().toISOString(),
        unitCount: sources.length,
        recompiledCount: recompiled,
        flags: cFlags,
        units: sources.map((src) => ({
          src: path.relative(ROOT, src).replace(/\\/g, "/"),
          obj: path.relative(ROOT, path.join(OBJ_DIR, path.basename(src, ".c") + ".o")).replace(/\\/g, "/"),
        })),
      },
      null,
      2
    )
  );
  console.log(`[ffmpeg-xma] LGPL-2.1 XMA decoder ready (${manifestRel.length} units, ${recompiled} recompiled).`);
}

main();
