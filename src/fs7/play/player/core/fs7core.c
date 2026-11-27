/* fs7core: a minimal libretro frontend for the release player (T300).
 *
 * Linked with PCSX ReARMed built for emscripten (tools/build_wasm_core.sh, the
 * same pinned commit as the play server's core, so save states move between
 * them). The browser worker (player/emu-worker.js) calls these exports once
 * per frame: set the pad, run one frame, then take the RGBA picture and the
 * 44.1 kHz s16 stereo samples it produced. Everything is single-threaded.
 *
 * Mirrors fs7.emu.libretro (the Python frontend): GET_VARIABLE answers from an
 * option table (core defaults, then fs7_set_option), input as a bitmask.
 */
#include <emscripten.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "libretro.h"

#define MAX_OPTS 160
#define AUDIO_CAP (44100 * 2)          /* one second of stereo samples */
#define MAX_W 1024
#define MAX_H 512

static struct { char key[64]; char value[64]; } opts[MAX_OPTS];
static int n_opts;
static int opts_dirty;

static enum retro_pixel_format pixfmt = RETRO_PIXEL_FORMAT_0RGB1555;
static uint32_t rgba[MAX_W * MAX_H];
static int vid_w, vid_h, vid_seq;
static int16_t audio[AUDIO_CAP];
static int audio_n;
static uint32_t pad_mask;
static struct retro_disk_control_callback disk;
static int have_disk;
static struct retro_system_av_info av;
static int loaded;

/* ------------------------------------------------------------------ options */
static int opt_find(const char *key) {
  for (int i = 0; i < n_opts; i++)
    if (!strcmp(opts[i].key, key)) return i;
  return -1;
}

static void opt_put(const char *key, const char *value, int override) {
  int i = opt_find(key);
  if (i < 0) {
    if (n_opts >= MAX_OPTS) return;
    i = n_opts++;
    snprintf(opts[i].key, sizeof opts[i].key, "%s", key);
  } else if (!override) {
    return;
  }
  snprintf(opts[i].value, sizeof opts[i].value, "%s", value);
}

EMSCRIPTEN_KEEPALIVE void fs7_set_option(const char *key, const char *value) {
  opt_put(key, value, 1);
  opts_dirty = 1;
}

/* "Description; first|second|third" -> first */
static void opt_default(const struct retro_variable *v) {
  const char *semi = strchr(v->value, ';');
  if (!semi) return;
  semi++;
  while (*semi == ' ') semi++;
  char first[64];
  int n = 0;
  while (semi[n] && semi[n] != '|' && n < 63) { first[n] = semi[n]; n++; }
  first[n] = 0;
  opt_put(v->key, first, 0);
}

/* ------------------------------------------------------------------ callbacks */
static void log_cb(enum retro_log_level level, const char *fmt, ...) {
  if (level < RETRO_LOG_INFO) return;
  char buf[512];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(buf, sizeof buf, fmt, ap);
  va_end(ap);
  size_t n = strlen(buf);
  if (n && buf[n - 1] == '\n') buf[n - 1] = 0;
  EM_ASM({ console.log("[core] " + UTF8ToString($0)); }, buf);
}

static bool env_cb(unsigned cmd, void *data) {
  switch (cmd) {
  case RETRO_ENVIRONMENT_GET_CAN_DUPE:
    *(bool *)data = true;
    return true;
  case RETRO_ENVIRONMENT_GET_SYSTEM_DIRECTORY:
    *(const char **)data = "/system";
    return true;
  case RETRO_ENVIRONMENT_GET_SAVE_DIRECTORY:
    *(const char **)data = "/saves";
    return true;
  case RETRO_ENVIRONMENT_SET_PIXEL_FORMAT:
    pixfmt = *(enum retro_pixel_format *)data;
    return pixfmt != RETRO_PIXEL_FORMAT_UNKNOWN;
  case RETRO_ENVIRONMENT_SET_VARIABLES:
    for (const struct retro_variable *v = data; v && v->key; v++) opt_default(v);
    return true;
  case RETRO_ENVIRONMENT_GET_VARIABLE: {
    struct retro_variable *v = data;
    int i = opt_find(v->key);
    v->value = i < 0 ? NULL : opts[i].value;
    return i >= 0;
  }
  case RETRO_ENVIRONMENT_GET_VARIABLE_UPDATE:
    *(bool *)data = opts_dirty;
    opts_dirty = 0;
    return true;
  case RETRO_ENVIRONMENT_GET_CORE_OPTIONS_VERSION:
    *(unsigned *)data = 0;     /* the core falls back to SET_VARIABLES */
    return true;
  case RETRO_ENVIRONMENT_GET_INPUT_BITMASKS:
    return true;
  case RETRO_ENVIRONMENT_SET_DISK_CONTROL_INTERFACE:
    disk = *(const struct retro_disk_control_callback *)data;
    have_disk = 1;
    return true;
  case RETRO_ENVIRONMENT_GET_LOG_INTERFACE:
    ((struct retro_log_callback *)data)->log = log_cb;
    return true;
  case RETRO_ENVIRONMENT_SET_SYSTEM_AV_INFO:
    av = *(const struct retro_system_av_info *)data;
    return true;
  case RETRO_ENVIRONMENT_SET_GEOMETRY:
    av.geometry = *(const struct retro_game_geometry *)data;
    return true;
  case RETRO_ENVIRONMENT_SET_INPUT_DESCRIPTORS:
  case RETRO_ENVIRONMENT_SET_PERFORMANCE_LEVEL:
  case RETRO_ENVIRONMENT_SET_SUPPORT_NO_GAME:
  case RETRO_ENVIRONMENT_SET_CONTROLLER_INFO:
  case RETRO_ENVIRONMENT_SET_MEMORY_MAPS:
    return true;
  default:
    return false;
  }
}

static void video_cb(const void *data, unsigned width, unsigned height, size_t pitch) {
  if (!data) return;                       /* dupe: keep the last picture */
  if (width > MAX_W) width = MAX_W;
  if (height > MAX_H) height = MAX_H;
  uint32_t *dst = rgba;
  if (pixfmt == RETRO_PIXEL_FORMAT_RGB565) {
    for (unsigned y = 0; y < height; y++) {
      const uint16_t *src = (const uint16_t *)((const uint8_t *)data + y * pitch);
      for (unsigned x = 0; x < width; x++) {
        uint32_t p = src[x];
        uint32_t r = (p >> 11) & 31, g = (p >> 5) & 63, b = p & 31;
        r = (r << 3) | (r >> 2); g = (g << 2) | (g >> 4); b = (b << 3) | (b >> 2);
        *dst++ = 0xFF000000u | (b << 16) | (g << 8) | r;
      }
    }
  } else if (pixfmt == RETRO_PIXEL_FORMAT_XRGB8888) {
    for (unsigned y = 0; y < height; y++) {
      const uint32_t *src = (const uint32_t *)((const uint8_t *)data + y * pitch);
      for (unsigned x = 0; x < width; x++) {
        uint32_t p = src[x];
        *dst++ = 0xFF000000u | ((p & 0xFF) << 16) | (p & 0xFF00) | ((p >> 16) & 0xFF);
      }
    }
  } else {   /* 0RGB1555 */
    for (unsigned y = 0; y < height; y++) {
      const uint16_t *src = (const uint16_t *)((const uint8_t *)data + y * pitch);
      for (unsigned x = 0; x < width; x++) {
        uint32_t p = src[x];
        uint32_t r = (p >> 10) & 31, g = (p >> 5) & 31, b = p & 31;
        r = (r << 3) | (r >> 2); g = (g << 3) | (g >> 2); b = (b << 3) | (b >> 2);
        *dst++ = 0xFF000000u | (b << 16) | (g << 8) | r;
      }
    }
  }
  vid_w = width;
  vid_h = height;
  vid_seq++;
}

static void audio_cb(int16_t l, int16_t r) {
  if (audio_n + 2 > AUDIO_CAP) return;
  audio[audio_n++] = l;
  audio[audio_n++] = r;
}

static size_t audio_batch_cb(const int16_t *data, size_t frames) {
  size_t n = frames * 2;
  if (audio_n + n > AUDIO_CAP) n = AUDIO_CAP - audio_n;
  memcpy(audio + audio_n, data, n * sizeof(int16_t));
  audio_n += n;
  return frames;
}

static void input_poll_cb(void) {}

static int16_t input_state_cb(unsigned port, unsigned device, unsigned index, unsigned id) {
  if (port != 0 || device != RETRO_DEVICE_JOYPAD) return 0;
  if (id == RETRO_DEVICE_ID_JOYPAD_MASK) return (int16_t)pad_mask;
  return (pad_mask >> id) & 1;
}

/* ------------------------------------------------------------------ exports */
EMSCRIPTEN_KEEPALIVE int fs7_init(void) {
  retro_set_environment(env_cb);
  retro_set_video_refresh(video_cb);
  retro_set_audio_sample(audio_cb);
  retro_set_audio_sample_batch(audio_batch_cb);
  retro_set_input_poll(input_poll_cb);
  retro_set_input_state(input_state_cb);
  retro_init();
  return RETRO_API_VERSION;
}

EMSCRIPTEN_KEEPALIVE int fs7_load(const char *path) {
  struct retro_game_info info = {path, NULL, 0, NULL};
  if (!retro_load_game(&info)) return 0;
  retro_get_system_av_info(&av);
  retro_set_controller_port_device(0, RETRO_DEVICE_JOYPAD);
  loaded = 1;
  return 1;
}

EMSCRIPTEN_KEEPALIVE void fs7_run(uint32_t buttons) {
  pad_mask = buttons;
  retro_run();
}

EMSCRIPTEN_KEEPALIVE void fs7_reset(void) { retro_reset(); }
EMSCRIPTEN_KEEPALIVE uint32_t *fs7_video(void) { return rgba; }
EMSCRIPTEN_KEEPALIVE int fs7_video_w(void) { return vid_w; }
EMSCRIPTEN_KEEPALIVE int fs7_video_h(void) { return vid_h; }
EMSCRIPTEN_KEEPALIVE int fs7_video_seq(void) { return vid_seq; }
EMSCRIPTEN_KEEPALIVE int16_t *fs7_audio(void) { return audio; }
EMSCRIPTEN_KEEPALIVE int fs7_audio_n(void) { return audio_n; }
EMSCRIPTEN_KEEPALIVE void fs7_audio_clear(void) { audio_n = 0; }
EMSCRIPTEN_KEEPALIVE double fs7_fps(void) { return av.timing.fps; }
EMSCRIPTEN_KEEPALIVE double fs7_sample_rate(void) { return av.timing.sample_rate; }

EMSCRIPTEN_KEEPALIVE size_t fs7_state_size(void) { return retro_serialize_size(); }
EMSCRIPTEN_KEEPALIVE int fs7_save_state(void *buf, size_t size) { return retro_serialize(buf, size); }
EMSCRIPTEN_KEEPALIVE int fs7_load_state(const void *buf, size_t size) { return retro_unserialize(buf, size); }

EMSCRIPTEN_KEEPALIVE uint8_t *fs7_ram(void) { return retro_get_memory_data(RETRO_MEMORY_SYSTEM_RAM); }
EMSCRIPTEN_KEEPALIVE uint8_t *fs7_card(void) { return retro_get_memory_data(RETRO_MEMORY_SAVE_RAM); }
EMSCRIPTEN_KEEPALIVE size_t fs7_card_size(void) { return retro_get_memory_size(RETRO_MEMORY_SAVE_RAM); }

EMSCRIPTEN_KEEPALIVE int fs7_disk_count(void) { return have_disk && disk.get_num_images ? disk.get_num_images() : 0; }
EMSCRIPTEN_KEEPALIVE int fs7_disk_index(void) { return have_disk && disk.get_image_index ? disk.get_image_index() : 0; }
EMSCRIPTEN_KEEPALIVE int fs7_disk_ejected(void) { return have_disk && disk.get_eject_state ? disk.get_eject_state() : 0; }

/* ------------------------------------------------------------------ the disc streaming in (T507)
 * The core's drive asks before it reads a data sector whether its bytes are in
 * the browser (tools/pcsx_rearmed/wasm/fs7-cdwait.patch); the worker answers
 * from its disc cache and starts the download if not, and the drive tries again
 * a little later, so a cache miss slows the drive instead of freezing the page. */
extern int (*fs7_cd_ready_cb)(double off, unsigned int len, int hint);
extern unsigned int fs7_cd_wait_stats[2];

EM_JS(int, fs7_js_cd_ready, (double off, unsigned int len, int hint), {
  return Module.fs7CdReady ? Module.fs7CdReady(off, len, hint) : 1;
});

static int cd_ready(double off, unsigned int len, int hint) { return fs7_js_cd_ready(off, len, hint); }

EMSCRIPTEN_KEEPALIVE void fs7_cd_wait(int on) { fs7_cd_ready_cb = on ? cd_ready : NULL; }
EMSCRIPTEN_KEEPALIVE unsigned int fs7_cd_waits(void) { return fs7_cd_wait_stats[0]; }
EMSCRIPTEN_KEEPALIVE unsigned int fs7_cd_wait_polls(void) { return fs7_cd_wait_stats[1]; }

/* step 1: open the lid (the game notices over the next frames); step 2: pick the disc and close it */
EMSCRIPTEN_KEEPALIVE int fs7_disk_eject(int open) {
  return have_disk && disk.set_eject_state ? disk.set_eject_state(open != 0) : 0;
}
EMSCRIPTEN_KEEPALIVE int fs7_disk_set(int index) {
  return have_disk && disk.set_image_index ? disk.set_image_index(index) : 0;
}
