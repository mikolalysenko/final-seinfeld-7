"""A small libretro frontend in ctypes: load a core, run frames, read the
framebuffer, audio and RAM, drive the joypad, save and load states.

Libretro cores keep global state, so use one Core per process and call it
from a single thread.
"""

from __future__ import annotations

import ctypes as C
import os
import signal
import sys
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# environment commands we answer
ENV_GET_CAN_DUPE = 3
ENV_SET_PERFORMANCE_LEVEL = 8
ENV_GET_SYSTEM_DIRECTORY = 9
ENV_SET_PIXEL_FORMAT = 10
ENV_SET_INPUT_DESCRIPTORS = 11
ENV_SET_DISK_CONTROL_INTERFACE = 13
ENV_GET_VARIABLE = 15
ENV_SET_VARIABLES = 16
ENV_GET_VARIABLE_UPDATE = 17
ENV_SET_SUPPORT_NO_GAME = 18
ENV_GET_SAVE_DIRECTORY = 31
ENV_SET_SYSTEM_AV_INFO = 32
ENV_SET_GEOMETRY = 37
ENV_GET_CORE_OPTIONS_VERSION = 52
ENV_EXPERIMENTAL = 0x10000
ENV_GET_INPUT_BITMASKS = 51 | ENV_EXPERIMENTAL

PIXEL_0RGB1555, PIXEL_XRGB8888, PIXEL_RGB565 = 0, 1, 2
DEVICE_JOYPAD = 1
JOYPAD_MASK = 256
MEMORY_SAVE_RAM = 0       # memory card 1 (PCSX ReARMed: the 128 KiB card image, .mcd/.mcr layout)
MEMORY_SYSTEM_RAM = 2

# RetroPad bits; PlayStation layout: B=Cross A=Circle Y=Square X=Triangle
BUTTONS = ["b", "y", "select", "start", "up", "down", "left", "right",
           "a", "x", "l", "r", "l2", "r2", "l3", "r3"]
BIT = {name: 1 << i for i, name in enumerate(BUTTONS)}
PSX = {"cross": "b", "circle": "a", "square": "y", "triangle": "x",
       "l1": "l", "r1": "r", "l2": "l2", "r2": "r2", "start": "start", "select": "select",
       "up": "up", "down": "down", "left": "left", "right": "right"}

ENV_CB = C.CFUNCTYPE(C.c_bool, C.c_uint, C.c_void_p)
VIDEO_CB = C.CFUNCTYPE(None, C.c_void_p, C.c_uint, C.c_uint, C.c_size_t)
AUDIO_CB = C.CFUNCTYPE(None, C.c_int16, C.c_int16)
AUDIO_BATCH_CB = C.CFUNCTYPE(C.c_size_t, C.POINTER(C.c_int16), C.c_size_t)
POLL_CB = C.CFUNCTYPE(None)
STATE_CB = C.CFUNCTYPE(C.c_int16, C.c_uint, C.c_uint, C.c_uint, C.c_uint)


class SystemInfo(C.Structure):
    _fields_ = [("library_name", C.c_char_p), ("library_version", C.c_char_p),
                ("valid_extensions", C.c_char_p), ("need_fullpath", C.c_bool),
                ("block_extract", C.c_bool)]


class Geometry(C.Structure):
    _fields_ = [("base_width", C.c_uint), ("base_height", C.c_uint), ("max_width", C.c_uint),
                ("max_height", C.c_uint), ("aspect_ratio", C.c_float)]


class Timing(C.Structure):
    _fields_ = [("fps", C.c_double), ("sample_rate", C.c_double)]


class AvInfo(C.Structure):
    _fields_ = [("geometry", Geometry), ("timing", Timing)]


class GameInfo(C.Structure):
    _fields_ = [("path", C.c_char_p), ("data", C.c_void_p), ("size", C.c_size_t), ("meta", C.c_char_p)]


class Variable(C.Structure):
    _fields_ = [("key", C.c_char_p), ("value", C.c_char_p)]


class DiskControl(C.Structure):
    """retro_disk_control_callback: the core's disc tray (a disc change, T147)."""
    _fields_ = [("set_eject_state", C.CFUNCTYPE(C.c_bool, C.c_bool)),
                ("get_eject_state", C.CFUNCTYPE(C.c_bool)),
                ("get_image_index", C.CFUNCTYPE(C.c_uint)),
                ("set_image_index", C.CFUNCTYPE(C.c_bool, C.c_uint)),
                ("get_num_images", C.CFUNCTYPE(C.c_uint)),
                ("replace_image_index", C.CFUNCTYPE(C.c_bool, C.c_uint, C.POINTER(GameInfo))),
                ("add_image_index", C.CFUNCTYPE(C.c_bool))]


def _put_ptr(data: int, offset: int, buf) -> None:
    C.cast(data + offset, C.POINTER(C.c_void_p))[0] = C.addressof(buf)


@dataclass
class Info:
    name: str
    version: str
    extensions: str
    fps: float
    sample_rate: float
    aspect: float


# Signals a process normally doesn't notice: their default action is to do
# nothing, and Python ignores SIGPIPE.
QUIET_SIGNALS = frozenset(getattr(signal, n) for n in ("SIGCHLD", "SIGPIPE", "SIGWINCH", "SIGURG", "SIGIO", "SIGINFO")
                          if hasattr(signal, n))


def block_sigchld() -> None:
    """Block QUIET_SIGNALS (SIGCHLD, SIGPIPE, SIGWINCH, SIGURG, SIGIO,
    SIGINFO) in the calling thread and the threads it starts later: the
    fallback for PCSX ReARMed builds from before T133.

    Those builds call ptrace(PT_TRACE_ME) in retro_init() (an iOS dynarec
    hack compiled in on every Apple platform), which makes the process that
    loads the core traced by its parent. A traced process stops on every
    signal it gets, even one it ignores, and the parent sees the stop as if
    the process had ended: `uv run` exits 1 without a word and the kernel
    then kills the orphan, subprocess reports -<signal> (T123's -13), a
    shell or the studio waits on it forever. So a child exiting (SIGCHLD),
    a viewer's dropped socket (SIGPIPE) or a tmux resize (SIGWINCH) took the
    process down. tools/build_core.sh now drops the call and Core() warns
    when a core still makes its process traced. Blocked in every thread,
    these signals never stop an old core's process, and nothing here needs
    them: subprocess waits with waitpid(), and a write to a closed socket
    still fails with EPIPE, which aiohttp handles. (SIGTERM, SIGINT and
    SIGHUP still stop it, and its parent then ends it.) Core() calls this; a
    program that runs the core on another thread should also call it early
    on its main thread, before starting any threads."""
    signal.pthread_sigmask(signal.SIG_BLOCK, QUIET_SIGNALS)


def traced() -> bool:
    """Is this process being traced (ptrace), by a debugger or by its parent
    after PT_TRACE_ME? macOS: P_TRACED in kinfo_proc.kp_proc.p_flag."""
    if sys.platform != "darwin":
        try:
            for line in Path("/proc/self/status").read_text().splitlines():
                if line.startswith("TracerPid:"):
                    return int(line.split()[1]) != 0
        except OSError:
            pass
        return False
    libc = C.CDLL(None, use_errno=True)
    libc.sysctl.argtypes = [C.POINTER(C.c_int), C.c_uint, C.c_void_p, C.POINTER(C.c_size_t), C.c_void_p, C.c_size_t]
    mib = (C.c_int * 4)(1, 14, 1, os.getpid())    # CTL_KERN, KERN_PROC, KERN_PROC_PID
    buf = C.create_string_buffer(648)             # sizeof(struct kinfo_proc) on 64-bit macOS
    size = C.c_size_t(len(buf))
    if libc.sysctl(mib, 4, buf, C.byref(size), None, 0) != 0 or size.value < 36:
        return False
    p_flag = int.from_bytes(buf.raw[32:36], "little")   # offsetof(struct kinfo_proc, kp_proc.p_flag)
    return bool(p_flag & 0x800)                          # P_TRACED


class Core:
    def __init__(self, path: str | Path, system_dir: str | Path, save_dir: str | Path,
                 options: dict[str, str] | None = None, log=print):
        block_sigchld()   # before the core starts any threads
        self.path = str(path)
        self.resources = ExitStack()
        self.movement_copy = None
        self.lib = C.CDLL(self.path)
        self.log = log
        # stable C strings handed to the core (it may keep the pointers)
        self._system = C.create_string_buffer(str(system_dir).encode())
        self._save = C.create_string_buffer(str(save_dir).encode())
        self.options = dict(options or {})
        self._option_values: dict[str, C.Array] = {}
        self.options_dirty = False
        self.pixel_format = PIXEL_0RGB1555
        self.frame: np.ndarray | None = None   # H x W x 3 uint8
        self.frame_serial = 0
        self.audio = bytearray()                # s16le stereo
        self.buttons = [0, 0]
        self.frame_count = 0
        self.core_variables: dict[str, str] = {}
        self.disk: DiskControl | None = None   # the core's disc tray, when it offers one (retro_init)

        self._cbs = [ENV_CB(self._env), VIDEO_CB(self._video), AUDIO_CB(self._audio),
                     AUDIO_BATCH_CB(self._audio_batch), POLL_CB(lambda: None), STATE_CB(self._input)]
        L = self.lib
        L.retro_set_environment(self._cbs[0])
        L.retro_set_video_refresh(self._cbs[1])
        L.retro_set_audio_sample(self._cbs[2])
        L.retro_set_audio_sample_batch(self._cbs[3])
        L.retro_set_input_poll(self._cbs[4])
        L.retro_set_input_state(self._cbs[5])
        L.retro_get_memory_data.restype = C.c_void_p
        L.retro_get_memory_size.restype = C.c_size_t
        L.retro_serialize_size.restype = C.c_size_t
        L.retro_serialize.restype = C.c_bool
        L.retro_unserialize.restype = C.c_bool
        L.retro_load_game.restype = C.c_bool
        was_traced = traced()
        L.retro_init()
        # True when retro_init made this process traced by its parent (see block_sigchld)
        self.traced = traced() and not was_traced
        if self.traced:
            log(f"fs7: {Path(self.path).name} called ptrace(PT_TRACE_ME) in retro_init (a PCSX ReARMed build "
                "from before T133): this process now stops on any signal it isn't blocking, and its parent "
                "takes that for an exit. Rebuild the core with `make core`.")
        si = SystemInfo()
        L.retro_get_system_info(C.byref(si))
        self.system = si
        self.loaded = False
        self.info: Info | None = None

    # -- callbacks --------------------------------------------------------
    def _env(self, cmd: int, data: int) -> bool:
        if cmd == ENV_GET_CAN_DUPE:
            C.cast(data, C.POINTER(C.c_bool))[0] = True
            return True
        if cmd == ENV_GET_SYSTEM_DIRECTORY:
            _put_ptr(data, 0, self._system)
            return True
        if cmd == ENV_GET_SAVE_DIRECTORY:
            _put_ptr(data, 0, self._save)
            return True
        if cmd == ENV_SET_PIXEL_FORMAT:
            fmt = C.cast(data, C.POINTER(C.c_int))[0]
            if fmt in (PIXEL_0RGB1555, PIXEL_XRGB8888, PIXEL_RGB565):
                self.pixel_format = fmt
                return True
            return False
        if cmd == ENV_SET_VARIABLES:
            p = C.cast(data, C.POINTER(Variable))
            i = 0
            while p[i].key:
                key = p[i].key.decode()
                desc = (p[i].value or b"").decode()
                default = desc.split(";", 1)[-1].strip().split("|")[0] if ";" in desc else ""
                self.core_variables[key] = desc
                self.options.setdefault(key, default)
                i += 1
            return True
        if cmd == ENV_GET_VARIABLE:
            var = C.cast(data, C.POINTER(Variable))[0]
            key = var.key.decode() if var.key else ""
            if key in self.options:
                buf = self._option_values[key] = C.create_string_buffer(self.options[key].encode())
                _put_ptr(data, Variable.value.offset, buf)
                return True
            return False
        if cmd == ENV_GET_VARIABLE_UPDATE:
            C.cast(data, C.POINTER(C.c_bool))[0] = self.options_dirty
            self.options_dirty = False
            return True
        if cmd == ENV_GET_CORE_OPTIONS_VERSION:
            C.cast(data, C.POINTER(C.c_uint))[0] = 0   # use the legacy SET_VARIABLES path
            return True
        if cmd == ENV_GET_INPUT_BITMASKS:
            return True
        if cmd == ENV_SET_DISK_CONTROL_INTERFACE:
            # Copy by value: cores like SwanStation pass a stack-local struct.
            self.disk = DiskControl.from_buffer_copy(C.cast(data, C.POINTER(DiskControl))[0])
            return True
        if cmd in (ENV_SET_INPUT_DESCRIPTORS, ENV_SET_PERFORMANCE_LEVEL, ENV_SET_SUPPORT_NO_GAME):
            return True
        if cmd in (ENV_SET_GEOMETRY, ENV_SET_SYSTEM_AV_INFO):
            return True
        return False

    def _video(self, data: int, width: int, height: int, pitch: int) -> None:
        self.frame_count += 1
        if not data:
            return  # duplicate of the previous frame
        if self.pixel_format == PIXEL_XRGB8888:
            buf = np.ctypeslib.as_array(C.cast(data, C.POINTER(C.c_uint8)), shape=(height * pitch,))
            px = buf.reshape(height, pitch // 4, 4)[:, :width]
            self.frame = px[:, :, 2::-1].copy()   # BGRX -> RGB
        else:
            buf = np.ctypeslib.as_array(C.cast(data, C.POINTER(C.c_uint16)), shape=(height * pitch // 2,))
            px = buf.reshape(height, pitch // 2)[:, :width].astype(np.uint32)
            if self.pixel_format == PIXEL_RGB565:
                r, g, b = (px >> 11) & 0x1F, (px >> 5) & 0x3F, px & 0x1F
                rgb = np.stack([r << 3 | r >> 2, g << 2 | g >> 4, b << 3 | b >> 2], axis=-1)
            else:
                r, g, b = (px >> 10) & 0x1F, (px >> 5) & 0x1F, px & 0x1F
                rgb = np.stack([r << 3 | r >> 2, g << 3 | g >> 2, b << 3 | b >> 2], axis=-1)
            self.frame = rgb.astype(np.uint8)
        self.frame_serial += 1

    def _audio(self, left: int, right: int) -> None:
        self.audio += int(left & 0xFFFF).to_bytes(2, "little") + int(right & 0xFFFF).to_bytes(2, "little")

    def _audio_batch(self, data, frames: int) -> int:
        self.audio += C.string_at(data, frames * 4)
        return frames

    def _input(self, port: int, device: int, index: int, button: int) -> int:
        if port >= len(self.buttons) or device != DEVICE_JOYPAD:
            return 0
        mask = self.buttons[port]
        if button == JOYPAD_MASK:
            return mask
        return 1 if mask & (1 << button) else 0

    # -- control ----------------------------------------------------------
    def load(self, game: str | Path) -> Info:
        if self.loaded:
            self.lib.retro_unload_game()
        gi = GameInfo(str(game).encode(), None, 0, None)
        self._game = gi
        if not self.lib.retro_load_game(C.byref(gi)):
            raise RuntimeError(f"core refused to load {game}")
        self.loaded = True
        av = AvInfo()
        self.lib.retro_get_system_av_info(C.byref(av))
        self.lib.retro_set_controller_port_device(0, DEVICE_JOYPAD)
        self.info = Info(self.system.library_name.decode(), self.system.library_version.decode(),
                         (self.system.valid_extensions or b"").decode(), av.timing.fps,
                         av.timing.sample_rate, av.geometry.aspect_ratio or 4 / 3)
        return self.info

    def run(self, frames: int = 1) -> None:
        for _ in range(frames):
            self.lib.retro_run()

    def open_tray(self) -> None:
        """Open the disc tray (the game sees the lid open)."""
        if self.disk is None:
            raise RuntimeError("this core offers no disc control")
        self.disk.set_eject_state(True)

    def close_tray(self, game: str | Path) -> None:
        """Put `game` in the open tray and close it. PCSX ReARMed reports the
        lid closed two seconds of wall-clock time later."""
        if self.disk is None:
            raise RuntimeError("this core offers no disc control")
        gi = GameInfo(str(game).encode(), None, 0, None)
        self._game = gi
        if not self.disk.replace_image_index(self.disk.get_image_index(), C.byref(gi)):
            raise RuntimeError(f"core refused disc {game}")
        self.disk.set_eject_state(False)

    def reset(self) -> None:
        self.lib.retro_reset()

    def take_audio(self) -> bytes:
        out = bytes(self.audio)
        self.audio.clear()
        return out

    def set_option(self, key: str, value: str) -> None:
        self.options[key] = value
        self.options_dirty = True

    def save_state(self) -> bytes:
        size = self.lib.retro_serialize_size()
        buf = C.create_string_buffer(size)
        if not self.lib.retro_serialize(buf, C.c_size_t(size)):
            raise RuntimeError("core could not save state")
        return buf.raw

    def load_state(self, blob: bytes) -> None:
        if not self.lib.retro_unserialize(blob, C.c_size_t(len(blob))):
            raise RuntimeError("core could not load state")

    def ram(self) -> np.ndarray:
        """System RAM as a writable uint8 array (2 MiB on a PS1)."""
        ptr = self.lib.retro_get_memory_data(MEMORY_SYSTEM_RAM)
        size = self.lib.retro_get_memory_size(MEMORY_SYSTEM_RAM)
        if not ptr or not size:
            return np.zeros(0, dtype=np.uint8)
        return np.ctypeslib.as_array(C.cast(ptr, C.POINTER(C.c_uint8)), shape=(size,))

    def save_ram(self) -> np.ndarray:
        """Memory card 1 as a writable uint8 array (128 KiB, the raw .mcd/.mcr
        image); empty if the core keeps none. Write a card in before the game
        reads it (Continue) to insert it; read it after a save to take it out."""
        ptr = self.lib.retro_get_memory_data(MEMORY_SAVE_RAM)
        size = self.lib.retro_get_memory_size(MEMORY_SAVE_RAM)
        if not ptr or not size:
            return np.zeros(0, dtype=np.uint8)
        return np.ctypeslib.as_array(C.cast(ptr, C.POINTER(C.c_uint8)), shape=(size,))

    def close(self) -> None:
        self.resources.close()
        self.movement_copy = None
        if self.loaded:
            self.lib.retro_unload_game()
            self.loaded = False
        self.lib.retro_deinit()
