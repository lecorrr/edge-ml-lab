"""The Cortex-M builds' results: the replay check in QEMU and each part's footprint.

`make firmware-cortexm` builds firmware/common for each core and kernel set into
build/cortexm/<core>-<kernels>; this module runs every QEMU image there, reads every part's image
with binutils, and turns both into a run record and a report. Run under `qemu -icount shift=0`,
the firmware counts instructions rather than time (firmware/cortexm/cortexm_main.cc), so the
per-window figures are deterministic.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from edgeml.sensors.contracts import SensorsError

MACHINES = {"cortex-m4": "mps2-an386", "cortex-m33": "mps2-an505"}
KERNELS = ("cmsis_nn", "reference")
QEMU_TIMEOUT_S = 600
TOOL_TIMEOUT_S = 60
FLASH_SECTIONS = (
    ".vectors",
    ".text",
    ".ARM.extab",
    ".ARM.exidx",
    ".preinit_array",
    ".init_array",
    ".fini_array",
    ".data",
)
RAM_SECTIONS = (".data", ".bss", ".heap", ".stack")
CHECK_DATA = (
    "kGoldenInput",
    "kGoldenOutput",
    "kGoldenResidual",
    "kStreamRows",
    "kStreamResiduals",
    "kStreamAlarms",
)


@dataclass(frozen=True)
class Emulated:
    """One QEMU image's run."""

    cpu: str
    kernels: str
    machine: str
    passed: bool
    thousand_instructions: float  # per window, quantise and invoke
    arena_used: int
    arena_size: int


@dataclass(frozen=True)
class PartImage:
    """One part's image as linked: what it takes of the part's flash and RAM, and of that what
    the model, the replay check's data, the tensor arena and the detector take."""

    part: str
    cpu: str
    flash_used: int
    flash_size: int
    ram_used: int
    ram_size: int
    model: int
    check_data: int
    arena: int
    detector: int


def parse_qemu_log(text: str) -> tuple[bool, float, int, int]:
    """(passed, thousand instructions per window, arena used, arena size) from the boot log."""
    passed = "edgeml: replay PASS" in text and "edgeml: boot checks passed" in text
    arena = re.search(r"edgeml: arena (\d+) of (\d+) bytes used", text)
    timing = re.search(r"edgeml: ([0-9.]+) us per window", text)
    if arena is None or timing is None:
        raise SensorsError("the QEMU log has no arena or timing line: the firmware did not finish")
    return passed, float(timing.group(1)), int(arena.group(1)), int(arena.group(2))


def parse_sections(text: str) -> dict[str, int]:
    """Section sizes from `arm-none-eabi-size -A`."""
    sizes = {}
    for line in text.splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[0].startswith(".") and fields[1].isdigit():
            sizes[fields[0]] = int(fields[1])
    return sizes


def parse_symbols(text: str) -> dict[str, int]:
    """Symbol sizes from `arm-none-eabi-nm -S -C`, keyed by the name's last component."""
    sizes: dict[str, int] = {}
    for line in text.splitlines():
        fields = line.split(maxsplit=3)
        if len(fields) == 4:
            name = fields[3].rsplit("::", 1)[-1]
            sizes[name] = sizes.get(name, 0) + int(fields[1], 16)
    return sizes


def parse_memory(script: str) -> tuple[int, int]:
    """(flash, RAM) sizes in bytes from a linker script's MEMORY block."""
    lengths = {}
    for region, length, unit in re.findall(
        r"(FLASH|RAM)\s*\([a-z]+\)\s*:.*?LENGTH\s*=\s*(\d+)([KM]?)", script
    ):
        lengths[region] = int(length) * {"": 1, "K": 1024, "M": 1024 * 1024}[unit]
    if set(lengths) != {"FLASH", "RAM"}:
        raise SensorsError("the linker script has no FLASH and RAM regions")
    return lengths["FLASH"], lengths["RAM"]


def part_image(elf: Path, cpu: str) -> PartImage:
    sections = parse_sections(_tool("arm-none-eabi-size", "-A", str(elf)))
    symbols = parse_symbols(_tool("arm-none-eabi-nm", "-S", "-C", str(elf)))
    flash_size, ram_size = parse_memory(elf.with_suffix(".ld").read_text())
    return PartImage(
        part=elf.stem,
        cpu=cpu,
        flash_used=sum(sections.get(name, 0) for name in FLASH_SECTIONS),
        flash_size=flash_size,
        ram_used=sum(sections.get(name, 0) for name in RAM_SECTIONS),
        ram_size=ram_size,
        model=symbols.get("g_model", 0),
        check_data=sum(symbols.get(name, 0) for name in CHECK_DATA),
        arena=symbols.get("g_arena", 0),
        detector=symbols.get("g_detector", 0),
    )


def run_qemu(build: Path, cpu: str, kernels: str) -> Emulated:
    machine = MACHINES[cpu]
    elf = build / f"{cpu}-{kernels}" / f"qemu-{machine}.elf"
    if not elf.is_file():
        raise SensorsError(f"{elf} is missing: run `make firmware-cortexm` to build it")
    command = [
        _which("qemu-system-arm"),
        "-machine",
        machine,
        "-cpu",
        cpu,
        "-icount",
        "shift=0",
        "-nographic",
        "-monitor",
        "none",
        "-serial",
        "none",
        "-semihosting-config",
        "enable=on,target=native",
        "-kernel",
        str(elf),
    ]
    try:
        done = subprocess.run(  # noqa: S603 (a fixed command on files this build made)
            command, capture_output=True, text=True, timeout=QEMU_TIMEOUT_S, check=False
        )
    except subprocess.TimeoutExpired as error:
        raise SensorsError(f"{elf}: QEMU did not finish in {QEMU_TIMEOUT_S} s") from error
    elf.with_name("qemu.log").write_text(done.stdout + done.stderr)
    passed, instructions, used, size = parse_qemu_log(done.stdout)
    return Emulated(
        cpu, kernels, machine, passed and done.returncode == 0, instructions, used, size
    )


def collect(build: Path) -> tuple[list[Emulated], list[PartImage]]:
    """Every QEMU run and every CMSIS-NN part image under `build`."""
    runs = [run_qemu(build, cpu, kernels) for cpu in MACHINES for kernels in KERNELS]
    parts = [
        part_image(elf, cpu)
        for cpu in MACHINES
        for elf in sorted((build / f"{cpu}-cmsis_nn").glob("*.elf"))
        if not elf.name.startswith("qemu-")
    ]
    return runs, parts


def markdown(runs: list[Emulated], parts: list[PartImage]) -> str:
    lines = [
        "| Core | QEMU board | Kernels | Replay | Instructions per window | Arena used |",
        "|---|---|---|---|---:|---:|",
    ]
    for r in runs:
        verdict = "PASS" if r.passed else "**FAIL**"
        lines.append(
            f"| {r.cpu} | {r.machine} | {r.kernels} | {verdict} "
            f"| {r.thousand_instructions * 1000:,.0f} | {r.arena_used:,} of {r.arena_size:,} B |"
        )
    lines += [
        "",
        "| Part | Core | Flash used | RAM used | Model | Replay data | Arena | Detector |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for p in parts:
        flash = (
            f"{_kib(p.flash_used)} of {_kib(p.flash_size)} ({_share(p.flash_used, p.flash_size)})"
        )
        ram = f"{_kib(p.ram_used)} of {_kib(p.ram_size)} ({_share(p.ram_used, p.ram_size)})"
        lines.append(
            f"| {p.part} | {p.cpu} | {flash} | {ram} | {_kib(p.model)} | {_kib(p.check_data)} "
            f"| {_kib(p.arena)} | {_kib(p.detector)} |"
        )
    return "\n".join(lines) + "\n"


def _kib(size: int) -> str:
    return f"{size / 1024:.1f} KiB"


def _share(used: int, size: int) -> str:
    return f"{100 * used / size:.0f}%"


def toolchain() -> dict[str, str]:
    """The compiler's and the emulator's version lines, for the run record."""
    return {
        "gcc": _tool("arm-none-eabi-gcc", "--version").splitlines()[0],
        "qemu": _tool("qemu-system-arm", "--version").splitlines()[0],
    }


def dependency_commits(deps: Path) -> dict[str, str]:
    """The commit of each checkout fetch_deps.sh made, for the run record."""
    commits = {}
    for name in ("tflite-micro", "CMSIS-NN", "flatbuffers"):
        commits[name] = _tool("git", "-C", str(deps / name), "rev-parse", "HEAD").strip()
    return commits


def _which(name: str) -> str:
    found = shutil.which(name)
    if found is None:
        raise SensorsError(f"{name} is not installed (apt: gcc-arm-none-eabi, qemu-system-arm)")
    return found


def _tool(name: str, *args: str) -> str:
    done = subprocess.run(  # noqa: S603 (binutils and emulators, found on PATH)
        [_which(name), *args], capture_output=True, text=True, timeout=TOOL_TIMEOUT_S, check=False
    )
    if done.returncode != 0:
        raise SensorsError(f"{name} {' '.join(args)} failed: {done.stderr.strip()}")
    return done.stdout
