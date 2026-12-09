"""The Cortex-M results: parsing the tools' output, and the command end to end on stand-in tools."""

from __future__ import annotations

import json
import stat
from pathlib import Path

import pytest

from edgeml.cli import EXIT_FAILED, EXIT_OK, main
from edgeml.sensors import cortexm
from edgeml.sensors.contracts import SensorsError

PASSING_LOG = """\
edgeml: model 5df6be6b8181, window 60 x 8, 10056 bytes, on qemu mps2-an386, Cortex-M4
edgeml: arena 3828 of 8480 bytes used
replay: golden vectors 6/6, 0 with differing int8 output, residual error 1.78e-16
edgeml: replay PASS
edgeml: 875.1 us per window (quantise and invoke), mean of 20, on qemu mps2-an386, Cortex-M4
edgeml: boot checks passed
"""
FAILING_LOG = PASSING_LOG.replace("replay PASS", "replay FAIL").replace("passed", "failed")
SIZE_OUTPUT = """\
stm32l432kc.elf  :
section             size        addr
.vectors              64   134217728
.text             203000   134217792
.ARM.exidx             8   134420792
.data                460   536870912
.bss               26700   536871376
.heap               4096   536898076
.stack              8192   536902172
.comment              38           0
.debug_info       121334           0
Total             392000
"""
NM_OUTPUT = """\
0801f4a0 00002748 R g_model
08023470 00002d00 r kGoldenInput
08022930 00000b40 r kGoldenOutput
080269f0 00005780 r kStreamRows
08026268 00000788 r kStreamResiduals
20004660 00002120 b (anonymous namespace)::g_arena
200001d0 00004488 b (anonymous namespace)::g_detector
08001000 00000010 T main
"""
SCRIPT = """\
MEMORY
{
  FLASH (rx) : ORIGIN = 0x08000000, LENGTH = 256K
  RAM (rwx) : ORIGIN = 0x20000000, LENGTH = 64K
}
INCLUDE "sections.ld"
"""


def test_a_qemu_log_gives_the_verdict_the_count_and_the_arena() -> None:
    assert cortexm.parse_qemu_log(PASSING_LOG) == (True, 875.1, 3828, 8480)
    assert cortexm.parse_qemu_log(FAILING_LOG)[0] is False
    with pytest.raises(SensorsError, match="did not finish"):
        cortexm.parse_qemu_log("edgeml: model 5df6, window 60 x 8\n")


def test_sections_symbols_and_memory_are_read_from_the_tools() -> None:
    sections = cortexm.parse_sections(SIZE_OUTPUT)
    assert sections[".text"] == 203000
    assert "Total" not in sections
    symbols = cortexm.parse_symbols(NM_OUTPUT)
    assert symbols["g_arena"] == 0x2120
    assert symbols["kStreamRows"] == 0x5780
    assert cortexm.parse_memory(SCRIPT) == (256 * 1024, 64 * 1024)
    with pytest.raises(SensorsError, match="no FLASH and RAM"):
        cortexm.parse_memory("MEMORY { ROM (rx) : ORIGIN = 0, LENGTH = 1M }")


def install_tools(bin_dir: Path, qemu_log: str) -> None:
    """Stand-ins for the cross tools and QEMU that print canned output."""
    tools = {
        "qemu-system-arm": f"cat <<'EOF'\n{qemu_log}EOF",
        "arm-none-eabi-size": f"cat <<'EOF'\n{SIZE_OUTPUT}EOF",
        "arm-none-eabi-nm": f"cat <<'EOF'\n{NM_OUTPUT}EOF",
        "arm-none-eabi-gcc": "echo 'arm-none-eabi-gcc (stand-in) 13.2.1'",
        "git": "echo 0123456789abcdef0123456789abcdef01234567",
    }
    bin_dir.mkdir()
    for name, body in tools.items():
        path = bin_dir / name
        path.write_text(f"#!/bin/sh\n{body}\n")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)


def make_build(build: Path) -> None:
    for cpu, machine in cortexm.MACHINES.items():
        for kernels in cortexm.KERNELS:
            directory = build / f"{cpu}-{kernels}"
            directory.mkdir(parents=True)
            (directory / f"qemu-{machine}.elf").write_bytes(b"\x7fELF")
            (directory / "stm32l432kc.elf").write_bytes(b"\x7fELF")
            (directory / "stm32l432kc.ld").write_text(SCRIPT)


@pytest.mark.parametrize(("log", "status"), [(PASSING_LOG, EXIT_OK), (FAILING_LOG, EXIT_FAILED)])
def test_the_command_records_every_run_and_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, log: str, status: int
) -> None:
    install_tools(tmp_path / "bin", log)
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}:/usr/bin:/bin")
    make_build(tmp_path / "build")
    model = tmp_path / "model"
    model.mkdir()
    (model / "model_config.h").write_text('#define MODEL_VERSION "5df6be6b8181"\n')
    argv = ["sensors", "cortexm", "--build", str(tmp_path / "build"), "--deps", str(tmp_path)]
    argv += ["--model", str(model), "--runs", str(tmp_path / "runs")]

    assert main(argv) == status

    (run,) = (tmp_path / "runs").iterdir()
    record = json.loads((run / "record.json").read_text())
    assert record["config"]["model_version"] == "5df6be6b8181"
    assert record["config"]["toolchain"]["gcc"] == "arm-none-eabi-gcc (stand-in) 13.2.1"
    emulated = record["metrics"]["emulated"]
    assert [(e["cpu"], e["kernels"]) for e in emulated] == [
        ("cortex-m4", "cmsis_nn"),
        ("cortex-m4", "reference"),
        ("cortex-m33", "cmsis_nn"),
        ("cortex-m33", "reference"),
    ]
    assert all(e["passed"] == (status == EXIT_OK) for e in emulated)
    (part,) = [p for p in record["metrics"]["parts"] if p["cpu"] == "cortex-m4"]
    assert part["flash_used"] == 64 + 203000 + 8 + 460
    assert part["ram_used"] == 460 + 26700 + 4096 + 8192
    assert part["check_data"] == 0x2D00 + 0xB40 + 0x5780 + 0x788
    report = (run / "report.md").read_text()
    assert "| stm32l432kc | cortex-m4 |" in report
    assert (tmp_path / "build" / "cortex-m4-cmsis_nn" / "qemu.log").read_text().startswith("edgeml")


def test_a_missing_image_or_tool_is_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SensorsError, match="make firmware-cortexm"):
        cortexm.run_qemu(tmp_path, "cortex-m4", "cmsis_nn")
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(SensorsError, match="arm-none-eabi-gcc is not installed"):
        cortexm.toolchain()
