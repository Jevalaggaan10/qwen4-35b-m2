#!/usr/bin/env python3
"""Probe this Mac for local inference: chip, memory state, GPU limit, measured bandwidth, tools.

usage: mac_probe.py [--file BIG_FILE] [--no-bench] [--out hardware.json]

--file is a large existing file on the volume that will hold the model (the GGUF itself is ideal); it is only read.
Changes nothing on the system. The bandwidth test compiles hwprobe.m into a temp folder (needs Xcode Command Line Tools).
"""
import argparse
import json
import pathlib
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent


def sh(*cmd, timeout=20):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout.strip() if r.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def sysctl(name, num=True):
    v = sh("sysctl", "-n", name)
    if not num:
        return v or None
    return int(v) if v.lstrip("-").isdigit() else None


def memory_state():
    """Live memory numbers. Also used by ab.py before and after each run."""
    vm = sh("vm_stat")
    page = int((re.search(r"page size of (\d+)", vm) or [0, 16384])[1])
    pages = {k.strip().strip('"'): int(v) for k, v in re.findall(r"^(.+?):\s+(\d+)\.", vm, re.M)}
    mib = lambda k: pages.get(k, 0) * page >> 20  # noqa: E731
    swap = re.search(r"used = ([\d.]+)M", sh("sysctl", "-n", "vm.swapusage"))
    level = sysctl("kern.memorystatus_vm_pressure_level")
    return {
        "free_mib": mib("Pages free"),
        "file_cache_mib": mib("File-backed pages"),
        "wired_mib": mib("Pages wired down"),
        "compressed_mib": mib("Pages occupied by compressor"),
        "swap_used_mib": round(float(swap[1])) if swap else None,
        "pressure": {1: "normal", 2: "warn", 4: "critical"}.get(level, level),
        "swapouts": pages.get("Swapouts"),
    }


def power_state():
    batt = sh("pmset", "-g", "batt")
    lpm = re.search(r"lowpowermode\s+(\d)", sh("pmset", "-g"))
    return {"on_ac": "AC Power" in batt if batt else None, "low_power_mode": bool(int(lpm[1])) if lpm else None}


def gpu_busy():
    """How busy other programs keep the GPU right now, in percent (median of 5 samples over 2 seconds)."""
    seen = []
    for _ in range(5):
        m = re.search(r'"Device Utilization %"=(\d+)', sh("/usr/sbin/ioreg", "-r", "-d", "1", "-c", "IOAccelerator"))
        if m:
            seen.append(int(m[1]))
        time.sleep(0.4)
    return sorted(seen)[len(seen) // 2] if seen else None


def not_ready():
    """Why timings taken now would be wrong, or None."""
    busy = gpu_busy()
    if (busy or 0) > 50:
        return f"another program keeps the GPU {busy}% busy (a browser tab, video, training, another agent). We saw this cost 6x. Wait or close it first"
    return "Low Power Mode is on: it lowers clocks" if power_state()["low_power_mode"] else None


def hwbench(big_file):
    clang = shutil.which("clang")
    if not clang:
        return {"error": "clang not found; install with: xcode-select --install"}
    with tempfile.TemporaryDirectory() as d:
        exe = pathlib.Path(d, "hwprobe")
        c = subprocess.run([clang, "-O3", "-fobjc-arc", "-framework", "Foundation", "-framework", "Metal",
                            "-o", str(exe), str(HERE / "hwprobe.m")], capture_output=True, text=True)
        if c.returncode:
            return {"error": "compile failed: " + c.stderr[-400:]}
        r = subprocess.run([str(exe)] + ([str(big_file)] if big_file else []), capture_output=True, text=True, timeout=180)
        return json.loads(r.stdout) if r.returncode == 0 else {"error": r.stderr[-400:]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", type=pathlib.Path)
    ap.add_argument("--no-bench", action="store_true")
    ap.add_argument("--out", type=pathlib.Path)
    a = ap.parse_args()
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        sys.exit("Apple Silicon only. (Under Rosetta, use a native arm64 Python.)")

    ram = sysctl("hw.memsize") >> 20
    feats = ["DotProd", "FP16", "BF16", "I8MM", "SME", "SME2"]
    gpu = sh("system_profiler", "SPDisplaysDataType", timeout=40)
    cores = re.search(r"Total Number of Cores: (\d+)", gpu)
    hw = {
        "chip": sysctl("machdep.cpu.brand_string", num=False),
        "model": sysctl("hw.model", num=False),
        "macos": platform.mac_ver()[0],
        "ram_mib": ram,
        "p_cores": sysctl("hw.perflevel0.physicalcpu"),
        "e_cores": sysctl("hw.perflevel1.physicalcpu"),
        "gpu_cores": int(cores[1]) if cores else None,
        "cpu_features": [f for f in feats if sysctl(f"hw.optional.arm.FEAT_{f}") == 1],
        "wired_limit_mb": sysctl("iogpu.wired_limit_mb"),
        "memory": memory_state(),
        "power": power_state(),
        "gpu_busy_percent": gpu_busy(),
        "disk_free_gib": shutil.disk_usage(pathlib.Path.home()).free >> 30,
        "tools": {t: shutil.which(t) for t in ("clang", "cmake", "llama-server", "llama-bench", "mlx_lm.server", "ollama", "xctrace")},
    }
    if not a.no_bench:
        hw["measured"] = hwbench(a.file)

    warn = []
    m, p = hw["memory"], hw["power"]
    if (m["swap_used_mib"] or 0) > 1024:
        warn.append(f"{m['swap_used_mib']} MiB of swap in use: close apps (or reboot) before measuring")
    if m["pressure"] in ("warn", "critical"):
        warn.append(f"memory pressure is {m['pressure']}")
    if p["on_ac"] is False:
        warn.append("on battery: plug in before measuring")
    if p["low_power_mode"]:
        warn.append("Low Power Mode is on: it lowers clocks")
    if (hw["gpu_busy_percent"] or 0) > 50:
        warn.append(f"other programs keep the GPU {hw['gpu_busy_percent']}% busy: bandwidth below is too low, probe again when it is idle")
    hw["warnings"] = warn
    text = json.dumps(hw, indent=2)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
