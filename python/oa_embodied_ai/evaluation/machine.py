"""The machine an evaluation ran on. The same checkpoint on the same scenarios can give other results on another machine (#24), so the
report names it. Only what the run used: a library that was not loaded, or images that were not rendered, are null."""

import platform
import sys


def _cpu():
    """The processor's product name. platform.processor() gives only the architecture, or nothing, on most systems."""
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/cpuinfo") as file:
                return next(line.split(":", 1)[1].strip() for line in file if line.startswith("model name"))
        if sys.platform == "darwin":
            import subprocess
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True).stdout.strip()
        if sys.platform == "win32":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except Exception:   # a report without the name is better than no report
        pass
    return platform.processor() or None


def _os():
    name = platform.platform()
    try:   # platform.platform() names only the kernel on Linux
        return f"{platform.freedesktop_os_release()['PRETTY_NAME']}, {name}"
    except (OSError, KeyError):
        return name


def _renderer():
    """The graphics card and driver that drew the images, read from the OpenGL context the run left current; None without one."""
    try:
        from OpenGL import GL
        from OpenGL.platform import GetCurrentContext
        if not GetCurrentContext():
            return None
        return {name: value.decode() if value else None for name, value in
                (("device", GL.glGetString(GL.GL_RENDERER)), ("driver", GL.glGetString(GL.GL_VERSION)))}
    except Exception:   # no OpenGL on this machine, or no PyOpenGL
        return None


def machine_details():
    """Call it after the episodes and before the backend is closed. No host or user name."""
    versions = {name: getattr(sys.modules.get(name), "__version__", None) for name in ("torch", "numpy", "mujoco")}
    torch = sys.modules.get("torch")
    cuda = getattr(torch, "cuda", None)
    return {"os": _os(), "architecture": platform.machine(), "cpu": _cpu(), "python": platform.python_version(),
            **{name: None if version is None else str(version) for name, version in versions.items()},
            "cuda_device": cuda.get_device_name() if cuda is not None and cuda.is_initialized() else None,
            "renderer": _renderer()}
