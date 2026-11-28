"""torchpeak.runtime — see the package root docstring."""
import atexit
import importlib
import importlib.metadata
import os
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import warnings

import torch

AMP = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
_LAZY_BACKENDS = {"tpu": "torch_tpu", "npu": "torch_npu", "musa": "torch_musa"}


def _lazy_import_backend(attr):
    ext = _LAZY_BACKENDS.get(attr)
    if ext and getattr(torch, attr, None) is None:
        try:
            importlib.import_module(ext)
        except ImportError:
            pass


def _accelerator_for(dev):
    """Return torch.accelerator when it corresponds to `dev` (non-CPU). TorchTPU exposes
    memory/sync/index helpers on torch.accelerator rather than torch.tpu (and marks direct
    torch.tpu.is_available / current_device calls internal)."""
    if dev.type == "cpu":
        return None
    acc = getattr(torch, "accelerator", None)
    if acc is None:
        return None
    try:
        if not acc.is_available():
            return None
        cur = acc.current_accelerator()
        return acc if cur is not None and cur.type == dev.type else None
    except Exception:
        return None


def _current_device_index(dev):
    acc = _accelerator_for(dev)
    if acc is not None and hasattr(acc, "current_device_index"):
        try:
            return acc.current_device_index()
        except Exception:
            pass
    m = mod(dev)
    if m is not None and hasattr(m, "current_device"):
        try:
            return m.current_device()
        except Exception:
            pass
    return 0


# ---------------------------------------------------------------- device helpers
def pick_device(name):
    if name != "auto":
        _lazy_import_backend(name.split(":", 1)[0])
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    _lazy_import_backend("tpu")
    acc = getattr(torch, "accelerator", None)
    if acc is not None:
        try:
            if acc.is_available():
                cur = acc.current_accelerator()
                if cur is not None and cur.type != "cpu":
                    return torch.device(cur.type)
        except Exception:
            pass
    for attr in ("npu", "musa"):  # domestic cards phase 2: lazy-load vendor extensions
        _lazy_import_backend(attr)
        m = getattr(torch, attr, None)
        if m is not None and m.is_available():
            return torch.device(attr)
    return torch.device("cpu")


def mod(dev):
    return getattr(torch, dev.type, None)  # torch.cuda / torch.xpu / torch.mps / torch.tpu / torch.cpu


def sync(dev):
    acc = _accelerator_for(dev)
    if acc is not None and hasattr(acc, "synchronize"):
        acc.synchronize(dev) if dev.index is not None else acc.synchronize()
        return
    m = mod(dev)
    if m is not None and hasattr(m, "synchronize"):
        m.synchronize()


def reset_peak(dev):
    acc = _accelerator_for(dev)
    if acc is not None and hasattr(acc, "reset_peak_memory_stats"):
        try:
            acc.reset_peak_memory_stats(dev) if dev.index is not None else acc.reset_peak_memory_stats()
            return
        except Exception:
            pass
    m = mod(dev)
    if m is not None and hasattr(m, "reset_peak_memory_stats"):
        try:
            m.reset_peak_memory_stats()
        except Exception:
            pass


def peak_gb(dev):
    acc = _accelerator_for(dev)
    if acc is not None and hasattr(acc, "max_memory_allocated"):
        try:
            val = acc.max_memory_allocated(dev) if dev.index is not None else acc.max_memory_allocated()
            return round(val / 1e9, 2)
        except Exception:
            pass
    m = mod(dev)
    if m is not None and hasattr(m, "max_memory_allocated"):
        try:
            return round(m.max_memory_allocated() / 1e9, 2)
        except Exception:
            return None
    return None


def peak_reserved_gb(dev):
    """Caching-allocator reserved bytes; on iGPU/UMA this diverges a lot from allocated, so record both."""
    acc = _accelerator_for(dev)
    if acc is not None and hasattr(acc, "max_memory_reserved"):
        try:
            val = acc.max_memory_reserved(dev) if dev.index is not None else acc.max_memory_reserved()
            return round(val / 1e9, 2)
        except Exception:
            pass
    m = mod(dev)
    if m is not None and hasattr(m, "max_memory_reserved"):
        try:
            return round(m.max_memory_reserved() / 1e9, 2)
        except Exception:
            return None
    return None


def empty_cache(dev):
    acc = _accelerator_for(dev)
    if acc is not None and hasattr(acc, "empty_cache"):
        try:
            acc.empty_cache()
            return
        except Exception:
            pass
    m = mod(dev)
    if m is not None and hasattr(m, "empty_cache"):
        try:
            m.empty_cache()
        except Exception:
            pass


def last_level_cache_mb(dev):
    """Last-level (L2) cache size in MiB, or None when the backend does not expose it. Used to tell a
    cache-resident microbenchmark from a DRAM-regime one: the same working set is DRAM traffic on a
    small-L2 part and an L2 hit on a large-L2 part, so the size alone does not decide the regime."""
    try:
        if dev.type == "cuda":
            index = dev.index if dev.index is not None else torch.cuda.current_device()
            p = torch.cuda.get_device_properties(index)
        elif dev.type == "xpu":
            index = dev.index if dev.index is not None else torch.xpu.current_device()
            p = torch.xpu.get_device_properties(index)
        elif dev.type == "tpu":
            m = mod(dev)
            index = dev.index if dev.index is not None else _current_device_index(dev)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p = m.get_device_properties(index) if m is not None and hasattr(m, "get_device_properties") else None
            if p is None:
                return None
        elif dev.type in ("npu", "musa"):
            m = mod(dev)
            index = dev.index if dev.index is not None else m.current_device()
            p = m.get_device_properties(index)
        else:
            return None
    except Exception:
        return None
    for attr in ("L2_cache_size", "last_level_cache_size"):
        size = getattr(p, attr, None)
        if size:
            return round(size / 2 ** 20, 1)
    return None


def device_info(dev):
    info = {"device_type": dev.type, "device_index": dev.index,
            "name": platform.processor() or platform.machine(), "backend": dev.type, "total_mem_gb": None}
    try:
        if dev.type == "cuda":
            index = dev.index if dev.index is not None else torch.cuda.current_device()
            p = torch.cuda.get_device_properties(index)
            info.update(device_index=index, name=p.name, total_mem_gb=round(p.total_memory / 1e9, 1),
                        backend="rocm " + torch.version.hip if torch.version.hip else "cuda " + str(torch.version.cuda),
                        compute_capability=torch.cuda.get_device_capability(index),
                        compute_units=p.multi_processor_count)
        elif dev.type == "xpu":
            index = dev.index if dev.index is not None else torch.xpu.current_device()
            p = torch.xpu.get_device_properties(index)
            info.update(device_index=index, name=p.name, total_mem_gb=round(p.total_memory / 1e9, 1),
                        backend=f"xpu {torch.version.xpu or 'unknown'}",
                        driver_version=getattr(p, "driver_version", None),
                        platform_name=getattr(p, "platform_name", None), uuid=str(getattr(p, "uuid", "")),
                        compute_units=getattr(p, "max_compute_units", None),
                        is_integrated_gpu=getattr(p, "is_integrated_gpu", None))
        elif dev.type == "tpu":
            m = mod(dev)
            index = dev.index if dev.index is not None else _current_device_index(dev)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p = m.get_device_properties(index) if m is not None and hasattr(m, "get_device_properties") else None
                name = getattr(p, "name", None)
                if not name and m is not None and hasattr(m, "get_device_name"):
                    name = m.get_device_name(index)
            total_mem = getattr(p, "total_memory", 0) or 0
            if not total_mem:
                acc = _accelerator_for(dev)
                if acc is not None and hasattr(acc, "get_memory_info"):
                    try:
                        _, total_mem = acc.get_memory_info(index)
                    except Exception:
                        pass
            tpu_ver = getattr(torch.version, "tpu", None)
            if not tpu_ver:
                try:
                    tpu_ver = importlib.metadata.version("torch_tpu")
                except importlib.metadata.PackageNotFoundError:
                    tpu_ver = None
            info.update(device_index=index, name=name or "tpu",
                        total_mem_gb=round(total_mem / 1e9, 1) or None,
                        backend=f"tpu {tpu_ver or ''}".strip(),
                        compute_units=getattr(p, "multi_processor_count", None))
        elif dev.type in ("npu", "musa"):
            m = mod(dev)
            index = dev.index if dev.index is not None else m.current_device()
            p = m.get_device_properties(index)
            info.update(device_index=index, name=getattr(p, "name", dev.type),
                        total_mem_gb=round(getattr(p, "total_memory", 0) / 1e9, 1) or None,
                        backend=f"{dev.type} {getattr(torch.version, dev.type, None) or ''}".strip(),
                        compute_units=getattr(p, "multi_processor_count", None))
    except Exception as e:
        info["info_error"] = str(e)
    cache_mb = last_level_cache_mb(dev)
    if cache_mb is not None:
        info["last_level_cache_mb"] = cache_mb
    return info


# ---------------------------------------------------------------- vendor capability probes
# Some vendor stacks ship a torch extension or compiler whose mismatch with the installed torch is
# not a Python exception: the dynamic loader kills the process, or the codegen path faults, before
# any except-block can run. Rows driven through those paths are therefore gated by an out-of-process
# probe; the parent process only touches a path a child process survived.
_CANARY = r"""
import sys
import torch

dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[sys.argv[1]]
kind = sys.argv[2]
numel = 1 << 16
x = torch.randn(numel, device="cuda", dtype=dtype)

if kind == "compile":
    def chain(t):
        for _ in range(4):
            t = t * 1.0001 + 0.0001
        return t
    y = torch.compile(chain)(x)
elif kind == "triton":
    import triton
    import triton.language as tl

    @triton.jit
    def k(ptr, out, n, BLOCK: tl.constexpr, CHAIN: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        v = tl.load(ptr + offs, mask=m)
        c1 = tl.full((), 1.0001, v.dtype)
        c2 = tl.full((), 0.0001, v.dtype)
        for _ in tl.static_range(CHAIN):
            v = v * c1 + c2
        tl.store(out + offs, v, mask=m)

    y = torch.empty_like(x)
    k[(numel // 1024,)](x, y, numel, BLOCK=1024, CHAIN=4)
else:
    raise SystemExit("unknown kind: " + kind)

torch.cuda.synchronize()
print(float(y[0]))
"""

_PATH_OK = {}
_PATH_DETAIL = {}


def _canary_tail(stderr):
    """First line that looks like a real compiler error, else the last non-empty line."""
    lines = [ln.strip() for ln in stderr.decode(errors="replace").splitlines() if ln.strip()]
    for ln in lines:
        if "error" in ln.lower():
            return ln[:100]
    return (lines[-1] if lines else "")[:100]


def path_works(kind, dtype_name, timeout=120):
    """Return True when `kind` ('compile' for a small Inductor-fused chain, 'triton' for a small
    native Triton kernel) runs to completion on `dtype_name`. A vendor codegen crash (e.g. Triton
    emitting LLVM IR its own ComGR rejects) is a SIGSEGV inside the process, so the probe runs it in
    a throwaway subprocess — written to a real file, because triton.jit needs inspect.getsource().
    Off by default (--path-canary): on a working stack the probe produces nothing but ~30 s per
    dtype of extra compiles. Results are cached per process."""
    key = (kind, dtype_name)
    if key not in _PATH_OK:
        tmp = None
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
                f.write(_CANARY)
                tmp = f.name
            p = subprocess.run([sys.executable, tmp, dtype_name, kind],
                               capture_output=True, timeout=timeout)
            rc = p.returncode
            _PATH_OK[key] = rc == 0
            if rc == 0:
                _PATH_DETAIL[key] = "ok"
            elif rc < 0:
                _PATH_DETAIL[key] = f"killed by signal {-rc} ({_canary_tail(p.stderr)})"
            else:
                _PATH_DETAIL[key] = f"exit {rc} ({_canary_tail(p.stderr)})"
        except (OSError, subprocess.TimeoutExpired) as e:
            _PATH_OK[key] = False
            _PATH_DETAIL[key] = type(e).__name__
        finally:
            if tmp:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
    return _PATH_OK[key]


def path_failure(kind, dtype_name):
    """Human-readable reason recorded by the last path_works() probe for this (kind, dtype)."""
    return _PATH_DETAIL.get((kind, dtype_name), "not probed")


def find_ocloc():
    """Locate the ocloc compiler; returns (path or None, source). shutil.which only finds an unversioned ocloc on PATH;
    some distros (e.g. AOSC) install only versioned ocloc-<ver> without a symlink, so also scan /usr/bin etc. for the highest version;
    Debian/Ubuntu's intel-opencl-icd layout hides it in /usr/lib/x86_64-linux-gnu/intel-opencl/bin/."""
    path = shutil.which("ocloc")
    if path:
        return path, "path"
    libdir = "/usr/lib/x86_64-linux-gnu/intel-opencl/bin/ocloc"
    if os.access(libdir, os.X_OK):
        return libdir, "libdir"
    best, best_ver = None, (0,)
    for d in ("/usr/bin", "/usr/local/bin"):
        try:
            names = os.listdir(d)
        except OSError:
            continue
        for name in names:
            stem, sep, ver = name.partition("-")
            if stem != "ocloc" or not sep or not ver:
                continue
            try:
                key = tuple(int(p) for p in ver.split("."))
            except ValueError:
                continue
            if key > best_ver:
                best, best_ver = os.path.join(d, name), key
    return (best, "versioned") if best else (None, None)

def ensure_ocloc_on_path():
    """Triton-XPU spawns subprocesses with bare name 'ocloc' when producing zebin (triton/backends/intel/compiler.py),
    so XPU compile hits FileNotFoundError on distros with no symlink (e.g. AOSC ships only /usr/bin/ocloc-<ver>).
    This creates a user-level shim: ~/.cache/torchpeak/bin/ocloc -> real binary, prepended to this process's PATH,
    with cleanup registered: normal exit goes through atexit, and Ctrl-C/SIGTERM turned into SystemExit also goes through atexit;
    SIGKILL cannot be intercepted — the leftover symlink is compared by realpath on the next run, reused/retargeted, and cleaned at that exit.
    Returns the shim description (recorded in the fingerprint) or None. System-wide equivalent: sudo ln -s /usr/bin/ocloc-<ver> /usr/local/bin/ocloc"""
    path, source = find_ocloc()
    if not path or source not in ("versioned", "libdir"):
        return None
    shim_dir = os.path.join(os.path.expanduser("~"), ".cache", "torchpeak", "bin")
    link = os.path.join(shim_dir, "ocloc")
    target = os.path.realpath(path)
    try:
        if os.path.lexists(link) and os.path.realpath(link) != target:
            os.remove(link)
        if not os.path.lexists(link):
            os.makedirs(shim_dir, exist_ok=True)
            os.symlink(path, link)
        os.environ["PATH"] = shim_dir + os.pathsep + os.environ["PATH"]
    except OSError:
        return None

    global _SHIM_LINK, _SHIM_TARGET
    _SHIM_LINK, _SHIM_TARGET = link, target
    atexit.register(_shim_cleanup)

    def shim_signal(signum, frame):
        raise SystemExit(128 + signum)  # take the normal exit path so atexit reclaims the symlink

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            if signal.getsignal(sig) in (signal.SIG_DFL, signal.SIG_IGN):
                signal.signal(sig, shim_signal)
        except (ValueError, OSError):
            pass
    return f"{link} -> {path}"


_SHIM_LINK = None
_SHIM_TARGET = None


def _shim_cleanup():
    global _SHIM_LINK, _SHIM_TARGET
    link, target = _SHIM_LINK, _SHIM_TARGET
    _SHIM_LINK = _SHIM_TARGET = None
    if link and os.path.lexists(link):
        try:
            if os.path.realpath(link) == target:  # only remove our own link; leave it if it points elsewhere
                os.remove(link)
        except OSError:
            pass


def runtime_info():
    packages = {}
    for name in ("torchvision", "transformers", "torch_npu", "torch_musa", "torch_tpu"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    triton_version = None
    for pkg in ("triton", "pytorch-triton-xpu", "pytorch-triton"):
        try:
            triton_version = f"{pkg}=={importlib.metadata.version(pkg)}"
            break
        except importlib.metadata.PackageNotFoundError:
            continue
    ocloc_path, ocloc_source = find_ocloc()
    ocloc_version = None
    if ocloc_path:
        try:
            out = subprocess.run([ocloc_path, "--version"], capture_output=True, text=True,
                                 timeout=10).stdout
            ocloc_version = next((ln.strip() for ln in out.splitlines() if ln.strip()), None)
        except (OSError, subprocess.TimeoutExpired):
            pass
    cuda_driver = None
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version,clocks.max.sm,power.limit",
                                  "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.strip()
            cuda_driver = out.splitlines()[0] if out else None
        except (OSError, subprocess.TimeoutExpired, IndexError):
            pass
    cpu_governor = None
    try:
        with open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor") as f:
            cpu_governor = f.read().strip()
    except OSError:
        pass
    relevant_env = {k: v for k, v in os.environ.items()
                    if k.startswith(("TORCH", "TRITON", "ZE_", "ONEAPI", "NEO", "HIP", "MIOPEN", "XPU",
                                     "TPU", "XLA", "LIBTPU", "PJRT"))}
    return {
        "torch_git": torch.version.git_version,
        "cuda": torch.version.cuda,
        "hip": torch.version.hip,
        "xpu": getattr(torch.version, "xpu", None),
        "tpu": getattr(torch.version, "tpu", None) or packages.get("torch_tpu"),
        "npu": getattr(torch.version, "npu", None),
        "musa": getattr(torch.version, "musa", None),
        "triton": triton_version,
        "packages": packages,
        "ocloc_path": ocloc_path,
        "ocloc_source": ocloc_source,
        "ocloc_version": ocloc_version,
        "cuda_driver": cuda_driver,
        "cpu_governor": cpu_governor,
        "relevant_env": relevant_env,
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
    }

