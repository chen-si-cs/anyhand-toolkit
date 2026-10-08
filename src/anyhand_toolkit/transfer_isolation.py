"""Per-operation subprocess isolation with Windows/Linux memory limits."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


class WorkerFailure(RuntimeError):
    pass


class WindowsJob:
    """Limit a child process and kill it if its job handle closes."""

    def __init__(self, process, memory_mib):
        self.handle = None
        if os.name != "nt":
            return
        import ctypes
        from ctypes import wintypes
        class BASIC(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong),
                        ("PerJobUserTimeLimit", ctypes.c_longlong), ("LimitFlags", wintypes.DWORD),
                        ("MinimumWorkingSetSize", ctypes.c_size_t), ("MaximumWorkingSetSize", ctypes.c_size_t),
                        ("ActiveProcessLimit", wintypes.DWORD), ("Affinity", ctypes.c_size_t),
                        ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]
        class IO(ctypes.Structure):
            _fields_ = [(name, ctypes.c_ulonglong) for name in
                        ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                         "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]
        class EXTENDED(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", BASIC), ("IoInfo", IO),
                        ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        kernel.CreateJobObjectW.restype = wintypes.HANDLE
        kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        kernel.SetInformationJobObject.restype = wintypes.BOOL
        kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle.restype = wintypes.BOOL
        self.kernel = kernel
        handle = kernel.CreateJobObjectW(None, None)
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        self.handle = handle
        limits = EXTENDED()
        limits.BasicLimitInformation.LimitFlags = 0x100 | 0x2000  # PROCESS_MEMORY | KILL_ON_JOB_CLOSE
        limits.ProcessMemoryLimit = memory_mib * 1024 * 1024
        if not kernel.SetInformationJobObject(handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            error = ctypes.WinError(ctypes.get_last_error())
            self.close()
            raise error
        if not kernel.AssignProcessToJobObject(handle, wintypes.HANDLE(int(process._handle))):
            error = ctypes.WinError(ctypes.get_last_error())
            self.close()
            raise error

    def close(self):
        if self.handle:
            self.kernel.CloseHandle(self.handle)
            self.handle = None


def run_worker(request, scratch, *, timeout=300, memory_mib=2048, progress=None):
    scratch = Path(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="worker-", dir=scratch) as directory:
        root = Path(directory)
        request_path, reply_path, gate = root / "request.json", root / "reply.json", root / "go"
        progress_path = root / "progress.json"
        request_path.write_text(json.dumps({**request, "progress_path": str(progress_path),
                                           "memory_mib": memory_mib}), encoding="utf-8")
        seen = {}

        def read_progress():
            if progress is None or not progress_path.exists():
                return
            try:
                if progress_path.stat().st_size > 8192:
                    raise WorkerFailure("Worker progress exceeded size limit")
                values = json.loads(progress_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return  # A progress snapshot is advisory, never the validation reply.
            for phase, value in values.items():
                if seen.get(phase) != value:
                    progress(phase, *value)
                    seen[phase] = value
        # Do not give network credentials to archive workers.
        env = {k: v for k, v in os.environ.items()
               if k.upper() not in {"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "DATAVERSE_TOKEN"}}
        # Large BLAS thread pools can reserve more virtual address space than
        # a Linux worker's memory budget before any archive is decoded.
        for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[name] = "1"
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        job = None
        with (root / "log.txt").open("wb") as log:
            process = subprocess.Popen([sys.executable, "-m", "anyhand_toolkit.transfer_worker",
                                        "--request", str(request_path), "--reply", str(reply_path),
                                        "--gate", str(gate)], stdout=log, stderr=log, env=env,
                                       creationflags=flags)
            try:
                job = WindowsJob(process, memory_mib)
                gate.touch()
                deadline = time.monotonic() + timeout
                while True:
                    read_progress()
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise WorkerFailure(f"Archive worker timed out after {timeout} seconds")
                    try:
                        process.wait(timeout=min(.1, remaining))
                        break
                    except subprocess.TimeoutExpired:
                        continue
                read_progress()
                if not reply_path.exists():
                    raise WorkerFailure(f"Archive worker exited without a report (exit {process.returncode})")
                if reply_path.stat().st_size > 8 * 1024 * 1024:
                    raise WorkerFailure("Worker reply exceeded size limit")
                reply = json.loads(reply_path.read_text(encoding="utf-8"))
                if not reply.get("ok"):
                    raise WorkerFailure(f"{reply.get('error_type')}: {reply.get('error')}")
                return reply["result"]
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
                if job:
                    job.close()
