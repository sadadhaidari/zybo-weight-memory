"""Enforce a private committed-allocation budget on this benchmark process."""

import ctypes as C
from ctypes import wintypes as W

handles = []


class Basic(C.Structure):
    _fields_ = [
        ("process_time", C.c_int64),
        ("job_time", C.c_int64),
        ("flags", W.DWORD),
        ("min_ws", C.c_size_t),
        ("max_ws", C.c_size_t),
        ("active", W.DWORD),
        ("affinity", C.c_size_t),
        ("priority", W.DWORD),
        ("scheduling", W.DWORD),
    ]


class IO(C.Structure):
    _fields_ = [
        (n, C.c_uint64)
        for n in [
            "read_ops",
            "write_ops",
            "other_ops",
            "read_bytes",
            "write_bytes",
            "other_bytes",
        ]
    ]


class Limits(C.Structure):
    _fields_ = [
        ("basic", Basic),
        ("io", IO),
        ("process_memory", C.c_size_t),
        ("job_memory", C.c_size_t),
        ("peak_process", C.c_size_t),
        ("peak_job", C.c_size_t),
    ]


def enforce(limit):
    assert C.sizeof(Basic) == 64 and C.sizeof(Limits) == 144
    k = C.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.argtypes = [C.c_void_p, W.LPCWSTR]
    k.CreateJobObjectW.restype = W.HANDLE
    k.SetInformationJobObject.argtypes = [W.HANDLE, C.c_int, C.c_void_p, W.DWORD]
    k.SetInformationJobObject.restype = W.BOOL
    k.GetCurrentProcess.restype = W.HANDLE
    k.AssignProcessToJobObject.argtypes = [W.HANDLE, W.HANDLE]
    k.AssignProcessToJobObject.restype = W.BOOL
    k.SetErrorMode(2)
    handle = k.CreateJobObjectW(None, None)
    if not handle:
        raise C.WinError(C.get_last_error())
    limits = Limits()
    limits.basic.flags = 0x100
    limits.process_memory = limit
    if not k.SetInformationJobObject(handle, 9, C.byref(limits), C.sizeof(limits)):
        raise C.WinError(C.get_last_error())
    if not k.AssignProcessToJobObject(handle, k.GetCurrentProcess()):
        raise C.WinError(C.get_last_error())
    handles.append(handle)
