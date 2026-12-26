"""The inside of an agent's sandbox, in a network namespace of its own: bring up loopback, start the process that
relays a local port to the model's unix socket, confine this one with Landlock and a seccomp filter and run the
command.

Landlock does not speak of a file's mode, owner, times or extended attributes, and where the command's user owns a
file, as every file of root's looks to it on a shared mount, the kernel would let it change them. The calls that do
are filtered: they answer that they did it and do nothing.

    python3 -I netns.py LANDLOCK SOCKET PORT READABLE:READABLE:... WRITABLE COMMAND...

LANDLOCK is kernel/landlock.py. sandbox.py starts this as the first process of the namespaces.

A network namespace does not separate unix sockets that have a path, and Landlock does not say who may connect to
one. The command can therefore make no unix socket at all: what it reaches is the loopback of its own namespace,
where only the relay listens. The relay is a process apart, forked before the confinement, so the command can
neither trace it nor write its memory.
"""

import ctypes
import errno
import importlib.util
import os
import platform
import socket
import struct
import subprocess
import sys
import threading

PR_SET_SECCOMP, SECCOMP_MODE_FILTER = 22, 2
AUDIT_ARCH_X86_64, X32_SYSCALL = 0xC000003E, 0x40000000
NR_SOCKET, NR_SOCKETPAIR, NR_IO_URING_SETUP = 41, 53, 425
# chmod, fchmod, chown, fchown, lchown, utime, the six of extended attributes, utimes, fchownat, futimesat, fchmodat,
# utimensat, fchmodat2, setxattrat, removexattrat (x86_64)
ATTRIBUTES = (90, 91, 92, 93, 94, 132, 188, 189, 190, 197, 198, 199, 235, 260, 261, 268, 280, 452, 463, 466)
AF_UNIX, AF_INET, AF_INET6, AF_NETLINK, SOCK_STREAM = 1, 2, 10, 16, 1
ALLOW, ERRNO = 0x7FFF0000, 0x00050000
LOAD, EQUAL, AT_LEAST, AND, RETURN = 0x20, 0x15, 0x35, 0x54, 0x06
# Offsets in struct seccomp_data.
NUMBER, ARCH, FIRST, SECOND = 0, 4, 16, 24

# (operation, value, label where it holds, label where it does not); None is the next line.
FILTER = (
    (LOAD, ARCH),
    (EQUAL, AUDIT_ARCH_X86_64, None, "deny"),  # a 32-bit call has numbers of its own
    (LOAD, NUMBER),
    (AT_LEAST, X32_SYSCALL, "deny", None),
    (EQUAL, NR_IO_URING_SETUP, "absent", None),  # it makes sockets and sets attributes by itself
    *((EQUAL, number, "nothing", None) for number in ATTRIBUTES),
    (EQUAL, NR_SOCKET, "socket", None),
    (EQUAL, NR_SOCKETPAIR, "pair", "allow"),
    "socket",
    (LOAD, FIRST),
    (EQUAL, AF_INET, "allow", None),
    (EQUAL, AF_INET6, "allow", None),
    (EQUAL, AF_NETLINK, "allow", "deny"),
    "pair",  # a stream pair is two ends of one pipe; a datagram pair could be sent to any path
    (LOAD, FIRST),
    (EQUAL, AF_UNIX, None, "deny"),
    (LOAD, SECOND),
    (AND, 0xF),
    (EQUAL, SOCK_STREAM, "allow", "deny"),
    "allow",
    (RETURN, ALLOW),
    "deny",
    (RETURN, ERRNO | errno.EPERM),
    "absent",
    (RETURN, ERRNO | errno.ENOSYS),
    "nothing",
    (RETURN, ERRNO),  # no error: the call succeeded
)


def assembled(lines):
    """The filter's ``struct sock_filter``s, jumps to labels counted."""
    at, operations = {}, []
    for line in lines:
        if isinstance(line, str):
            at[line] = len(operations)
        else:
            operations.append(line)
    out = b""
    for n, (operation, value, *jumps) in enumerate(operations):
        offsets = [0 if label is None else at[label] - n - 1 for label in jumps or (None, None)]
        out += struct.pack("=HBBI", operation, *offsets, value)
    return out


def only_ip_sockets(libc):
    """Filter the system calls of this thread and of what it starts, for good. Needs no_new_privs, which the
    Landlock confinement has set."""
    if platform.machine() != "x86_64":
        raise OSError("the socket filter knows the system calls of x86_64 only")
    code = assembled(FILTER)
    held = ctypes.create_string_buffer(code)
    # struct sock_fprog: the number of operations, padded to the pointer's alignment, and where they are
    program = ctypes.create_string_buffer(struct.pack("HxxxxxxP", len(code) // 8, ctypes.addressof(held)))
    if libc.prctl(PR_SET_SECCOMP, ctypes.c_ulong(SECCOMP_MODE_FILTER), program, 0, 0):
        raise OSError(ctypes.get_errno(), "the socket filter was not taken")


def pump(source, target):
    try:
        while data := source.recv(65536):
            target.sendall(data)
    except OSError:
        pass
    finally:
        for end, how in ((target, socket.SHUT_WR), (source, socket.SHUT_RD)):
            try:
                end.shutdown(how)
            except OSError:
                pass


def relay(server, path):
    while True:
        here, _ = server.accept()
        there = socket.socket(socket.AF_UNIX)
        try:
            there.connect(path)
        except OSError:
            here.close()
            continue
        for ends in ((here, there), (there, here)):
            threading.Thread(target=pump, args=ends, daemon=True).start()


def start_relay(server, path):
    """The relay as a process of its own, which holds none of the command's pipes; it ends with the namespace."""
    if os.fork():
        return
    try:
        nothing = os.open(os.devnull, os.O_RDWR)
        for stream in (0, 1, 2):
            os.dup2(nothing, stream)
        relay(server, path)
    finally:
        os._exit(1)


def main(landlock_file, socket_path, port, readable, writable, *command):
    subprocess.run(["ip", "link", "set", "lo", "up"], check=True)
    server = socket.create_server(("127.0.0.1", int(port)))
    start_relay(server, socket_path)
    server.close()
    spec = importlib.util.spec_from_file_location("landlock", landlock_file)
    landlock = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(landlock)
    landlock.confine(readable.split(":"), writable)
    only_ip_sockets(landlock.libc)
    # Without the handlers' clean-up: the namespace ends with this process.
    os._exit(landlock.run(list(command)))


if __name__ == "__main__":
    main(*sys.argv[1:])
