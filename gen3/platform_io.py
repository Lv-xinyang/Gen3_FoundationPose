"""Cross-platform terminal input and launcher hints for the Gen3 tools.

Windows reads keys through ``msvcrt``; POSIX reads them through
``termios``/``select``.  Both back ends expose the same ``kbhit()`` /
``getwch()`` contract, so the interactive demo loops are identical on either
platform.  ``launcher_hint()`` keeps user-facing instructions correct for the
platform the operator is typing on.
"""
import os
import sys

WINDOWS = os.name == 'nt'

if WINDOWS:
    import msvcrt

    def kbhit(timeout=0.0):
        """True when a key is waiting. msvcrt polls, so timeout is ignored."""
        return msvcrt.kbhit()

    def getwch():
        """Read one key without echo; arrow keys report a 0x00/0xE0 prefix."""
        return msvcrt.getwch()

else:
    import select
    import termios
    import tty

    def kbhit(timeout=0.0):
        """True when a key is waiting; waits up to timeout seconds."""
        if not _tty_stdin():
            return False
        ready, _, _ = select.select([sys.stdin], [], [], timeout)
        return bool(ready)

    def getwch():
        """Read one key without echo; arrow/function keys report '\\x00'."""
        fd = sys.stdin.fileno()
        previous = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            char = os.read(fd, 1).decode('utf-8', 'replace')
            if char == '\x1b' and kbhit(0.02):
                # Consume the rest of a CSI/SS3 sequence so an arrow key is not
                # mistaken for Esc (which exits the demo).
                while kbhit(0.005):
                    os.read(fd, 1)
                return '\x00'
            return char
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, previous)


def _tty_stdin():
    """True when stdin is a usable terminal."""
    try:
        return sys.stdin is not None and sys.stdin.isatty()
    except (AttributeError, ValueError):
        return False


def interactive_console():
    """True when single-key controls can be read from this process."""
    return _tty_stdin()


def require_interactive(parser, controls):
    """Stop with a platform-appropriate hint when keys cannot be read."""
    if interactive_console():
        return
    parser.error(f'{controls} controls need an interactive terminal on stdin; '
                 f'run this from a real terminal, for example "{launcher_hint("follow-demo")}". '
                 'Redirected, piped or background runs cannot read keys.')


def launcher_hint(mode, *run_args):
    """Command an operator should type in a second terminal of this project."""
    if WINDOWS:
        inner = ', '.join(repr(argument) for argument in run_args)
        suffix = f' -RunArgs @({inner})' if inner else ''
        return f'.\\run_gen3.ps1 {mode}{suffix}'
    suffix = ''.join(f' {argument}' for argument in run_args)
    return f'python run_linux.py {mode}{suffix}'
