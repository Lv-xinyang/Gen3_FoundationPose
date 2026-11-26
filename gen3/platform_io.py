"""Cross-platform terminal input and launcher hints for the Gen3 tools.

Windows reads keys through ``msvcrt``; POSIX reads them through
``termios``/``select``.  Both back ends expose the same ``kbhit()`` /
``getwch()`` contract, so the interactive demo loops are identical on either
platform.  ``launcher_hint()`` keeps user-facing instructions correct for the
platform the operator is typing on.

On POSIX a single-key loop must not toggle terminal modes per keystroke: the
default ``tty.setcbreak`` flush (TCSAFLUSH) discards the character that woke
the loop, and the following read then blocks until another key arrives.  Call
``start_keyboard()`` once before the loop instead; echo and line buffering stay
off until ``stop_keyboard()`` or interpreter exit.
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

    def start_keyboard():
        """msvcrt already reads single keys without echo; nothing to configure."""

    def stop_keyboard():
        """Counterpart of start_keyboard() on Windows."""

else:
    import atexit
    import select
    import termios

    _fd = None
    _saved = None

    def _enter_keyboard():
        global _fd, _saved
        if _saved is not None:
            return
        fd = sys.stdin.fileno()
        saved = termios.tcgetattr(fd)
        mode = termios.tcgetattr(fd)
        # No echo and no line buffering, but keep ISIG so Ctrl+C still works.
        mode[3] &= ~(termios.ECHO | termios.ICANON | termios.IEXTEN)
        mode[6][termios.VMIN] = 1
        mode[6][termios.VTIME] = 0
        # TCSANOW deliberately: TCSAFLUSH would drop a key pressed just before
        # this call and the read below would then wait forever.
        termios.tcsetattr(fd, termios.TCSANOW, mode)
        _fd, _saved = fd, saved

    def _leave_keyboard():
        global _fd, _saved
        if _saved is None:
            return
        fd, saved = _fd, _saved
        _fd = _saved = None
        try:
            termios.tcsetattr(fd, termios.TCSADRAIN, saved)
        except termios.error:
            pass

    def start_keyboard():
        """Single-key, no-echo mode for the rest of the session; restored at exit."""
        _enter_keyboard()
        atexit.register(_leave_keyboard)

    def stop_keyboard():
        """Restore the terminal before interactive output that expects echo."""
        _leave_keyboard()

    def kbhit(timeout=0.0):
        """True when a key is waiting; waits up to timeout seconds."""
        if not _tty_stdin():
            return False
        ready, _, _ = select.select([sys.stdin], [], [], timeout)
        return bool(ready)

    def getwch():
        """Read one key without echo; arrow/function keys report '\\x00'."""
        if not _tty_stdin():
            raise RuntimeError('stdin is not a terminal')
        if _saved is None:
            # Fallback for callers that did not call start_keyboard() first.
            _enter_keyboard()
            atexit.register(_leave_keyboard)
        fd = sys.stdin.fileno()
        char = os.read(fd, 1).decode('utf-8', 'replace')
        if char == '\x1b' and kbhit(0.02):
            # Consume the rest of a CSI/SS3 sequence so an arrow key is not
            # mistaken for Esc (which exits the demo).
            while kbhit(0.005):
                os.read(fd, 1)
            return '\x00'
        return char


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
