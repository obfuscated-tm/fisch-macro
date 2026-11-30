"""
Input controller for the Fisch macro.

Handles mouse input (hold, release, click, rapid-click) and the global
start/stop keyboard listener. Mouse actions are guarded so stop requests
release held input safely.
"""

import logging
import sys
import threading
import time
from typing import Optional, Callable, List

import pyautogui

from src.humanize import jitter_point, jitter_seconds

# -- Module-level pyautogui safety configuration --
pyautogui.FAILSAFE = True  # Move mouse to upper-left corner = emergency stop
pyautogui.PAUSE = 0.01     # Minimal delay between pyautogui calls

logger = logging.getLogger(__name__)


def _quartz_button_poster():
    """A direct left-button poster for macOS, or None where there isn't one.

    pyautogui's mouseDown and mouseUp are slow on macOS for reasons that have
    nothing to do with the button: each one first posts a mouse-*moved* event
    to the current position and sleeps 10 ms for it, then sleeps another
    ``pyautogui.PAUSE`` after the button event, and asks Quartz for the cursor
    position and screen size several times along the way. The reel loop changes
    the button on a large share of its ticks, so that was ~20 ms of sleeping per
    change, the button landing ~10 ms after it was decided, and a stream of
    move events for the game to process on top.

    Posting the button event alone does none of that. The fail-safe corner
    check is kept on presses, so the mouse-to-the-corner emergency stop still
    works; a release is always posted, because a stop must never leave the
    button down.
    """
    if sys.platform != "darwin":
        return None
    try:
        import Quartz
    except Exception:
        return None

    def post(down: bool) -> None:
        location = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
        if down and pyautogui.FAILSAFE and (
            (int(location.x), int(location.y)) in pyautogui.FAILSAFE_POINTS
        ):
            raise pyautogui.FailSafeException(
                "PyAutoGUI fail-safe triggered from mouse moving to a corner of the screen."
            )
        event = Quartz.CGEventCreateMouseEvent(
            None,
            Quartz.kCGEventLeftMouseDown if down else Quartz.kCGEventLeftMouseUp,
            location,
            Quartz.kCGMouseButtonLeft,
        )
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)

    return post


# macOS virtual key codes (Carbon kVK_*), for keys the macro presses itself.
_MAC_KEYCODES = {"return": 36, "enter": 36}


def _quartz_key_poster():
    """A direct key poster for macOS, or None where there isn't one.

    Same reasoning as the button poster: pyautogui.press sleeps PAUSE after
    each event and goes through more layers than a single CGEventPost.
    """
    if sys.platform != "darwin":
        return None
    try:
        import Quartz
    except Exception:
        return None

    def post(keycode: int, down: bool) -> None:
        event = Quartz.CGEventCreateKeyboardEvent(None, keycode, down)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)

    return post


class Controller:
    """Manages mouse input and the global hotkey for the fishing macro.

    The hotkey listener is persistent. Pressing the configured key invokes
    registered callbacks, which the GUI uses to toggle the macro.

    Usage:
        controller = Controller()
        controller.setup_killswitch('f6')
        controller.start()
        # ... macro loop ...
        controller.mouse_hold()
        time.sleep(1)
        controller.mouse_release()
        controller.cleanup()
    """

    def __init__(self):
        self._killed = threading.Event()
        self._running = threading.Event()
        self._mouse_held: bool = False
        self._listener = None
        self._kill_callbacks: List[Callable] = []
        self._hotkey_callbacks: List[Callable] = []
        self._hotkey_key = None
        self._hotkey_name = "f6"
        self._last_hotkey_time = 0.0
        # Only wide enough to collapse the two paths that see one keypress —
        # this listener and the GUI's own Tk binding. It used to be 0.7s, which
        # is long enough to swallow a *deliberate* second press: tapping the
        # hotkey to start and again half a second later to stop did nothing at
        # all, and the run only stopped on a third press a second later. A key
        # release does not auto-repeat, so there is nothing else to debounce.
        self._hotkey_debounce_seconds = 0.2
        self.logger = logging.getLogger("controller")
        self._post_button = _quartz_button_poster()
        self._post_key = _quartz_key_poster()

    def setup_killswitch(self, key_name: str = "f6") -> None:
        """Set up the global start/stop hotkey listener.

        Args:
            key_name: Name of the key to use as the hotkey (e.g. 'f6',
                      'esc', 'f12'). Mapped to the appropriate pynput key.
        """
        try:
            from pynput import keyboard
        except ImportError:
            self.logger.error(
                "pynput is not installed. Killswitch will not be available. "
                "Install it with: pip install pynput"
            )
            return

        # Map the key name string to a pynput Key or KeyCode
        self._hotkey_name = key_name.lower().strip()
        self._hotkey_key = self._resolve_key(self._hotkey_name, keyboard)

        # Stop any existing listener
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None

        self._listener = keyboard.Listener(on_release=self._on_key_release)
        self._listener.daemon = True
        self._listener.start()

        self.logger.info(
            "Global hotkey active: press '%s' to start/stop the macro.",
            key_name,
        )

    @staticmethod
    def _resolve_key(key_name: str, keyboard_module):
        """Resolve a key name string to a pynput Key or KeyCode.

        Args:
            key_name: Human-readable key name (e.g. 'f6', 'esc', 'a').
            keyboard_module: The pynput.keyboard module.

        Returns:
            A pynput Key enum member or a KeyCode.
        """
        # Try function keys and special keys first
        key_name_lower = key_name.lower().strip()

        # Map of common names to pynput Key attributes
        special_keys = {
            "esc": "esc",
            "escape": "esc",
            "space": "space",
            "enter": "enter",
            "return": "enter",
            "tab": "tab",
            "backspace": "backspace",
            "delete": "delete",
            "shift": "shift",
            "ctrl": "ctrl_l",
            "alt": "alt_l",
            "cmd": "cmd",
            "command": "cmd",
        }

        # Check special keys
        if key_name_lower in special_keys:
            return getattr(keyboard_module.Key, special_keys[key_name_lower])

        # Check function keys (f1–f20)
        if key_name_lower.startswith("f") and key_name_lower[1:].isdigit():
            fkey_attr = key_name_lower
            if hasattr(keyboard_module.Key, fkey_attr):
                return getattr(keyboard_module.Key, fkey_attr)

        # Fall back to character key
        if len(key_name_lower) == 1:
            return keyboard_module.KeyCode.from_char(key_name_lower)

        # Last resort: try as a Key attribute directly
        if hasattr(keyboard_module.Key, key_name_lower):
            return getattr(keyboard_module.Key, key_name_lower)

        logger.warning(
            "Could not resolve key '%s'. Using KeyCode.from_char fallback.",
            key_name,
        )
        return keyboard_module.KeyCode.from_char(key_name_lower[0])

    def _on_key_release(self, key) -> Optional[bool]:
        """Callback for keyboard listener. Triggers callbacks on matching key.

        Args:
            key: The key that was pressed (pynput Key or KeyCode).

        Returns:
            Always returns None so the listener stays alive.
        """
        if self._hotkey_key is None:
            return None

        try:
            if key == self._hotkey_key:
                now = time.monotonic()
                if now - self._last_hotkey_time < self._hotkey_debounce_seconds:
                    return None
                self._last_hotkey_time = now
                self.logger.info("Global hotkey pressed: %s", self._hotkey_name)
                for callback in list(self._hotkey_callbacks):
                    try:
                        callback()
                    except Exception as e:
                        self.logger.error("Hotkey callback raised an exception: %s", e)
        except AttributeError:
            pass

        return None

    def kill(self) -> None:
        """Activate the killswitch: stop all macro activity immediately.

        Sets the killed flag, clears running, releases held mouse buttons,
        and invokes all registered kill callbacks.
        """
        self._killed.set()
        self._running.clear()

        # Ensure the mouse is released. Unconditional: this is the path that
        # must never leave the button down, so it does not trust tracked state.
        try:
            pyautogui.mouseUp()
        except Exception:
            pass
        self._mouse_held = False

        # Invoke all registered kill callbacks
        for callback in self._kill_callbacks:
            try:
                callback()
            except Exception as e:
                self.logger.error("Kill callback raised an exception: %s", e)

        self.logger.critical("KILLSWITCH ACTIVATED — macro stopped.")

    def is_killed(self) -> bool:
        """Check whether the killswitch has been triggered.

        Returns:
            True if the macro has been killed, False otherwise.
        """
        return self._killed.is_set()

    def start(self) -> None:
        """Start (or resume) the macro.

        Clears the killed flag and sets the running flag.
        """
        if self._listener is None or not self._listener.is_alive():
            self.setup_killswitch(self._hotkey_name)

        self._killed.clear()
        self._running.set()
        self.logger.info("Controller started.")

    def stop(self) -> None:
        """Stop the macro gracefully (without triggering kill callbacks).

        Clears the running flag and releases held mouse buttons.
        """
        self._running.clear()

        if self._mouse_held:
            try:
                pyautogui.mouseUp()
            except Exception:
                pass
            self._mouse_held = False

        self.logger.info("Controller stopped.")

    def _check_safety(self) -> bool:
        """Check if it's safe to perform an action.

        Returns:
            True if the macro is alive and safe to act, False if killed.
        """
        if self._killed.is_set():
            return False
        return True

    def _button(self, down: bool) -> None:
        """Press or release the left button as cheaply as the platform allows."""
        if self._post_button is not None:
            try:
                self._post_button(down)
                return
            except pyautogui.FailSafeException:
                raise
            except Exception as exc:
                # A Quartz failure should cost speed, not the button.
                self.logger.warning("Direct button event failed, using pyautogui: %s", exc)
                self._post_button = None
        if down:
            pyautogui.mouseDown()
        else:
            pyautogui.mouseUp()

    def mouse_hold(self) -> None:
        """Press and hold the left mouse button.

        Does nothing if the killswitch has been triggered or the mouse
        is already held.
        """
        if not self._check_safety():
            return

        if not self._mouse_held:
            self._button(down=True)
            self._mouse_held = True
            self.logger.debug("Mouse held down.")

    def mouse_release(self, force: bool = False) -> None:
        """Release the left mouse button.

        Idempotent: the reel controller reasserts its command every tick, so
        without this guard a released bar would issue a mouseUp event 50 times
        a second. Pass ``force=True`` on shutdown paths, where the button must
        come up even if the tracked state disagrees with reality.
        """
        if not self._mouse_held and not force:
            return
        try:
            self._button(down=False)
        except Exception:
            pass
        self._mouse_held = False
        self.logger.debug("Mouse released.")

    def mouse_click(
        self,
        x: Optional[int] = None,
        y: Optional[int] = None,
        jitter_px: float = 0.0,
    ) -> None:
        """Perform a single left-click.

        Args:
            x: Optional x-coordinate. If None, clicks at current position.
            y: Optional y-coordinate. If None, clicks at current position.
            jitter_px: Scatter the target by up to this many pixels. Only
                meaningful when a coordinate is given; see src/humanize.py for
                why the same pixel every time is worth avoiding.
        """
        if not self._check_safety():
            return

        # Ensure we don't think the mouse is still held after a click
        self._mouse_held = False

        if x is not None and y is not None:
            x, y = jitter_point(x, y, jitter_px)
            pyautogui.click(x, y)
        else:
            pyautogui.click()

        self.logger.debug("Mouse clicked at (%s, %s).", x, y)

    def press_key(self, key: str = "return", hold_seconds: float = 0.03) -> None:
        """Tap a key: down, a short hold so the game sees it for a frame, up.

        Used for auto shake, where Fisch shakes for you on Return. Does nothing
        once the killswitch has fired. The key-up is always sent, even if the
        hold is interrupted, so a key is never left down.
        """
        if not self._check_safety():
            return
        keycode = _MAC_KEYCODES.get(key.lower())
        if self._post_key is not None and keycode is not None:
            try:
                self._post_key(keycode, True)
                try:
                    if hold_seconds > 0:
                        time.sleep(hold_seconds)
                finally:
                    self._post_key(keycode, False)
                self.logger.debug("Pressed %s.", key)
                return
            except Exception as exc:
                self.logger.warning("Direct key event failed, using pyautogui: %s", exc)
                self._post_key = None
        pyautogui.press(key)
        self.logger.debug("Pressed %s.", key)

    def rapid_click(
        self, count: int = 3, interval: float = 0.05, jitter_frac: float = 0.0
    ) -> None:
        """Perform multiple rapid left-clicks.

        Used for shake/QTE events that require fast clicking.

        Args:
            count: Number of clicks to perform.
            interval: Seconds between each click.
            jitter_frac: Scatter each gap by this fraction of ``interval``. A
                burst of clicks spaced identically to the microsecond is the
                most machine-like thing the macro emits, so this is worth
                setting whenever ``interval`` is non-zero.
        """
        # Ensure we don't think the mouse is still held after clicking
        self._mouse_held = False

        for i in range(count):
            if not self._check_safety():
                self.logger.debug("Rapid click interrupted by killswitch at click %d.", i)
                return
            pyautogui.click()
            if i < count - 1:
                time.sleep(jitter_seconds(interval, jitter_frac))

        self.logger.debug("Rapid clicked %d times.", count)

    def on_kill(self, callback: Callable) -> None:
        """Register a callback to be invoked when the killswitch triggers.

        Args:
            callback: A no-argument callable to run on kill.
        """
        self._kill_callbacks.append(callback)

    def on_hotkey(self, callback: Callable) -> None:
        """Register a callback invoked when the configured hotkey is pressed."""
        self._hotkey_callbacks.append(callback)

    def cleanup(self) -> None:
        """Clean up resources: stop the keyboard listener and release the mouse.

        Should be called when the macro is shutting down.
        """
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None

        if self._mouse_held:
            try:
                pyautogui.mouseUp()
            except Exception:
                pass
            self._mouse_held = False

        self.logger.info("Controller cleaned up.")
