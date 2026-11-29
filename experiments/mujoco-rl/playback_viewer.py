"""MuJoCo rendering with application-owned keyboard input."""

import glfw
import mujoco


class PlaybackViewer:
    """Render policy playback without the Simulate GUI's keyboard shortcuts."""

    def __init__(self, model, data, key_callback, repeat_keys=()):
        self.model, self.data = model, data
        self.key_callback = key_callback
        self.repeat_keys = repeat_keys
        self.window = self.context = None
        self.cam = mujoco.MjvCamera()
        self.cam.azimuth, self.cam.elevation, self.cam.distance = 90, -20, 1.2
        self.opt = mujoco.MjvOption()
        self.scene = mujoco.MjvScene(model, maxgeom=10000)
        self.cursor = (0., 0.)

    def __enter__(self):
        if not glfw.init():
            raise RuntimeError("Could not initialize GLFW; a desktop display is required")
        try:
            self.window = glfw.create_window(1200, 800, "Quadruped PPO playback", None, None)
            if not self.window:
                raise RuntimeError("Could not open the playback window")
            glfw.make_context_current(self.window)
            glfw.swap_interval(0)  # Playback timing is controlled by play.py.
            self.context = mujoco.MjrContext(self.model, mujoco.mjtFontScale.mjFONTSCALE_150)
            glfw.set_key_callback(self.window, self._on_key)
            glfw.set_cursor_pos_callback(self.window, self._on_cursor)
            glfw.set_scroll_callback(self.window, self._on_scroll)
            self.cursor = glfw.get_cursor_pos(self.window)
            return self
        except Exception:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, exc_type, exc_value, traceback):
        if self.context is not None:
            self.context.free()
        if self.window is not None:
            glfw.destroy_window(self.window)
        glfw.terminate()

    def _on_key(self, window, key, scancode, action, mods):
        """Deliver presses once; only velocity keys may auto-repeat."""
        if mods & (glfw.MOD_CONTROL | glfw.MOD_ALT | glfw.MOD_SUPER):
            return
        if action == glfw.PRESS or (action == glfw.REPEAT and key in self.repeat_keys):
            self.key_callback(key)

    def _on_cursor(self, window, x, y):
        """Orbit the following camera with a left drag."""
        dx, dy = x - self.cursor[0], y - self.cursor[1]
        self.cursor = (x, y)
        height = glfw.get_window_size(window)[1]
        if height > 0 and glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS:
            mujoco.mjv_moveCamera(self.model, mujoco.mjtMouse.mjMOUSE_ROTATE_V,
                                 dx / height, dy / height, self.scene, self.cam)

    def _on_scroll(self, window, xoffset, yoffset):
        """Zoom the following camera with the scroll wheel."""
        mujoco.mjv_moveCamera(self.model, mujoco.mjtMouse.mjMOUSE_ZOOM,
                             0, -0.05 * yoffset, self.scene, self.cam)

    def is_running(self):
        """Poll input on the rendering thread before the next policy step."""
        glfw.poll_events()
        return not glfw.window_should_close(self.window)

    def render(self, text, status):
        """Draw the current state and command overlay."""
        width, height = glfw.get_framebuffer_size(self.window)
        if width == 0 or height == 0:
            return
        viewport = mujoco.MjrRect(0, 0, width, height)
        mujoco.mjv_updateScene(self.model, self.data, self.opt, None, self.cam,
                               mujoco.mjtCatBit.mjCAT_ALL, self.scene)
        mujoco.mjr_render(viewport, self.scene, self.context)
        mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                           viewport, text, status, self.context)
        glfw.swap_buffers(self.window)
