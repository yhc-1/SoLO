# Copyright (c) 2026 The SoLO authors.
# Licensed under the BSD 3-Clause Clear License (see LICENSE).
"""Drive demo (demo/): the humanoid is commanded like a game character, by a direction and a speed.

A drive replaces the path of the path-following tasks. At every control step it gives one command, a heading
(rad) and a speed (m/s), and each interface is fed from it:

* single goal: the goal sits in the commanded direction at the calibrated lookahead of the commanded speed;
* waypoint window: the waypoints lie on the straight line from the root in that direction, spaced by the speed;
* speed command: the speed, and the pure-pursuit turn rate towards the commanded direction.

Two drives:

* `KeyDrive`      key presses, live from the viewer window or from a timed key script (demo/play.py); in the
                  viewer the camera stays behind the humanoid, or at its head (TAB switches);
* `CoursePlayer`  a scripted player that runs a walled course at one commanded speed (demo/race.py).

After a fall the simulation restarts at the origin, at rest, facing +x.
"""
import math

import numpy as np
import torch

REST_SPEED = 0.3  # m/s, library states slower than this are the restart states
SPEED_STEP = 1.0  # m/s per W / S press
SPEED_RANGE = (1.5, 5.0)  # m/s
SPRINT_SPEED = 5.0  # m/s while sprinting
TURN = {"A": math.pi / 2, "D": -math.pi / 2, "Q": math.pi / 4, "E": -math.pi / 4}  # heading change per press
KEYS = ("W", "A", "S", "D", "Q", "E", "LEFT_SHIFT", "TAB")
CHASE_BACK, CHASE_HEIGHT = 4.5, 2.2  # m, chase camera behind and above the root
HEAD_HEIGHT = 0.65  # m above the root, first-person camera
CAMERA_SMOOTHING = 0.12  # share of the way to the commanded direction the view turns per control step
WALL_MARGIN = 0.25  # m, the root touches a wall this far inside the half width of the course


def load_drive(path, device, gym=None, viewer=None):
    """The drive stored in a file written by demo/play.py or demo/race.py."""
    data = dict(np.load(path, allow_pickle=False))
    if "route" in data:
        return CoursePlayer(data, device)
    return KeyDrive(data, device, gym, viewer)


class KeyDrive:
    """W / S: speed up / down, A / D: turn 90 degrees, Q / E: turn 45 degrees, left SHIFT: sprint on / off.

    In the viewer the camera looks along the commanded direction, from behind the humanoid or from its head
    (TAB switches).
    """

    def __init__(self, data, device, gym=None, viewer=None):
        self.device = device
        self.budget = int(data["steps"])  # control steps of a key script; 0: no limit
        self.steps = 0  # control steps since the start
        self.done = False
        self._cruise = float(data["start_speed"])
        self._sprint = False
        self._heading = 0.0
        self._scripted = {}
        for step, key in zip(data["key_step"], data["key"]):
            self._scripted.setdefault(int(step), []).append(str(key))
        self._gym, self._viewer = None, None
        self._first_person = False
        self._view = 0.0  # direction the camera looks along (rad)
        if bool(data["keyboard"]) and viewer is not None:
            from isaacgym import gymapi

            self._gym, self._viewer = gym, viewer
            for key in KEYS:
                gym.subscribe_viewer_keyboard_event(viewer, getattr(gymapi, "KEY_" + key), "drive_" + key)

    def _press(self, key):
        if key == "TAB":
            self._first_person = not self._first_person
            return
        if key in ("W", "S"):
            step = SPEED_STEP if key == "W" else -SPEED_STEP
            self._cruise = min(max(self._cruise + step, SPEED_RANGE[0]), SPEED_RANGE[1])
        elif key in TURN:
            self._heading += TURN[key]
        elif key in ("LEFT_SHIFT", "SHIFT"):
            self._sprint = not self._sprint
        speed = SPRINT_SPEED if self._sprint else self._cruise
        print(f"[drive] {key:10s} speed {speed:.1f} m/s  heading {math.degrees(self._heading):+.0f} deg", flush=True)

    def restart(self):
        """The humanoid restarts facing +x: the commanded heading starts again from there."""
        self._heading = 0.0
        self._view = 0.0

    def look(self, root_pos):
        """Place the viewer camera for a root (3,); False without a live viewer."""
        if self._viewer is None:
            return False
        from isaacgym import gymapi

        turn = math.atan2(math.sin(self._heading - self._view), math.cos(self._heading - self._view))
        self._view += CAMERA_SMOOTHING * turn
        x, y, z = (float(v) for v in root_pos)
        c, s = math.cos(self._view), math.sin(self._view)
        if self._first_person:
            eye = gymapi.Vec3(x + 0.3 * c, y + 0.3 * s, z + HEAD_HEIGHT)
            target = gymapi.Vec3(x + 6.0 * c, y + 6.0 * s, z)
        else:
            eye = gymapi.Vec3(x - CHASE_BACK * c, y - CHASE_BACK * s, CHASE_HEIGHT)
            target = gymapi.Vec3(x + 2.0 * c, y + 2.0 * s, 0.9)
        self._gym.viewer_camera_look_at(self._viewer, None, eye, target)
        return True

    def touches_wall(self, root_xy):
        return False

    def advance(self, root_xy):
        """Apply the key presses of this control step."""
        for key in self._scripted.get(self.steps, []):
            self._press(key)
        if self._viewer is not None:
            for event in self._gym.query_viewer_action_events(self._viewer):
                if event.action.startswith("drive_") and event.value > 0:
                    self._press(event.action[len("drive_"):])
        if self.budget and self.steps >= self.budget - 1:
            self.done = True

    def command(self, root_xy):
        """Commanded heading and speed for roots (n, 2)."""
        n = root_xy.shape[0]
        speed = SPRINT_SPEED if self._sprint else self._cruise
        return (torch.full((n,), self._heading, device=self.device, dtype=torch.float32),
                torch.full((n,), speed, device=self.device, dtype=torch.float32))

    def record(self):
        return {}


class CoursePlayer:
    """Runs a course with walls `half_width` to either side of its centre line, at one commanded speed.

    The player steers at the next point of the centre line that is farther than `aim_radius` from the root.
    After a fall or a touch of a wall the humanoid restarts at rest on the centre line next to where it was
    and goes on. The simulation restarts at the origin facing +x, so the player keeps the frame (angle,
    offset) that maps the simulation to the course, and the points it steers at are held in the simulation
    frame.
    """

    def __init__(self, data, device):
        self.device = device
        self.budget = int(data["steps"])
        self.steps = 0
        self.done = False
        self._route = np.asarray(data["route"], np.float64)  # centre line, a point every metre
        self._speed = float(data["speed"])
        self._aim_radius = float(data["aim_radius"])
        self._wall = float(data["half_width"]) - WALL_MARGIN
        self._window = int(data["restart_window"])  # legs behind the current one searched for the restart point
        self._points_course = torch.tensor(self._route[1:], device=device, dtype=torch.float32)
        self._points = self._points_course.clone()
        self._next = 0  # index of the point steered at
        self._frame = (0.0, np.zeros(2))
        self._course_xy = np.zeros(2)
        self._crashed = False

    def restart(self):
        """Move the frame to the nearest point of the legs just run, facing along the leg."""
        if self.steps == 0:
            return
        last = min(self._next, len(self._route) - 2)
        best = None
        for k in range(max(0, last - self._window), last + 1):
            a, b = self._route[k], self._route[k + 1]
            t = float(np.clip(np.dot(self._course_xy - a, b - a) / np.dot(b - a, b - a), 0.0, 0.97))
            dist = float(np.linalg.norm(self._course_xy - (a + t * (b - a))))
            if best is None or dist < best[0]:
                best = (dist, float(np.arctan2(*(b - a)[::-1])), a + t * (b - a))
        self._frame = best[1:]
        c, s = np.cos(self._frame[0]), np.sin(self._frame[0])
        rel = self._points_course.cpu().numpy() - self._frame[1]
        self._points = torch.tensor(np.c_[c * rel[:, 0] + s * rel[:, 1], -s * rel[:, 0] + c * rel[:, 1]],
                                    device=self.device, dtype=torch.float32)

    def look(self, root_pos):
        return False

    def touches_wall(self, root_xy):
        """Whether the root (2,), given in the simulation frame, is at a wall of the course."""
        xy = root_xy.detach().cpu().numpy().astype(np.float64)
        c, s = np.cos(self._frame[0]), np.sin(self._frame[0])
        self._course_xy = self._frame[1] + np.array([c * xy[0] - s * xy[1], s * xy[0] + c * xy[1]])
        a, b = self._route[:-1], self._route[1:]
        t = np.clip(((self._course_xy - a) * (b - a)).sum(-1) / ((b - a) ** 2).sum(-1), 0.0, 1.0)
        off_centre = np.linalg.norm(self._course_xy - (a + t[:, None] * (b - a)), axis=-1).min()
        self._crashed = bool(off_centre > self._wall)
        return self._crashed

    def advance(self, root_xy):
        """Pass the points within the aim radius of the root (2,); the course is done at the last one."""
        while self._next < len(self._points) and float(
            torch.norm(self._points[self._next] - root_xy).item()
        ) < self._aim_radius:
            self._next += 1
        if self._next >= len(self._points) or self.steps >= self.budget - 1:
            self.done = True

    def command(self, root_xy):
        """Commanded heading and speed for roots (n, 2)."""
        to_point = self._points[min(self._next, len(self._points) - 1)].unsqueeze(0) - root_xy
        speed = torch.full((root_xy.shape[0],), self._speed, device=self.device, dtype=torch.float32)
        return torch.atan2(to_point[:, 1], to_point[:, 0]), speed

    def record(self):
        """Per step: the point steered at, the frame of the simulation on the course, a wall touch."""
        return {"drive_point": self._next, "drive_angle": self._frame[0], "drive_offset": self._frame[1].copy(),
                "drive_crashed": self._crashed}
