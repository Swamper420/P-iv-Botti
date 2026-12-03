"""Frame-by-frame motion simulation for the desktop assistant.

The storyboard only says *what* she does (position, facing, pose, speech, where the cursor
is). ``WaifuActor`` turns that into movement: feet that stay planted while the body travels
over them, a pelvis that follows leg reach, arm counter-swing, hair and skirt on springs,
breathing, blinking, lip movement and eyes that follow the mouse cursor.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random

from bot.rendering.waifu_rig import (
    BODY_HEIGHT,
    CENTER_X,
    FACE_CENTER,
    GROUND_Y,
    HIP_HEIGHT,
    HIPS,
    LEG_REACH,
    ArmPose,
    FootPose,
    RigPose,
)

STEP_DT = 1.0 / 24.0


@dataclass(frozen=True)
class PoseTarget:
    """Resting target of a named pose; the actor springs toward it."""

    far: tuple[float, float, str] = (8.0, 14.0, "relaxed")
    near: tuple[float, float, str] = (-13.0, -7.0, "open")
    expression: str = "smile"
    lean: float = 0.0
    tilt: float = 0.0
    head_drop: float = 0.0
    eyes: float = 1.0
    follow_cursor: bool = True


POSES: dict[str, PoseTarget] = {
    "idle": PoseTarget(),
    "walk": PoseTarget(),
    "point": PoseTarget(far=(20.0, 122.0, "point"), tilt=2.0),
    "work": PoseTarget(far=(22.0, 70.0, "mouse"), expression="focus", lean=3.5, tilt=2.0),
    "happy": PoseTarget(far=(12.0, 164.0, "peace"), expression="joy", tilt=-3.0, eyes=0.0),
    "wave": PoseTarget(far=(24.0, 164.0, "open"), tilt=-2.5),
    "shy": PoseTarget(far=(4.0, 4.0, "relaxed"), expression="calm", tilt=5.0, head_drop=1.0),
    "ara": PoseTarget(far=(22.0, 150.0, "point"), expression="surprised", tilt=-4.0),
    "sad": PoseTarget(far=(3.0, 6.0, "relaxed"), expression="sad", lean=1.5, tilt=4.0, head_drop=2.0),
    "sleep": PoseTarget(
        far=(3.0, 4.0, "relaxed"), expression="calm", lean=2.0, tilt=8.0, head_drop=3.0, eyes=0.0,
        follow_cursor=False,
    ),
    "startled": PoseTarget(far=(26.0, 140.0, "open"), expression="surprised", lean=-3.0, tilt=-4.0),
}

_HOP_POSES = {"happy": 17.0, "startled": 9.0}
_HOP_CROUCH_S, _HOP_AIR_S, _HOP_LAND_S = 0.13, 0.36, 0.16


def pose_target(name: str) -> PoseTarget:
    return POSES.get(name, POSES["idle"])


def static_rig_pose(pose: str, *, facing: str = "left") -> RigPose:
    """A settled, non-animated version of a named pose (static PNG cards)."""
    t = pose_target(pose)
    return RigPose(
        far_arm=ArmPose(*t.far),
        near_arm=ArmPose(*t.near),
        lean=t.lean,
        head_tilt=t.tilt,
        head_drop=t.head_drop,
        eyes=t.eyes,
        expression=t.expression,
        turn=-1.0 if facing == "right" else 1.0,
    )


class _Spring:
    """Damped spring, integrated in small substeps so it stays stable at 24 fps."""

    def __init__(self, value: float, omega: float, zeta: float) -> None:
        self.value = value
        self.velocity = 0.0
        self.omega = omega
        self.zeta = zeta

    def step(self, target: float, dt: float) -> float:
        h = dt / 4.0
        for _ in range(4):
            accel = self.omega**2 * (target - self.value) - 2.0 * self.zeta * self.omega * self.velocity
            self.velocity += accel * h
            self.value += self.velocity * h
        return self.value


@dataclass
class _Foot:
    """World-space foot (screen px). ``swing`` is 0..1 while in the air, else None."""

    x: float
    start_x: float = 0.0
    swing: float | None = None
    duration: float = 0.2


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


class WaifuActor:
    """Continuous performance of the assistant over a whole video."""

    def __init__(
        self,
        x: float,
        *,
        height: int,
        bottom_y: float,
        facing: str = "left",
        pose: str = "idle",
        seed: int = 0,
    ) -> None:
        self.unit = height / BODY_HEIGHT  # screen px per rig unit
        self.bottom_y = float(bottom_y)
        self.x = float(x)
        self.speed = 0.0  # signed px/s
        self.time = 0.0
        self.turn = -1.0 if facing == "right" else 1.0
        self.pose_name = pose
        self._rng = random.Random(seed)
        self._phase = self._rng.uniform(0.0, 6.28)

        t = pose_target(pose)
        self._arms = [
            [_Spring(arm[0], 13.0, 0.78), _Spring(arm[1], 14.0, 0.68)] for arm in (t.far, t.near)
        ]
        self._hands = [t.far[2], t.near[2]]
        self._lean = _Spring(t.lean, 10.0, 0.8)
        self._tilt = _Spring(t.tilt, 10.0, 0.7)
        self._nod = _Spring(t.head_drop, 10.0, 0.8)
        self._look_x = _Spring(0.0, 16.0, 1.0)
        self._look_y = _Spring(0.0, 16.0, 1.0)
        self._hair = _Spring(0.0, 9.0, 0.32)
        self._skirt = _Spring(0.0, 11.0, 0.42)
        self._drop = 0.6
        self._effort = 0.0
        self._eyes = t.eyes
        self._next_blink = self._rng.uniform(0.6, 2.0)
        self._blink_t: float | None = None
        self._speech: str | None = None
        self._talk_left = 0.0
        self._hop_t: float | None = None
        self._hop_height = 0.0
        self._last_lift = 0.0
        direction = self._direction()
        self.feet = [_Foot(self.x + off * self.unit * direction) for off in (-9.0, 9.0)]
        self.rig = static_rig_pose(pose, facing=facing)

    # -- public -------------------------------------------------------------------------
    @property
    def facing(self) -> str:
        return "right" if self.turn < 0 else "left"

    @property
    def is_moving(self) -> bool:
        """True while something faster than breathing is going on (needs every frame)."""
        return (
            abs(self.speed) > 4.0
            or abs(self.turn) < 1.0
            or self._hop_t is not None
            or self._blink_t is not None
            or self._talk_left > 0.0
            or self.pose_name == "wave"
            or any(f.swing is not None for f in self.feet)
            or any(abs(s.velocity) > 25.0 for arm in self._arms for s in arm)
        )

    def step(
        self,
        *,
        x: float,
        facing: str,
        pose: str,
        speech: str | None = None,
        look_at: tuple[int, int] | None = None,
        dt: float = STEP_DT,
    ) -> RigPose:
        """Advance one frame and return the pose to draw."""
        self.time += dt
        previous_speed = self.speed
        self.speed = (x - self.x) / dt
        self.x = float(x)
        if pose != self.pose_name:
            self.pose_name = pose
            if pose in _HOP_POSES:
                self._hop_t, self._hop_height = 0.0, _HOP_POSES[pose]
        if speech != self._speech:
            self._speech = speech
            if speech and not speech.lower().startswith("zzz"):
                self._talk_left = _clamp(0.06 * len(speech), 0.35, 1.3)

        self._step_turn(facing, dt)
        self._step_feet(dt)
        lift, stretch = self._step_hop(dt)
        target = pose_target(pose)
        far_foot, near_foot, drop = self._legs(lift)
        self._step_arms(target, far_foot, near_foot, dt)

        u_speed = abs(self.speed) / self.unit
        forward = -self.speed / self.unit * self._direction()  # + when moving where she faces
        self._effort += (min(1.0, u_speed / 350.0) - self._effort) * min(1.0, dt * 1.2)
        breath_hz = 0.27 + 0.45 * self._effort
        self._phase += 2.0 * math.pi * breath_hz * dt
        sway = math.sin(self.time * 1.1 + 0.7)

        walk_lean = _clamp(forward * 0.014, -5.0, 7.0)
        lean = self._lean.step(target.lean + walk_lean + 0.7 * sway, dt)
        tilt_target = target.tilt + 1.2 * math.sin(self.time * 0.83) - walk_lean * 0.4
        nod_target = target.head_drop
        if pose == "sleep":
            nod_target += 1.5 + 1.5 * math.sin(self.time * 1.7)
            tilt_target += 2.0 * math.sin(self.time * 1.7)
        tilt = self._tilt.step(tilt_target, dt)
        nod = self._nod.step(nod_target, dt)

        # Cloth and hair lag behind horizontal speed, its changes and vertical bounce
        accel = (self.speed - previous_speed) / dt / self.unit * -self._direction()
        bounce = (lift - self._last_lift) / dt
        self._last_lift = lift
        drag = _clamp(forward * 0.020, -8.0, 8.0) + _clamp(accel * 0.0006, -3.0, 3.0)
        hair = self._hair.step(drag - _clamp(bounce * 0.03, -4.0, 4.0) + 0.5 * sway, dt)
        skirt = self._skirt.step(drag * 0.6, dt)

        look_x, look_y = self._gaze(target, look_at, dt)
        self.rig = RigPose(
            far_arm=ArmPose(self._arms[0][0].value, self._arms[0][1].value, self._hands[0]),
            near_arm=ArmPose(self._arms[1][0].value, self._arms[1][1].value, self._hands[1]),
            far_foot=far_foot,
            near_foot=near_foot,
            body_drop=drop - lift,
            lean=lean,
            head_tilt=tilt,
            head_drop=nod,
            look_x=look_x,
            look_y=look_y,
            breath=0.5 - 0.5 * math.cos(self._phase),
            hair=_clamp(hair, -10.0, 10.0),
            skirt=_clamp(skirt, -6.0, 6.0),
            eyes=self._step_eyes(target, dt),
            mouth=self._step_mouth(dt),
            expression=target.expression,
            turn=self.turn,
            stretch=stretch,
        )
        return self.rig

    # -- internals ----------------------------------------------------------------------
    def _direction(self) -> float:
        """+1 when rig x and screen x agree (facing left), -1 when mirrored."""
        return -1.0 if self.turn < 0 else 1.0

    def _step_turn(self, facing: str, dt: float) -> None:
        goal = -1.0 if facing == "right" else 1.0
        rate = dt / 0.11
        self.turn += _clamp(goal - self.turn, -rate, rate)

    def _step_feet(self, dt: float) -> None:
        v = self.speed
        v_units = abs(v) / self.unit
        moving = v_units > 12.0
        spread = 3.0 if moving else 9.0
        direction = self._direction()
        homes = [self.x + off * self.unit * direction for off in (-spread, spread)]
        airborne = self._hop_t is not None

        if not airborne and all(f.swing is None for f in self.feet):
            if moving:
                heading = math.copysign(1.0, v)
                errors = [(h - f.x) * heading for h, f in zip(homes, self.feet)]
            else:
                errors = [abs(h - f.x) for h, f in zip(homes, self.feet)]
            idx = 0 if errors[0] >= errors[1] else 1
            if errors[idx] > 3.0 * self.unit:
                foot = self.feet[idx]
                foot.swing, foot.start_x = 0.0, foot.x
                foot.duration = _clamp(0.31 - v_units * 0.00033, 0.155, 0.30)

        for foot, home in zip(self.feet, homes):
            if foot.swing is None:
                continue
            foot.swing = min(1.0, foot.swing + dt / foot.duration)
            remaining = (1.0 - foot.swing) * foot.duration
            landing = home + v * (remaining + foot.duration * 0.5)
            e = foot.swing * foot.swing * (3.0 - 2.0 * foot.swing)
            foot.x = foot.start_x + (landing - foot.start_x) * e
            if foot.swing >= 1.0:
                foot.swing = None

    def _step_hop(self, dt: float) -> tuple[float, float]:
        """Anticipation crouch, ballistic arc, soft landing. Returns (lift, stretch)."""
        if self._hop_t is None:
            return 0.0, 1.0
        self._hop_t += dt
        t = self._hop_t
        if t < _HOP_CROUCH_S:
            return 0.0, 1.0 - 0.045 * math.sin(t / _HOP_CROUCH_S * math.pi / 2.0)
        t -= _HOP_CROUCH_S
        if t < _HOP_AIR_S:
            u = t / _HOP_AIR_S
            return self._hop_height * 4.0 * u * (1.0 - u), 1.0 + 0.03 * abs(1.0 - 2.0 * u)
        t -= _HOP_AIR_S
        if t < _HOP_LAND_S:
            return 0.0, 1.0 - 0.05 * math.sin(t / _HOP_LAND_S * math.pi)
        self._hop_t = None
        return 0.0, 1.0

    def _legs(self, lift: float) -> tuple[FootPose, FootPose, float]:
        """Place the feet in rig space and lower the pelvis until planted legs can reach."""
        direction = self._direction()
        v_units = abs(self.speed) / self.unit
        poses: list[FootPose] = []
        need = 0.6
        for foot, hip in zip(self.feet, HIPS):
            local = (foot.x - self.x) / self.unit * direction
            pose = FootPose(x=local)
            if foot.swing is not None:
                s = foot.swing
                pose.lift = math.sin(s * math.pi) * _clamp(3.0 + v_units * 0.035, 3.0, 17.0)
                swing_pitch = _clamp(v_units * 0.09, 0.0, 26.0)
                pose.pitch = -swing_pitch * math.cos(s * math.pi) * (1.0 if s < 0.5 else 0.6)
            else:
                dx = local - (hip[0] - CENTER_X)
                need = max(need, HIP_HEIGHT - math.sqrt(max(1.0, LEG_REACH**2 - dx * dx)))
            poses.append(pose)
        drop = min(8.0, need)
        self._drop = max(drop, self._drop + (drop - self._drop) * 0.6)
        for foot, pose, hip in zip(self.feet, poses, HIPS):
            if foot.swing is None:
                dx = pose.x - (hip[0] - CENTER_X)
                reach = math.sqrt(max(1.0, LEG_REACH**2 - dx * dx))
                heel = max(0.0, (HIP_HEIGHT - self._drop) - reach)
                pose.lift = min(14.0, heel)
                pose.pitch = -min(28.0, heel * 2.4)
            pose.lift += lift
            if lift > 0.5:
                pose.pitch = -14.0
        return poses[0], poses[1], self._drop

    def _step_arms(self, target: PoseTarget, far_foot: FootPose, near_foot: FootPose, dt: float) -> None:
        walk = _clamp(abs(self.speed) / self.unit / 70.0, 0.0, 1.0)
        bend = _clamp(abs(self.speed) / self.unit * 0.05, 0.0, 22.0)
        swing = (far_foot.x - near_foot.x) * 0.36  # + when the near foot leads
        # Torso hides the far arm behind her, so each arm keeps to its visible side
        walk_angles = (
            (_clamp(9.0 + swing, -5.0, 26.0), _clamp(14.0 + swing * 1.3 + bend, 2.0, 60.0)),
            (_clamp(-9.0 - swing, -28.0, 8.0), _clamp(-4.0 - swing * 1.1 + bend, -26.0, 34.0)),
        )
        for idx, rest in enumerate((target.far, target.near)):
            upper, fore, hand = rest
            if idx == 0 and self.pose_name == "wave":
                fore += 17.0 * math.sin(self.time * 13.0)
            elif idx == 0 and self.pose_name == "work":
                fore += 2.5 * math.sin(self.time * 9.0)
            if self.pose_name == "sleep":
                walk = 0.0
            upper += (walk_angles[idx][0] - upper) * walk
            fore += (walk_angles[idx][1] - fore) * walk
            if walk > 0.5:
                hand = "relaxed" if idx == 0 else "open"
            spring_u, spring_f = self._arms[idx]
            rate = 26.0 if walk > 0.5 else 14.0
            spring_u.omega, spring_f.omega = rate, rate
            spring_u.step(upper, dt)
            spring_f.step(fore, dt)
            # Swap the hand drawing mid-swing, where the motion hides it
            if hand != self._hands[idx] and abs(spring_f.value - fore) < 62.0:
                self._hands[idx] = hand

    def _gaze(self, target: PoseTarget, look_at: tuple[int, int] | None, dt: float) -> tuple[float, float]:
        gx = gy = 0.0
        if look_at is not None and target.follow_cursor:
            head_x = self.x + (FACE_CENTER[0] - CENTER_X) * self.unit * self._direction()
            head_y = self.bottom_y - (GROUND_Y - FACE_CENTER[1]) * self.unit
            gx = _clamp((look_at[0] - head_x) / 260.0, -1.0, 1.0) * self._direction()
            gy = _clamp((look_at[1] - head_y) / 260.0, -1.0, 1.0)
        return self._look_x.step(gx, dt), self._look_y.step(gy, dt)

    def _step_eyes(self, target: PoseTarget, dt: float) -> float:
        self._eyes += _clamp(target.eyes - self._eyes, -dt / 0.1, dt / 0.1)
        if target.eyes < 0.5:
            self._blink_t = None
            return self._eyes
        if self._blink_t is None:
            self._next_blink -= dt
            if self._next_blink <= 0.0:
                self._blink_t = 0.0
                # People sometimes double-blink
                self._next_blink = 0.16 if self._rng.random() < 0.15 else self._rng.uniform(1.8, 4.4)
            return self._eyes
        self._blink_t += dt
        if self._blink_t >= 0.21:
            self._blink_t = None
            return self._eyes
        closed = 1.0 - abs(self._blink_t - 0.09) / 0.10
        return min(self._eyes, 1.0 - _clamp(closed * 1.25, 0.0, 1.0))

    def _step_mouth(self, dt: float) -> float:
        if self._talk_left <= 0.0:
            return 0.0
        self._talk_left -= dt
        wave = abs(math.sin(self.time * 15.0)) * (0.65 + 0.35 * math.sin(self.time * 6.1))
        return _clamp(wave, 0.0, 1.0) if self._talk_left > 0.0 else 0.0


def plan_walk(x0: float, x1: float, dt: float = STEP_DT, *, height: int = 270) -> list[float]:
    """Positions per frame for walking x0 -> x1 with natural acceleration and speed.

    Short hops are walked, long distances jogged, so crossing the screen stays brisk.
    """
    distance = abs(x1 - x0)
    if distance < 2.0:
        return [float(x1)]
    size = height / 270.0
    cruise = _clamp(130.0 + distance * 0.42, 150.0, 350.0) * size
    ramp = 0.26  # seconds to reach / leave cruising speed
    duration = distance / cruise + ramp
    if duration < 2.0 * ramp:
        duration = 2.0 * ramp
    peak = distance / (duration - ramp)
    frames = max(2, int(math.ceil(duration / dt)))
    out: list[float] = []
    for i in range(1, frames + 1):
        t = duration * i / frames
        if t < ramp:
            s = 0.5 * peak * t * t / ramp
        elif t > duration - ramp:
            s = distance - 0.5 * peak * (duration - t) ** 2 / ramp
        else:
            s = peak * (t - ramp / 2.0)
        out.append(x0 + math.copysign(s, x1 - x0))
    out[-1] = float(x1)
    return out
