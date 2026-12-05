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
    SHOULDERS,
    ArmPose,
    FootPose,
    Point,
    RigPose,
)

STEP_DT = 1.0 / 24.0
HANDWALK_KICK_UP_S = 0.26
HANDWALK_DISMOUNT_S = 0.30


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
    "backflip": PoseTarget(far=(14.0, 166.0, "peace"), near=(-18.0, -28.0, "open"), expression="joy", tilt=-3.0),
    "cartwheel": PoseTarget(far=(168.0, 174.0, "open"), near=(-168.0, -174.0, "open"), expression="joy"),
    "handstand": PoseTarget(far=(172.0, 176.0, "open"), near=(-172.0, -176.0, "open"), expression="joy"),
    "handwalk": PoseTarget(far=(172.0, 178.0, "open"), near=(-172.0, -178.0, "open"), expression="joy"),
    "headstand": PoseTarget(far=(66.0, 148.0, "open"), near=(-66.0, -148.0, "open"), expression="joy"),
    "twirl": PoseTarget(far=(24.0, 158.0, "open"), near=(-28.0, -148.0, "open"), expression="joy", tilt=-2.0),
    "eat": PoseTarget(
        far=(34.0, 128.0, "open"), near=(-16.0, -28.0, "open"), expression="joy", lean=4.0, tilt=-3.0, eyes=0.0,
        follow_cursor=False,
    ),
    "poop": PoseTarget(
        far=(44.0, 64.0, "open"), near=(26.0, 48.0, "open"), expression="focus", lean=17.0, tilt=10.0,
        head_drop=4.0, eyes=0.25, follow_cursor=False,
    ),
    "pee": PoseTarget(
        far=(34.0, 52.0, "open"), near=(20.0, 40.0, "open"), expression="calm", lean=12.0, tilt=8.0,
        head_drop=2.5, eyes=0.35, follow_cursor=False,
    ),
}

_HOP_POSES = {"happy": 17.0, "startled": 9.0}
_BALANCE_POSES = frozenset({"handstand", "headstand"})
_HANDWALK_POSES = frozenset({"handwalk", "handwalk_dismount"})
_SUPPORTED_ACRO_POSES = _BALANCE_POSES | _HANDWALK_POSES
_ACRO_POSES = _SUPPORTED_ACRO_POSES | {"backflip", "cartwheel", "twirl"}
_HOP_CROUCH_S, _HOP_AIR_S, _HOP_LAND_S = 0.13, 0.36, 0.16


@dataclass(frozen=True)
class _AcroFrame:
    """Instantaneous acrobatic overrides produced by ``WaifuActor._step_acro``."""

    lift: float = 0.0
    stretch: float = 1.0
    body_rot: float = 0.0
    turn_override: float | None = None
    arms: tuple[tuple[float, float, str], tuple[float, float, str]] | None = None
    legs: tuple[FootPose, FootPose] | None = None
    skirt_flare: float = 0.0
    landing_impulse: float = 0.0
    head_drop: float = 0.0
    palm_targets: tuple[Point, Point] | None = None


def pose_target(name: str) -> PoseTarget:
    return POSES.get(name, POSES["idle"])


def static_rig_pose(pose: str, *, facing: str = "left", fatness: float = 0.0) -> RigPose:
    """A settled, non-animated version of a named pose (static PNG cards)."""
    t = pose_target(pose)
    squat_drop = 38.0 if pose == "poop" else (24.0 if pose == "pee" else 0.0)
    return RigPose(
        far_arm=ArmPose(*t.far),
        near_arm=ArmPose(*t.near),
        body_drop=squat_drop,
        lean=t.lean,
        head_tilt=t.tilt,
        head_drop=t.head_drop,
        eyes=t.eyes,
        expression=t.expression,
        turn=-1.0 if facing == "right" else 1.0,
        fatness=max(0.0, min(6.0, float(fatness))),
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
        fatness: float = 0.0,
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
        self._skirt = _Spring(0.0, 11.0, 0.38)
        self._skirt_flare = _Spring(0.0, 12.0, 0.34)
        self._skirt_gravity = _Spring(0.0, 10.5, 0.36)
        self._bust_y = _Spring(0.0, 12.8, 0.13)
        self._bust_y_r = _Spring(0.0, 11.6, 0.14)
        self._bust_x = _Spring(0.0, 10.6, 0.15)
        self._thigh_jiggle = _Spring(0.0, 13.5, 0.16)
        self._squat = _Spring(38.0 if pose == "poop" else (24.0 if pose == "pee" else 0.0), 11.0, 0.72)
        self._fatness = _Spring(max(0.0, min(6.0, float(fatness))), 8.0, 0.72)
        self._drop = 0.6
        self._effort = 0.0
        self._eyes = t.eyes
        self._next_blink = self._rng.uniform(0.6, 2.0)
        self._blink_t: float | None = None
        self._speech: str | None = None
        self._talk_left = 0.0
        self._hop_t: float | None = None
        self._hop_height = 0.0
        self._hop_landed: bool = False
        self._acro_kind: str | None = None
        self._acro_t: float = 0.0
        self._acro_landed: bool = False
        self._acro_base_dir: float = 1.0
        self._handwalk_start_x = self.x
        self._last_lift = 0.0
        self._last_body_rot = 0.0
        self._last_pelvis_y = 0.6
        self._last_pelvis_vel = 0.0
        self._last_turn = self.turn
        self._step_side = 1.0
        direction = self._direction()
        self.feet = [_Foot(self.x + off * self.unit * direction) for off in (-10.5, 10.5)]
        self.rig = static_rig_pose(pose, facing=facing, fatness=fatness)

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
            or self._acro_kind is not None
            or self._blink_t is not None
            or self._talk_left > 0.0
            or self.pose_name in ("wave", "eat", "poop", "pee")
            or abs(self._squat.velocity) > 1.5
            or abs(self._fatness.velocity) > 0.08
            or abs(self._bust_y.velocity) > 1.8
            or abs(self._bust_y.value) > 0.22
            or abs(self._bust_y_r.velocity) > 1.8
            or abs(self._bust_y_r.value) > 0.22
            or abs(self._bust_x.velocity) > 1.8
            or abs(self._thigh_jiggle.velocity) > 1.5
            or abs(self._thigh_jiggle.value) > 0.20
            or abs(self._skirt.velocity) > 1.5
            or abs(self._skirt_flare.velocity) > 0.15
            or abs(self._skirt_gravity.velocity) > 0.15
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
        fatness: float | None = None,
    ) -> RigPose:
        """Advance one frame and return the pose to draw."""
        self.time += dt
        previous_speed = self.speed
        self.speed = (x - self.x) / dt
        self.x = float(x)
        if pose != self.pose_name:
            self.pose_name = pose
            if self._acro_kind == "handwalk" and pose not in _ACRO_POSES:
                self._acro_kind = "handwalk_dismount"
                self._acro_t = 0.0
            if pose in _ACRO_POSES:
                self._acro_kind = pose
                self._acro_t = 0.0
                self._acro_landed = False
                self._acro_base_dir = self._direction()
                self._hop_t = None
                self._bust_y.velocity += 34.0
                self._bust_y_r.velocity += 30.0
                self._thigh_jiggle.velocity += 18.0
                if pose == "handwalk":
                    self._handwalk_start_x = self.x
            elif pose in _HOP_POSES:
                self._hop_t, self._hop_height = 0.0, _HOP_POSES[pose]
                self._hop_landed = False
                self._bust_y.velocity += 24.0
                self._bust_y_r.velocity += 20.0
                self._thigh_jiggle.velocity += 12.0
            elif pose in ("point", "wave", "ara", "shy"):
                # Expressive gesture shifts give a soft secondary chest sway
                self._bust_y.velocity += 18.0
                self._bust_y_r.velocity += 15.0
                self._bust_x.velocity += 14.0
        if speech != self._speech:
            self._speech = speech
            if speech and not speech.lower().startswith("zzz"):
                self._talk_left = _clamp(0.06 * len(speech), 0.35, 1.3)

        self._step_turn(facing, dt)
        foot_landed = self._step_feet(dt)
        acro = self._step_acro(dt)
        hop_imp = 0.0
        if acro is not None:
            lift, stretch = acro.lift, acro.stretch
            body_rot = acro.body_rot
            effective_turn = acro.turn_override if acro.turn_override is not None else self.turn
        else:
            lift, stretch, hop_imp = self._step_hop(dt)
            body_rot = 0.0
            effective_turn = self.turn
        target = pose_target(pose)
        far_foot, near_foot, drop = self._legs(lift)
        if acro is not None and acro.legs is not None:
            far_foot, near_foot = acro.legs
        self._step_arms(target, far_foot, near_foot, dt, acro_arms=acro.arms if acro is not None else None)

        u_speed = abs(self.speed) / self.unit
        forward = -self.speed / self.unit * self._direction()  # + when moving where she faces
        self._effort += (min(1.0, u_speed / 350.0) - self._effort) * min(1.0, dt * 1.2)
        breath_hz = 0.27 + 0.45 * self._effort
        self._phase += 2.0 * math.pi * breath_hz * dt
        breath = 0.5 - 0.5 * math.cos(self._phase)
        sway = math.sin(self.time * 1.1 + 0.7)

        walk_lean = _clamp(forward * 0.014, -5.0, 7.0)
        strain = 1.4 * math.sin(self.time * 28.0) if pose == "poop" else 0.0
        lean = self._lean.step(target.lean + walk_lean + 0.7 * sway + strain, dt)
        tilt_target = target.tilt + 1.2 * math.sin(self.time * 0.83) - walk_lean * 0.4
        nod_target = target.head_drop + (acro.head_drop if acro is not None else 0.0)
        if pose == "sleep":
            nod_target += 1.5 + 1.5 * math.sin(self.time * 1.7)
            tilt_target += 2.0 * math.sin(self.time * 1.7)
        elif pose == "eat":
            nod_target += 2.2 * math.sin(self.time * 16.0)
        elif pose == "poop":
            nod_target += 1.2 * math.sin(self.time * 28.0)
        tilt = self._tilt.step(tilt_target, dt)
        nod = self._nod.step(nod_target, dt)

        squat_target = 38.0 if pose == "poop" else (24.0 if pose == "pee" else 0.0)
        squat = self._squat.step(squat_target, dt)
        if fatness is not None:
            fat_val = self._fatness.step(max(0.0, min(6.0, float(fatness))), dt)
        else:
            fat_val = self._fatness.step(self._fatness.value, dt)

        # Cloth, hair, and jiggle springs driven by horizontal/vertical acceleration, rotation & gravity
        accel = (self.speed - previous_speed) / dt / self.unit * -self._direction()
        bounce = (lift - self._last_lift) / dt
        self._last_lift = lift

        rot_delta = ((body_rot - self._last_body_rot + 180.0) % 360.0) - 180.0
        rot_vel = rot_delta / dt
        self._last_body_rot = body_rot
        rot_rad = math.radians(body_rot)
        # World gravity (0, +1) transformed into body-local coordinates
        local_gx = -math.sin(rot_rad)
        local_gy = math.cos(rot_rad)
        inversion = 0.5 * (1.0 - local_gy)  # 0 upright .. 0.5 sideways .. 1 fully upside down

        pelvis_y = drop + squat - lift
        pelvis_vel = (pelvis_y - self._last_pelvis_y) / dt
        pelvis_acc = (pelvis_vel - self._last_pelvis_vel) / dt
        self._last_pelvis_y = pelvis_y
        self._last_pelvis_vel = pelvis_vel

        turn_vel = (effective_turn - self._last_turn) / dt
        self._last_turn = effective_turn

        # Inject crisp, juicy impact impulses on footsteps, hops, and acrobatic landings
        if foot_landed:
            self._step_side = -self._step_side
            step_scale = _clamp(0.75 + u_speed / 280.0, 0.75, 1.55)
            self._bust_y.velocity += 48.0 * step_scale
            self._bust_y_r.velocity += 42.0 * step_scale
            self._bust_x.velocity += 18.0 * self._step_side * step_scale
            self._thigh_jiggle.velocity += 28.0 * step_scale
        if hop_imp > 0.0:
            self._bust_y.velocity += 86.0 * hop_imp
            self._bust_y_r.velocity += 78.0 * hop_imp
            self._bust_x.velocity += 20.0 * hop_imp
            self._thigh_jiggle.velocity += 44.0 * hop_imp
            self._skirt_flare.velocity += 1.4 * hop_imp
            self._hair.velocity += 22.0 * hop_imp
        if acro is not None and acro.landing_impulse > 0.0:
            imp = acro.landing_impulse
            self._bust_y.velocity += 132.0 * imp
            self._bust_y_r.velocity += 122.0 * imp
            self._bust_x.velocity += 34.0 * imp
            self._thigh_jiggle.velocity += 68.0 * imp
            self._skirt_flare.velocity += 3.2 * imp
            self._hair.velocity += 40.0 * imp

        drag = _clamp(forward * 0.020, -8.0, 8.0) + _clamp(accel * 0.0006, -3.0, 3.0)
        spin_lag = _clamp(-rot_vel * 0.009, -7.0, 7.0)
        hair_grav = local_gx * 7.5 + spin_lag * 0.65
        hair = self._hair.step(drag + hair_grav - _clamp(bounce * 0.03, -4.0, 4.0) + 0.5 * sway, dt)

        skirt_target = drag * 0.65 + local_gx * 10.5 + spin_lag
        skirt = self._skirt.step(skirt_target, dt)
        centrifugal = min(0.14, (abs(rot_vel) / 680.0) ** 2 * 0.14)
        flare_target = (
            (acro.skirt_flare if acro is not None else 0.0)
            + inversion * 0.16
            + centrifugal
            + _clamp(-bounce * 0.0022, -0.06, 0.16)
        )
        skirt_flare = self._skirt_flare.step(flare_target, dt)
        cloth_lag = self._skirt_gravity.step(inversion, dt)
        # Follow gravity through fast flips, with a spring tail as the cloth settles.
        skirt_gravity = 0.75 * inversion + 0.25 * cloth_lag
        flutter_energy = _clamp(
            inversion * 1.35
            + abs(rot_vel) / 520.0
            + abs(self._skirt.velocity) / 42.0
            + abs(self._skirt_flare.velocity) * 0.55,
            0.0,
            2.6,
        )
        skirt_wave = flutter_energy * math.sin(self.time * 18.0 + 0.6 * sway)

        # Inertia pulls breasts/thighs opposite to pelvis acceleration (+ wave/breathing heave)
        arm_energy = _clamp((self._arms[0][1].velocity - self._arms[1][1].velocity) * 0.003, -1.8, 1.8)
        bust_y_target = _clamp(-pelvis_acc * 0.0085 - bounce * 0.024 - breath * 1.25 + arm_energy * 0.4, -10.5, 10.5)
        bust_y_r_target = _clamp(
            -pelvis_acc * 0.0090 - bounce * 0.024 - breath * 1.25 + 0.45 * sway - arm_energy * 0.35, -10.5, 10.5
        )
        bust_x_target = _clamp(-accel * 0.0028 - turn_vel * 0.85 + 0.75 * sway + arm_energy * 0.55, -6.0, 6.0)
        thigh_target = _clamp(-pelvis_acc * 0.0042 + (1.0 - stretch) * 20.0, -4.8, 4.8)
        bust_y = self._bust_y.step(bust_y_target, dt)
        bust_y_r = self._bust_y_r.step(bust_y_r_target, dt)
        bust_x = self._bust_x.step(bust_x_target, dt)
        thigh_jiggle = self._thigh_jiggle.step(thigh_target, dt)

        look_x, look_y = self._gaze(target, look_at, dt)
        floor_support = 0.0
        if self._acro_kind in _SUPPORTED_ACRO_POSES:
            floor_support = 1.0 - _clamp((abs(body_rot - 180.0) - 6.0) / 42.0, 0.0, 1.0)
        self.rig = RigPose(
            far_arm=ArmPose(self._arms[0][0].value, self._arms[0][1].value, self._hands[0]),
            near_arm=ArmPose(self._arms[1][0].value, self._arms[1][1].value, self._hands[1]),
            far_foot=far_foot,
            near_foot=near_foot,
            body_drop=pelvis_y,
            lean=lean,
            head_tilt=tilt,
            head_drop=nod,
            look_x=look_x,
            look_y=look_y,
            breath=breath,
            hair=_clamp(hair, -13.0, 13.0),
            skirt=_clamp(skirt, -14.0, 14.0),
            eyes=self._step_eyes(target, dt),
            mouth=(
                0.18 + 0.68 * (0.5 - 0.5 * math.cos(self.time * 16.0))
                if pose == "eat"
                else self._step_mouth(dt)
            ),
            expression=target.expression,
            turn=effective_turn,
            stretch=stretch,
            body_rot=body_rot,
            bust_x=_clamp(bust_x, -6.2, 6.2),
            bust_y=_clamp(bust_y, -9.5, 9.5),
            bust_y_r=_clamp(bust_y_r, -9.5, 9.5),
            thigh_jiggle=_clamp(thigh_jiggle, -4.2, 4.2),
            skirt_flare=_clamp(skirt_flare, -0.10, 0.42),
            skirt_gravity=_clamp(skirt_gravity, 0.0, 1.0),
            skirt_wave=_clamp(skirt_wave, -3.2, 3.2),
            palm_support=0.0 if self._acro_kind == "headstand" else floor_support,
            head_support=floor_support if self._acro_kind == "headstand" else 0.0,
            palm_targets=acro.palm_targets if acro is not None else None,
            fatness=max(0.0, min(6.0, fat_val)),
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

    def _step_feet(self, dt: float) -> bool:
        v = self.speed
        v_units = abs(v) / self.unit
        moving = v_units > 12.0
        spread = 3.0 if moving else 10.5
        direction = self._direction()
        homes = [self.x + off * self.unit * direction for off in (-spread, spread)]
        airborne = self._hop_t is not None or self._acro_kind is not None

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

        landed = False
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
                landed = True
        return landed

    def _step_acro(self, dt: float) -> _AcroFrame | None:
        """Advance an active acrobatic maneuver."""
        kind = self._acro_kind
        if kind is None:
            return None
        self._acro_t += dt
        t = self._acro_t

        # Keep world-space feet synced under her while airborne so landing has no snap
        direction = self._direction()
        for foot, off in zip(self.feet, (-10.5, 10.5)):
            foot.x = self.x + off * self.unit * direction
            foot.swing = None

        if kind == "backflip":
            crouch_s, air_s, land_s = 0.14, 0.52, 0.22
            if t < crouch_s:
                u = t / crouch_s
                return _AcroFrame(
                    stretch=1.0 - 0.11 * math.sin(u * math.pi / 2.0),
                    arms=((-24.0, -32.0, "open"), (-20.0, -28.0, "open")),
                )
            t -= crouch_s
            if t < air_s:
                u = t / air_s
                lift = 74.0 * 4.0 * u * (1.0 - u)
                e_rot = u * u * (3.0 - 2.0 * u)
                tuck = math.sin(u * math.pi)
                return _AcroFrame(
                    lift=lift,
                    stretch=1.0 + 0.05 * abs(1.0 - 2.0 * u),
                    body_rot=-360.0 * e_rot,
                    arms=(
                        (26.0 + 110.0 * tuck, 58.0 + 96.0 * tuck, "open"),
                        (-22.0 - 95.0 * tuck, -38.0 - 85.0 * tuck, "open"),
                    ),
                    legs=(
                        FootPose(x=-10.0, lift=lift + 36.0 * tuck, pitch=-28.0 * tuck),
                        FootPose(x=10.0, lift=lift + 32.0 * tuck, pitch=-28.0 * tuck),
                    ),
                    skirt_flare=0.25 * tuck,
                )
            t -= air_s
            if t < land_s:
                u = t / land_s
                imp = 0.0
                if not self._acro_landed:
                    self._acro_landed = True
                    imp = 1.0
                return _AcroFrame(
                    stretch=1.0 - 0.10 * math.sin(u * math.pi),
                    skirt_flare=0.16 * (1.0 - u),
                    landing_impulse=imp,
                )
            self._acro_kind = None
            return None

        if kind == "cartwheel":
            lunge_s, spin_s, land_s = 0.10, 0.46, 0.12
            if t < lunge_s:
                u = t / lunge_s
                return _AcroFrame(
                    stretch=1.0 - 0.06 * math.sin(u * math.pi / 2.0),
                    arms=((120.0 * u, 130.0 * u, "open"), (-110.0 * u, -120.0 * u, "open")),
                )
            t -= lunge_s
            if t < spin_s:
                u = t / spin_s
                split = math.sin(u * math.pi)
                lift = 36.0 * split
                return _AcroFrame(
                    lift=lift,
                    stretch=1.0 + 0.03 * split,
                    body_rot=360.0 * u,
                    arms=((168.0, 174.0, "open"), (-164.0, -170.0, "open")),
                    legs=(
                        FootPose(x=-8.0 - 38.0 * split, lift=lift + 14.0 * split, pitch=-20.0 * split),
                        FootPose(x=8.0 + 38.0 * split, lift=lift + 14.0 * split, pitch=20.0 * split),
                    ),
                    skirt_flare=0.22 * split,
                )
            t -= spin_s
            if t < land_s:
                u = t / land_s
                imp = 0.0
                if not self._acro_landed:
                    self._acro_landed = True
                    imp = 0.85
                return _AcroFrame(
                    stretch=1.0 - 0.08 * math.sin(u * math.pi),
                    skirt_flare=0.12 * (1.0 - u),
                    landing_impulse=imp,
                )
            self._acro_kind = None
            return None

        if kind in _HANDWALK_POSES:
            return self._step_handwalk(t, dismount=kind == "handwalk_dismount")

        if kind in _BALANCE_POSES:
            up_s, hold_s, down_s = 0.26, 0.60, 0.28
            on_head = kind == "headstand"
            arms_up = ((175.0, 178.0, "open"), (-175.0, -178.0, "open"))
            if on_head:
                target = POSES[kind]
                arms_up = (target.far, target.near)
            arms_brace = ((30.0, 48.0, "open"), (-26.0, -40.0, "open"))
            head_drop = 2.0 if on_head else 6.0
            if t < up_s:
                u = t / up_s
                e = u * u * (3.0 - 2.0 * u)
                scissor = math.sin(u * math.pi)
                lift = 14.0 * scissor + 16.0 * e
                return _AcroFrame(
                    lift=lift,
                    stretch=1.0 - 0.05 * math.sin(u * math.pi) * (1.0 - e),
                    body_rot=180.0 * e,
                    arms=arms_up,
                    legs=(
                        FootPose(x=-10.0 - 20.0 * scissor, lift=lift + 16.0 * scissor, pitch=-18.0 * e),
                        FootPose(x=10.0 + 14.0 * scissor, lift=lift + 6.0 * scissor, pitch=-12.0 * e),
                    ),
                    skirt_flare=0.22 * e,
                    head_drop=head_drop * e,
                )
            t -= up_s
            if t < hold_s:
                u = t / hold_s
                kick = math.sin(u * 3.0 * math.pi)
                if on_head:
                    kick *= 0.5
                bal = math.sin(u * 2.0 * math.pi)
                lift = 16.0 + 2.2 * abs(math.sin(u * 3.0 * math.pi))
                return _AcroFrame(
                    lift=lift,
                    body_rot=180.0 if on_head else 180.0 + 2.0 * bal,
                    arms=arms_up,
                    legs=(
                        FootPose(x=-10.0 + 24.0 * kick, lift=lift + 20.0 * max(0.0, kick), pitch=-20.0),
                        FootPose(x=10.0 - 24.0 * kick, lift=lift + 20.0 * max(0.0, -kick), pitch=-20.0),
                    ),
                    skirt_flare=0.24 + 0.04 * math.sin(u * 4.0 * math.pi),
                    head_drop=head_drop,
                )
            t -= hold_s
            if t < down_s:
                u = t / down_s
                e = u * u * (3.0 - 2.0 * u)
                scissor = math.sin(u * math.pi)
                lift = 14.0 * scissor + 16.0 * (1.0 - e)
                imp = 0.0
                if u >= 0.80 and not self._acro_landed:
                    self._acro_landed = True
                    imp = 0.80
                stretch = 1.0 - 0.09 * math.sin(max(0.0, (u - 0.72) / 0.28) * math.pi) if u > 0.72 else 1.0
                return _AcroFrame(
                    lift=lift,
                    stretch=stretch,
                    body_rot=180.0 * (1.0 - e),
                    arms=arms_up if u < 0.48 else arms_brace,
                    legs=(
                        FootPose(x=-10.0 + 16.0 * scissor, lift=lift + 4.0 * scissor, pitch=-14.0 * (1.0 - e)),
                        FootPose(x=10.0 - 18.0 * scissor, lift=lift + 14.0 * scissor, pitch=-14.0 * (1.0 - e)),
                    ),
                    skirt_flare=0.22 * (1.0 - e),
                    landing_impulse=imp,
                    head_drop=head_drop * (1.0 - e),
                )
            self._acro_kind = None
            return None

        if kind == "twirl":
            crouch_s, air_s, land_s = 0.11, 0.46, 0.15
            if t < crouch_s:
                u = t / crouch_s
                return _AcroFrame(stretch=1.0 - 0.08 * math.sin(u * math.pi / 2.0))
            t -= crouch_s
            if t < air_s:
                u = t / air_s
                lift = 54.0 * 4.0 * u * (1.0 - u)
                s = math.sin(u * math.pi)
                turn_val = self._acro_base_dir * math.cos(u * 2.0 * math.pi)
                return _AcroFrame(
                    lift=lift,
                    stretch=1.0 + 0.04 * abs(1.0 - 2.0 * u),
                    turn_override=turn_val,
                    arms=((32.0, 152.0, "open"), (-34.0, -148.0, "open")),
                    legs=(
                        FootPose(x=-14.0, lift=lift + 14.0 * s, pitch=-26.0 * s),
                        FootPose(x=12.0, lift=lift + 6.0 * s, pitch=-22.0 * s),
                    ),
                    skirt_flare=0.28 * s,
                )
            t -= air_s
            if t < land_s:
                u = t / land_s
                imp = 0.0
                if not self._acro_landed:
                    self._acro_landed = True
                    imp = 0.85
                return _AcroFrame(
                    stretch=1.0 - 0.08 * math.sin(u * math.pi),
                    skirt_flare=0.14 * (1.0 - u),
                    landing_impulse=imp,
                )
            self._acro_kind = None
            return None

        self._acro_kind = None
        return None

    def _step_handwalk(self, t: float, *, dismount: bool) -> _AcroFrame | None:
        if dismount and t >= HANDWALK_DISMOUNT_S:
            self._acro_kind = None
            return None

        progress = 1.0 - t / HANDWALK_DISMOUNT_S if dismount else min(1.0, t / HANDWALK_KICK_UP_S)
        raised = progress * progress * (3.0 - 2.0 * progress)
        lift = 16.0 * raised
        target = POSES["idle" if dismount and progress < 0.5 else "handwalk"]
        distance = abs(self.x - self._handwalk_start_x) / self.unit
        stride = 96.0
        stance = 0.55
        half_step = stride * stance / 2.0
        palms: list[Point] = []
        for idx, (shoulder_x, _shoulder_y) in enumerate(SHOULDERS):
            phase = (distance / stride + idx * 0.5) % 1.0
            if phase < stance:
                # Cancel the body's advance so this palm stays in the same world position.
                palms.append((shoulder_x + half_step - stride * phase, 0.0))
            else:
                swing = (phase - stance) / (1.0 - stance)
                ease = swing * swing * (3.0 - 2.0 * swing)
                palms.append((shoulder_x + half_step * (2.0 * ease - 1.0), 24.0 * math.sin(math.pi * swing)))

        kick = math.sin(math.tau * distance / stride) * raised
        # Tuck the knees as she rotates forward off her palms at the end of the walk.
        tuck = 60.0 * math.sin(progress * math.pi) if dismount else 0.0
        body_rot = 360.0 - 180.0 * raised if dismount else 180.0 * raised
        return _AcroFrame(
            lift=lift,
            body_rot=body_rot,
            arms=(target.far, target.near),
            legs=(
                FootPose(x=-10.5 + 13.0 * kick, lift=lift + tuck + 15.0 * max(0.0, kick), pitch=-18.0 * raised),
                FootPose(x=10.5 - 13.0 * kick, lift=lift + tuck + 15.0 * max(0.0, -kick), pitch=-18.0 * raised),
            ),
            skirt_flare=0.24 * raised,
            head_drop=6.0 * raised,
            palm_targets=(palms[0], palms[1]),
        )

    def _step_hop(self, dt: float) -> tuple[float, float, float]:
        """Anticipation crouch, ballistic arc, soft landing. Returns (lift, stretch, landing_impulse)."""
        if self._hop_t is None:
            return 0.0, 1.0, 0.0
        self._hop_t += dt
        t = self._hop_t
        if t < _HOP_CROUCH_S:
            return 0.0, 1.0 - 0.055 * math.sin(t / _HOP_CROUCH_S * math.pi / 2.0), 0.0
        t -= _HOP_CROUCH_S
        if t < _HOP_AIR_S:
            u = t / _HOP_AIR_S
            return self._hop_height * 4.0 * u * (1.0 - u), 1.0 + 0.035 * abs(1.0 - 2.0 * u), 0.0
        t -= _HOP_AIR_S
        if t < _HOP_LAND_S:
            imp = 0.0
            if not self._hop_landed:
                self._hop_landed = True
                imp = _clamp(self._hop_height / 17.0, 0.55, 1.15)
            return 0.0, 1.0 - 0.065 * math.sin(t / _HOP_LAND_S * math.pi), imp
        self._hop_t = None
        return 0.0, 1.0, 0.0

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

    def _step_arms(
        self,
        target: PoseTarget,
        far_foot: FootPose,
        near_foot: FootPose,
        dt: float,
        *,
        acro_arms: tuple[tuple[float, float, str], tuple[float, float, str]] | None = None,
    ) -> None:
        walk = _clamp(abs(self.speed) / self.unit / 70.0, 0.0, 1.0)
        bend = _clamp(abs(self.speed) / self.unit * 0.05, 0.0, 22.0)
        swing = (far_foot.x - near_foot.x) * 0.36  # + when the near foot leads
        # Torso hides the far arm behind her, so each arm keeps to its visible side
        walk_angles = (
            (_clamp(9.0 + swing, -5.0, 26.0), _clamp(14.0 + swing * 1.3 + bend, 2.0, 60.0)),
            (_clamp(-9.0 - swing, -28.0, 8.0), _clamp(-4.0 - swing * 1.1 + bend, -26.0, 34.0)),
        )
        rest_pair = acro_arms if acro_arms is not None else (target.far, target.near)
        for idx, rest in enumerate(rest_pair):
            upper, fore, hand = rest
            if acro_arms is None:
                if idx == 0 and self.pose_name == "wave":
                    fore += 17.0 * math.sin(self.time * 13.0)
                elif idx == 0 and self.pose_name == "eat":
                    fore += 14.0 * math.sin(self.time * 14.0)
                elif idx == 0 and self.pose_name == "work":
                    fore += 2.5 * math.sin(self.time * 9.0)
                if self.pose_name == "sleep":
                    walk = 0.0
                upper += (walk_angles[idx][0] - upper) * walk
                fore += (walk_angles[idx][1] - fore) * walk
                if walk > 0.5:
                    hand = "relaxed" if idx == 0 else "open"
            spring_u, spring_f = self._arms[idx]
            rate = 32.0 if acro_arms is not None else (26.0 if walk > 0.5 else 14.0)
            spring_u.omega, spring_f.omega = rate, rate
            spring_u.step(upper, dt)
            spring_f.step(fore, dt)
            # Swap the hand drawing mid-swing, where the motion hides it
            if hand != self._hands[idx] and (acro_arms is not None or abs(spring_f.value - fore) < 62.0):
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
