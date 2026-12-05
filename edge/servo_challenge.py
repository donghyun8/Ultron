class ServoChallenge:
    IDLE = "idle"
    BASELINE = "baseline"
    OUTBOUND = "outbound"
    TARGET = "target"
    RETURNING = "returning"
    COMPLETE = "complete"

    def __init__(
        self,
        offset_degrees=5.0,
        baseline_seconds=0.20,
        target_settle_seconds=0.25,
        target_observation_seconds=0.40,
        return_settle_seconds=0.35,
    ):
        if offset_degrees <= 0:
            raise ValueError("offset_degrees must be positive")

        self.offset_degrees = float(offset_degrees)
        self.baseline_seconds = max(0.0, float(baseline_seconds))
        self.target_settle_seconds = max(0.0, float(target_settle_seconds))
        self.target_observation_seconds = max(
            0.0,
            float(target_observation_seconds),
        )
        self.return_settle_seconds = max(0.0, float(return_settle_seconds))
        self._next_direction = 1
        self.reset()

    def reset(self):
        self.state = self.IDLE
        self.base_angle = None
        self.target_angle = None
        self.direction = 0
        self.started_at = None
        self.phase_started_at = None

    def start(self, base_angle, minimum_angle, maximum_angle, now):
        base_angle = float(base_angle)
        minimum_angle = float(minimum_angle)
        maximum_angle = float(maximum_angle)

        if not minimum_angle <= base_angle <= maximum_angle:
            raise ValueError("base_angle is outside the servo range")

        directions = []
        if base_angle + self.offset_degrees <= maximum_angle:
            directions.append(1)
        if base_angle - self.offset_degrees >= minimum_angle:
            directions.append(-1)
        if not directions:
            raise ValueError("servo range is too narrow for the challenge offset")

        if self._next_direction in directions:
            direction = self._next_direction
        else:
            direction = directions[0]
        self._next_direction = -direction

        self.base_angle = base_angle
        self.direction = direction
        self.target_angle = base_angle + direction * self.offset_degrees
        self.started_at = float(now)
        self.phase_started_at = float(now)
        self.state = self.BASELINE
        return self.snapshot(now)

    def update(self, now):
        now = float(now)
        command_angle = None

        if self.state == self.BASELINE:
            if now - self.phase_started_at >= self.baseline_seconds:
                self.state = self.OUTBOUND
                self.phase_started_at = now
                command_angle = self.target_angle
        elif self.state == self.OUTBOUND:
            if now - self.phase_started_at >= self.target_settle_seconds:
                self.state = self.TARGET
                self.phase_started_at = now
        elif self.state == self.TARGET:
            if now - self.phase_started_at >= self.target_observation_seconds:
                self.state = self.RETURNING
                self.phase_started_at = now
                command_angle = self.base_angle
        elif self.state == self.RETURNING:
            if now - self.phase_started_at >= self.return_settle_seconds:
                self.state = self.COMPLETE
                self.phase_started_at = now

        result = self.snapshot(now)
        result["command_angle"] = command_angle
        return result

    def snapshot(self, now=None):
        elapsed = 0.0
        if now is not None and self.started_at is not None:
            elapsed = max(0.0, float(now) - self.started_at)

        total_seconds = (
            self.baseline_seconds
            + self.target_settle_seconds
            + self.target_observation_seconds
            + self.return_settle_seconds
        )
        progress = 0.0
        if total_seconds > 0:
            progress = min(1.0, elapsed / total_seconds)
        if self.state == self.COMPLETE:
            progress = 1.0

        return {
            "state": self.state,
            "complete": self.state == self.COMPLETE,
            "base_angle": self.base_angle,
            "target_angle": self.target_angle,
            "direction": self.direction,
            "offset_degrees": self.offset_degrees,
            "elapsed_seconds": elapsed,
            "progress": progress,
        }

    def return_angle(self):
        if self.state in (self.OUTBOUND, self.TARGET, self.RETURNING):
            return self.base_angle
        return None
