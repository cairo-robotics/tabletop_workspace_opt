"""Pure state machine for a ROS virtual joystick user."""


class VirtualUserStateMachine:
    SELECT = "select"
    WAIT_PREGRASP = "wait_pregrasp"
    ADJUST_PREGRASP = "adjust_pregrasp"
    WAIT_GRASP = "wait_grasp"
    DONE = "done"

    def __init__(self, commit_delay_sec=1.8, adjustment_sec=0.6,
                 pregrasp_confirm_delay_sec=2.3, button_pulse_sec=0.12):
        self.commit_delay_sec = float(commit_delay_sec)
        self.adjustment_sec = float(adjustment_sec)
        self.pregrasp_confirm_delay_sec = float(pregrasp_confirm_delay_sec)
        self.button_pulse_sec = float(button_pulse_sec)
        self.reset(0.0)

    def reset(self, now):
        self.phase = self.SELECT
        self.phase_started = float(now)
        self.ready_since = None
        self.button_until = None
        self.selection_confirmed = False

    def update(self, now, execution_state, selection_ready, top_matches_target):
        now = float(now)
        state = str(execution_state or "").lower()
        button_x = self.button_until is not None and now < self.button_until
        if self.button_until is not None and now >= self.button_until:
            self.button_until = None

        if self.phase == self.SELECT:
            if selection_ready and top_matches_target:
                self.ready_since = self.ready_since if self.ready_since is not None else now
                if now - self.ready_since >= self.commit_delay_sec and self.button_until is None:
                    self.button_until = now + self.button_pulse_sec
                    self.selection_confirmed = True
                    button_x = True
            else:
                self.ready_since = None
            if self.selection_confirmed and state == "exec_pregrasp":
                self.phase = self.WAIT_PREGRASP
                self.phase_started = now

        elif self.phase == self.WAIT_PREGRASP:
            if state == "wait_grasp_confirm":
                self.phase = self.ADJUST_PREGRASP
                self.phase_started = now

        elif self.phase == self.ADJUST_PREGRASP:
            elapsed = now - self.phase_started
            if elapsed >= max(self.adjustment_sec, self.pregrasp_confirm_delay_sec):
                self.button_until = now + self.button_pulse_sec
                button_x = True
                self.phase = self.WAIT_GRASP
                self.phase_started = now

        elif self.phase == self.WAIT_GRASP:
            if state.startswith("grasp_complete") or state in ("done", "wait_open_b"):
                self.phase = self.DONE
                self.phase_started = now
        return {"phase": self.phase, "button_x": button_x,
                "drive_intent": self.phase == self.SELECT and not self.selection_confirmed,
                "adjust_pregrasp": self.phase == self.ADJUST_PREGRASP}
