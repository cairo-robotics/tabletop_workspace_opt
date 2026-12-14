"""Headless, layout-driven virtual-user shared-autonomy experiment."""

from dataclasses import asdict, dataclass
import heapq
import json
import math

import numpy as np


POLICIES = ("manual", "bayesian", "pomdp")
PHASES = (
    "intent_control", "auto_pregrasp", "pregrasp_adjustment",
    "auto_grasp", "lift_and_verify", "done",
)


def unit(vector):
    vector = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(vector))
    return np.zeros_like(vector) if norm < 1e-12 else vector / norm


def angle_deg(first, second):
    first, second = unit(first), unit(second)
    if not np.any(first) or not np.any(second):
        return 0.0
    return math.degrees(math.acos(float(np.clip(np.dot(first, second), -1.0, 1.0))))


def clamp_planar_angle(reference, candidate, max_angle_deg):
    """Clamp candidate to a planar cone around reference, preserving its norm."""
    reference = np.asarray(reference, dtype=float)
    candidate = np.asarray(candidate, dtype=float)
    before = angle_deg(reference, candidate)
    if (np.linalg.norm(reference) < 1e-12 or np.linalg.norm(candidate) < 1e-12
            or before <= float(max_angle_deg)):
        return candidate.copy(), False, before
    ref_theta = math.atan2(float(reference[1]), float(reference[0]))
    cand_theta = math.atan2(float(candidate[1]), float(candidate[0]))
    delta = math.atan2(math.sin(cand_theta - ref_theta), math.cos(cand_theta - ref_theta))
    limited = math.copysign(math.radians(float(max_angle_deg)), delta if abs(delta) > 1e-12 else 1.0)
    magnitude = float(np.linalg.norm(candidate))
    guarded = magnitude * np.asarray([math.cos(ref_theta + limited), math.sin(ref_theta + limited)])
    return guarded, True, before


@dataclass
class SimConfig:
    dt: float = 0.05
    max_episode_sec: float = 30.0
    user_speed_mps: float = 0.039
    user_direction_noise_rad: float = 0.12
    user_direction_bias_sigma_rad: float = 0.0
    user_noise_correlation: float = 0.0
    user_speed_cv: float = 0.0
    reaction_delay_mean_sec: float = 0.0
    reaction_delay_sigma_sec: float = 0.0
    pause_probability_per_sec: float = 0.0
    pause_duration_mean_sec: float = 0.0
    pause_duration_sigma_sec: float = 0.0
    lapse_probability: float = 0.02
    intent_confidence_threshold: float = 0.70
    intent_margin_threshold: float = 0.20
    commit_delay_sec: float = 1.80
    pregrasp_speed_mps: float = 0.10
    pregrasp_error_sigma_m: float = 0.010
    pregrasp_error_max_m: float = 0.025
    correction_speed_mps: float = 0.025
    correction_noise_rad: float = 0.08
    pregrasp_confirm_delay_sec: float = 2.32
    user_alignment_tolerance_m: float = 0.006
    grasp_xy_tolerance_m: float = 0.012
    grasp_duration_sec: float = 1.20
    lift_duration_sec: float = 0.80
    object_radius_m: float = 0.035
    collision_padding_m: float = 0.012
    placement_error_sigma_m: float = 0.0
    placement_error_max_m: float = 0.0
    start_error_sigma_m: float = 0.0
    rationality: float = 8.0
    belief_stickiness: float = 0.98
    assist_gain: float = 0.70
    # Analytical QMDP defaults from scripts/pomdp_online_node.py.
    qmdp_action_step_m: float = 0.025
    qmdp_distance_weight: float = 1.0
    qmdp_effort_weight: float = 0.05
    qmdp_deviation_weight: float = 0.05
    qmdp_assistance_blend: float = 0.35
    qmdp_action_directions: int = 8
    qmdp_human_guard_enabled: bool = True
    qmdp_human_guard_max_angle_deg: float = 60.0
    qmdp_grid_resolution_m: float = 0.015
    qmdp_grid_workspace_margin_m: float = 0.15
    qmdp_grid_obstacle_inflation_m: float = 0.025
    qmdp_grid_obstacle_cost: float = 30.0
    template_direction_weight: float = 0.25
    template_perturb_scale: float = 0.0
    template_perturb_block_points: int = 8


DEFAULT_LAYOUT = {
    "layout_id": "minimal_three_goal",
    "start_pose": [0.40, -0.28, 0.42],
    "objects": [
        {"id": "left", "pose": [0.56, 0.18, 0.04], "pregrasp_pose": [0.56, 0.18, 0.20]},
        {"id": "center", "pose": [0.66, 0.00, 0.04], "pregrasp_pose": [0.66, 0.00, 0.20]},
        {"id": "right", "pose": [0.58, -0.18, 0.04], "pregrasp_pose": [0.58, -0.18, 0.20]},
    ],
}


def validate_layout(layout):
    if len(layout.get("start_pose", [])) < 3:
        raise ValueError("layout.start_pose must contain xyz")
    objects = layout.get("objects") or []
    if len(objects) < 2:
        raise ValueError("layout requires at least two objects")
    ids = []
    for item in objects:
        ids.append(str(item.get("id", "")))
        if len(item.get("pose", [])) < 3 or len(item.get("pregrasp_pose", [])) < 3:
            raise ValueError("every object requires pose and pregrasp_pose xyz")
    if not all(ids) or len(ids) != len(set(ids)):
        raise ValueError("object ids must be non-empty and unique")


def legacy_layout_to_headless(payload, position_key, pregrasp_z=0.20, object_z=0.04):
    """Convert the optimizer's initial/optimized_positions schema."""
    positions = payload.get(position_key)
    if not isinstance(positions, dict):
        raise ValueError("legacy layout has no {} mapping".format(position_key))
    candidate_ids = [str(value) for value in payload.get("candidate_ids", positions.keys())]
    names = list(payload.get("object_names") or [])
    radii = list(payload.get("radii_m") or [])
    objects = []
    for index, candidate_id in enumerate(candidate_ids):
        item = positions.get(candidate_id)
        if not isinstance(item, dict) or len(item.get("xy", [])) < 2:
            raise ValueError("{} is missing candidate {}".format(position_key, candidate_id))
        xy = [float(item["xy"][0]), float(item["xy"][1])]
        objects.append({
            "id": candidate_id,
            "name": str(item.get("object_name") or (names[index] if index < len(names) else candidate_id)),
            "pose": [xy[0], xy[1], float(object_z)],
            "pregrasp_pose": [xy[0], xy[1], float(pregrasp_z)],
            "radius_m": float(radii[index]) if index < len(radii) else 0.035,
        })
    start_xy = payload.get("start_xy") or payload.get("plate_xy")
    if not isinstance(start_xy, (list, tuple)) or len(start_xy) < 2:
        raise ValueError("legacy layout requires start_xy or plate_xy")
    layout = {
        "layout_id": "{}:{}".format(payload.get("layout_id", "legacy"), position_key),
        "source_position_key": position_key,
        "start_pose": [float(start_xy[0]), float(start_xy[1]), 0.42],
        "objects": objects,
    }
    validate_layout(layout)
    return layout


def load_templates(path):
    if not path:
        return []
    templates = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            points = row.get("normalized_xy") or []
            if row.get("control_phase") == "teleop" and len(points) >= 2:
                templates.append(row)
    return templates


class TemplateUser:
    def __init__(self, template, rng, config):
        self.rng = rng
        self.config = config
        self.points = np.asarray((template or {}).get("normalized_xy") or [], dtype=float)
        self.times = np.asarray((template or {}).get("normalized_time") or [], dtype=float)
        self.duration = float((template or {}).get("duration_sec") or 0.0)
        self.start = None
        self.direction_bias = 0.0
        self.direction_noise = 0.0
        self.speed_scale = 1.0
        self.reaction_delay = 0.0
        self.pause_remaining = 0.0
        self.replay_points = self.points.copy()

    def reset(self, start):
        self.start = np.asarray(start, dtype=float).copy()
        self.direction_bias = (
            self.rng.normal(0.0, self.config.user_direction_bias_sigma_rad)
            if self.config.user_direction_bias_sigma_rad > 0.0 else 0.0)
        self.direction_noise = 0.0
        self.speed_scale = (max(0.25, self.rng.normal(1.0, self.config.user_speed_cv))
                            if self.config.user_speed_cv > 0.0 else 1.0)
        self.reaction_delay = (max(0.0, self.rng.normal(
            self.config.reaction_delay_mean_sec,
            self.config.reaction_delay_sigma_sec,
        )) if (self.config.reaction_delay_mean_sec > 0.0
               or self.config.reaction_delay_sigma_sec > 0.0) else 0.0)
        self.pause_remaining = 0.0
        self.replay_points = self.points.copy()
        if len(self.points) >= 5 and self.config.template_perturb_scale > 0.0:
            increments = np.diff(self.points, axis=0)
            window = min(9, len(increments))
            kernel = np.ones(window, dtype=float) / float(window)
            smooth = np.column_stack([
                np.convolve(increments[:, axis], kernel, mode="same") for axis in range(2)
            ])
            residuals = increments - smooth
            block = max(1, min(int(self.config.template_perturb_block_points), len(residuals)))
            sampled = []
            while len(sampled) < len(residuals):
                start_index = int(self.rng.integers(0, max(1, len(residuals) - block + 1)))
                sampled.extend(residuals[start_index:start_index + block])
            perturbation = np.asarray(sampled[:len(residuals)])
            perturbed_increments = increments + self.config.template_perturb_scale * perturbation
            self.replay_points = np.vstack([self.points[0], self.points[0] + np.cumsum(
                perturbed_increments, axis=0)])

    def intent_velocity(self, state, goal, elapsed):
        if elapsed < self.reaction_delay:
            return np.zeros(2)
        if self.pause_remaining > 0.0:
            self.pause_remaining = max(0.0, self.pause_remaining - self.config.dt)
            return np.zeros(2)
        if (self.config.pause_probability_per_sec > 0.0
                and self.rng.random() < self.config.pause_probability_per_sec * self.config.dt):
            self.pause_remaining = max(0.0, self.rng.normal(
                self.config.pause_duration_mean_sec,
                self.config.pause_duration_sigma_sec,
            ))
            return np.zeros(2)
        desired = unit(goal - state)
        if len(self.replay_points) >= 2 and len(self.times) == len(self.replay_points) and self.duration > 0.0:
            tau = min(1.0, max(0.0, elapsed / self.duration))
            index = int(np.searchsorted(self.times, tau, side="right"))
            index = min(max(index, 1), len(self.replay_points) - 1)
            local_delta = self.replay_points[index] - self.replay_points[index - 1]
            goal_axis = unit(goal - self.start)
            lateral = np.array([-goal_axis[1], goal_axis[0]])
            template_direction = unit(local_delta[0] * goal_axis + local_delta[1] * lateral)
            if np.any(template_direction):
                weight = float(np.clip(self.config.template_direction_weight, 0.0, 1.0))
                desired = unit((1.0 - weight) * desired + weight * template_direction)
        theta = math.atan2(float(desired[1]), float(desired[0]))
        if self.rng.random() < self.config.lapse_probability:
            theta = self.rng.uniform(-math.pi, math.pi)
        else:
            rho = float(np.clip(self.config.user_noise_correlation, 0.0, 0.999))
            innovation = self.rng.normal(0.0, self.config.user_direction_noise_rad)
            self.direction_noise = (
                rho * self.direction_noise + math.sqrt(1.0 - rho * rho) * innovation
            )
            theta += self.direction_bias + self.direction_noise
        return (np.array([math.cos(theta), math.sin(theta)])
                * self.config.user_speed_mps * self.speed_scale)

    def correction_velocity(self, state, ideal):
        desired = unit(ideal - state)
        theta = math.atan2(float(desired[1]), float(desired[0]))
        theta += self.rng.normal(0.0, self.config.correction_noise_rad)
        return np.array([math.cos(theta), math.sin(theta)]) * self.config.correction_speed_mps


class SharedAutonomyPolicy:
    def __init__(self, name, goals, config, obstacle_xy=None, obstacle_radii=None, start=None):
        self.name = name
        self.goals = np.asarray(goals, dtype=float)
        self.config = config
        self.belief = np.ones(len(goals), dtype=float) / len(goals)
        self.obstacle_xy = np.asarray(obstacle_xy if obstacle_xy is not None else goals, dtype=float)
        self.obstacle_radii = np.asarray(
            obstacle_radii if obstacle_radii is not None
            else np.full(len(goals), config.object_radius_m), dtype=float)
        self._grid_meta = None
        self._value_maps = []
        self.last_qmdp_debug = None
        if self.name == "pomdp" and start is not None and config.qmdp_grid_obstacle_cost > 0.0:
            self._build_value_maps(np.asarray(start, dtype=float))

    def _grid_index(self, xy):
        min_x, min_y, resolution, nx, ny = self._grid_meta
        ix = int(round((float(xy[0]) - min_x) / resolution))
        iy = int(round((float(xy[1]) - min_y) / resolution))
        return None if ix < 0 or iy < 0 or ix >= nx or iy >= ny else (ix, iy)

    def _build_value_maps(self, start):
        points = np.vstack((self.goals, start[None, :]))
        margin = self.config.qmdp_grid_workspace_margin_m
        min_x, min_y = np.min(points, axis=0) - margin
        max_x, max_y = np.max(points, axis=0) + margin
        resolution = self.config.qmdp_grid_resolution_m
        nx = int(math.ceil((max_x - min_x) / resolution)) + 1
        ny = int(math.ceil((max_y - min_y) / resolution)) + 1
        self._grid_meta = (float(min_x), float(min_y), float(resolution), nx, ny)
        xs = min_x + np.arange(nx) * resolution
        ys = min_y + np.arange(ny) * resolution
        xx, yy = np.meshgrid(xs, ys)
        neighbors = ((-1, 0, resolution), (1, 0, resolution),
                     (0, -1, resolution), (0, 1, resolution),
                     (-1, -1, resolution * math.sqrt(2.0)),
                     (-1, 1, resolution * math.sqrt(2.0)),
                     (1, -1, resolution * math.sqrt(2.0)),
                     (1, 1, resolution * math.sqrt(2.0)))
        for goal_index, goal in enumerate(self.goals):
            cell_cost = np.ones((ny, nx), dtype=float)
            for obstacle_index, (position, radius) in enumerate(
                    zip(self.obstacle_xy, self.obstacle_radii)):
                if obstacle_index == goal_index:
                    continue
                inflated = float(radius) + self.config.qmdp_grid_obstacle_inflation_m
                distance = np.sqrt((xx - position[0]) ** 2 + (yy - position[1]) ** 2)
                cell_cost[distance <= inflated] += self.config.qmdp_grid_obstacle_cost
            values = np.full((ny, nx), np.inf, dtype=float)
            goal_cell = self._grid_index(goal)
            if goal_cell is None:
                self._value_maps.append(values)
                continue
            gx, gy = goal_cell
            values[gy, gx] = 0.0
            queue = [(0.0, gx, gy)]
            while queue:
                cost, x, y = heapq.heappop(queue)
                if cost > values[y, x]:
                    continue
                for dx, dy, step_cost in neighbors:
                    next_x, next_y = x + dx, y + dy
                    if next_x < 0 or next_y < 0 or next_x >= nx or next_y >= ny:
                        continue
                    edge = step_cost * 0.5 * (cell_cost[y, x] + cell_cost[next_y, next_x])
                    next_cost = cost + edge
                    if next_cost < values[next_y, next_x]:
                        values[next_y, next_x] = next_cost
                        heapq.heappush(queue, (next_cost, next_x, next_y))
            self._value_maps.append(values)

    def _cost_to_go(self, goal_index, xy):
        if not self._value_maps:
            return float(np.linalg.norm(self.goals[goal_index] - xy))
        cell = self._grid_index(xy)
        if cell is None:
            return (float(np.linalg.norm(self.goals[goal_index] - xy))
                    + self.config.qmdp_grid_workspace_margin_m)
        ix, iy = cell
        cost = float(self._value_maps[goal_index][iy, ix])
        return cost if math.isfinite(cost) else (
            float(np.linalg.norm(self.goals[goal_index] - xy))
            + self.config.qmdp_grid_obstacle_cost)

    def observe(self, state, user_velocity):
        direction = unit(user_velocity)
        likelihood = np.asarray([
            math.exp(self.config.rationality * float(np.dot(direction, unit(goal - state))))
            for goal in self.goals
        ])
        uniform = np.ones(len(self.goals)) / len(self.goals)
        prior = self.config.belief_stickiness * self.belief + (1.0 - self.config.belief_stickiness) * uniform
        self.belief = prior * np.maximum(likelihood, 1e-9)
        self.belief /= self.belief.sum()

    def prediction(self):
        top = int(np.argmax(self.belief))
        ordered = np.sort(self.belief)[::-1]
        margin = float(ordered[0] - ordered[1]) if len(ordered) > 1 else float(ordered[0])
        return top, float(self.belief[top]), margin

    def action(self, state, user_velocity):
        if self.name == "manual":
            return np.asarray(user_velocity, dtype=float)
        if self.name == "bayesian":
            top, confidence, _ = self.prediction()
            assist = unit(self.goals[top] - state) * self.config.user_speed_mps
            alpha = self.config.assist_gain * confidence
            return unit((1.0 - alpha) * user_velocity + alpha * assist) * self.config.user_speed_mps
        return self._qmdp_action(state, user_velocity)

    def _qmdp_action(self, state, user_velocity):
        step = self.config.qmdp_action_step_m
        human_magnitude = min(1.0, float(np.linalg.norm(user_velocity))
                              / max(self.config.user_speed_mps, 1e-12))
        human = unit(user_velocity) * step * human_magnitude
        candidates = [np.zeros(2), human]
        for theta in np.linspace(0.0, 2.0 * math.pi,
                                 self.config.qmdp_action_directions, endpoint=False):
            candidates.append(np.array([math.cos(theta), math.sin(theta)]) * step)
        candidates.extend(unit(goal - state) * step for goal in self.goals)
        unique = []
        for action in candidates:
            if not any(float(np.linalg.norm(action - existing)) < 1e-6 for existing in unique):
                unique.append(action)

        best, best_cost = unique[0], float("inf")
        for action in unique:
            next_state = state + action
            effort = float(np.linalg.norm(action)) / max(step, 1e-12)
            deviation = float(np.linalg.norm(action - human)) / max(step, 1e-12)
            expected = sum(
                float(probability) * (
                    self.config.qmdp_distance_weight * self._cost_to_go(goal_index, next_state)
                    + self.config.qmdp_effort_weight * effort
                    + self.config.qmdp_deviation_weight * deviation
                )
                for goal_index, (probability, goal) in enumerate(zip(self.belief, self.goals))
            )
            cost = expected
            if cost < best_cost:
                best, best_cost = action, cost
        blend = float(np.clip(self.config.qmdp_assistance_blend, 0.0, 1.0))
        blended = (1.0 - blend) * human + blend * best
        guarded, guard_triggered, pre_guard_angle = clamp_planar_angle(
            human, blended, self.config.qmdp_human_guard_max_angle_deg)
        if self.config.qmdp_human_guard_enabled:
            blended = guarded
        self.last_qmdp_debug = {
            "human_action_xy": human.tolist(),
            "selected_qmdp_action_xy": best.tolist(),
            "blended_action_xy": blended.tolist(),
            "expected_cost": float(best_cost),
            "human_guard_enabled": bool(self.config.qmdp_human_guard_enabled),
            "human_guard_triggered": bool(guard_triggered and self.config.qmdp_human_guard_enabled),
            "pre_guard_angle_deg": float(pre_guard_angle),
            "post_guard_angle_deg": float(angle_deg(human, blended)),
        }
        return blended / max(step, 1e-12) * self.config.user_speed_mps


class KinematicBackend:
    def __init__(self, layout, config, rng):
        validate_layout(layout)
        self.layout = layout
        self.config = config
        self.rng = rng
        self.objects = layout["objects"]
        self.object_xy = np.asarray([item["pose"][:2] for item in self.objects], dtype=float)
        self.object_radii = np.asarray([
            float(item.get("radius_m", config.object_radius_m)) for item in self.objects
        ])
        self.pregrasp_xy = np.asarray([item["pregrasp_pose"][:2] for item in self.objects], dtype=float)
        self.state = np.asarray(layout["start_pose"][:2], dtype=float)
        if config.placement_error_sigma_m > 0.0:
            errors = rng.normal(0.0, config.placement_error_sigma_m, size=self.object_xy.shape)
            norms = np.linalg.norm(errors, axis=1)
            if config.placement_error_max_m > 0.0:
                scale = np.minimum(1.0, config.placement_error_max_m / np.maximum(norms, 1e-12))
                errors *= scale[:, None]
            self.object_xy += errors
            self.pregrasp_xy += errors
        if config.start_error_sigma_m > 0.0:
            self.state += rng.normal(0.0, config.start_error_sigma_m, size=2)
        self.collisions = set()

    def apply_velocity(self, velocity):
        previous = self.state.copy()
        self.state += np.asarray(velocity, dtype=float) * self.config.dt
        for index, position in enumerate(self.object_xy):
            if np.linalg.norm(self.state - position) <= self.object_radii[index] + self.config.collision_padding_m:
                self.collisions.add(index)
        return float(np.linalg.norm(self.state - previous))

    def execute_pregrasp(self, selected_index):
        target = self.pregrasp_xy[selected_index]
        distance = float(np.linalg.norm(target - self.state))
        duration = distance / max(self.config.pregrasp_speed_mps, 1e-9)
        self.state = target.copy()
        error = self.rng.normal(0.0, self.config.pregrasp_error_sigma_m, size=2)
        norm = float(np.linalg.norm(error))
        if norm > self.config.pregrasp_error_max_m:
            error *= self.config.pregrasp_error_max_m / norm
        self.state += error
        return duration, error

    def evaluate_grasp(self, selected_index, true_index):
        alignment_error = float(np.linalg.norm(self.state - self.pregrasp_xy[selected_index]))
        wrong_collision = any(index != selected_index for index in self.collisions)
        success = (
            selected_index == true_index
            and alignment_error <= self.config.grasp_xy_tolerance_m
            and not wrong_collision
        )
        return success, alignment_error, wrong_collision


def simulate_episode(layout, true_index, policy_name, seed, config, template=None, user=None):
    rng = np.random.default_rng(seed)
    backend = KinematicBackend(layout, config, rng)
    goals = backend.pregrasp_xy
    policy = SharedAutonomyPolicy(
        policy_name, goals, config, obstacle_xy=backend.object_xy,
        obstacle_radii=backend.object_radii, start=backend.state)
    user = user if user is not None else TemplateUser(template, rng, config)
    user.reset(backend.state)
    phase = "intent_control"
    phase_elapsed = time_sec = 0.0
    path_length = joystick_effort = 0.0
    conflicts = []
    wrong_confident = 0
    first_correct_confident_sec = None
    x_presses = 0
    selected_index = None
    commit_candidate = None
    log = []
    max_steps = int(math.ceil(config.max_episode_sec / config.dt))

    for step in range(max_steps):
        user_velocity = np.zeros(2)
        executed = np.zeros(2)
        top, confidence, margin = policy.prediction()

        if phase == "intent_control":
            user_velocity = user.intent_velocity(backend.state, goals[true_index], time_sec)
            if np.linalg.norm(user_velocity) > 1e-12:
                policy.observe(backend.state, user_velocity)
                top, confidence, margin = policy.prediction()
                executed = policy.action(backend.state, user_velocity)
            else:
                executed = np.zeros(2)
            path_length += backend.apply_velocity(executed)
            joystick_effort += float(np.linalg.norm(user_velocity)) * config.dt
            conflicts.append(angle_deg(user_velocity, executed))
            confident = confidence >= config.intent_confidence_threshold and margin >= config.intent_margin_threshold
            wrong_confident += int(confident and top != true_index)
            if confident and top == true_index and first_correct_confident_sec is None:
                first_correct_confident_sec = time_sec
            if confident:
                if commit_candidate == top:
                    phase_elapsed += config.dt
                else:
                    commit_candidate = top
                    phase_elapsed = config.dt
                if phase_elapsed >= config.commit_delay_sec:
                    selected_index = top
                    x_presses += 1
                    phase = "auto_pregrasp"
                    phase_elapsed = 0.0
            else:
                commit_candidate = None
                phase_elapsed = 0.0

        elif phase == "auto_pregrasp":
            duration, _ = backend.execute_pregrasp(selected_index)
            time_sec += duration
            phase = "pregrasp_adjustment"
            phase_elapsed = 0.0

        elif phase == "pregrasp_adjustment":
            error = float(np.linalg.norm(backend.state - goals[selected_index]))
            if error > config.user_alignment_tolerance_m:
                user_velocity = user.correction_velocity(backend.state, goals[selected_index])
                executed = user_velocity  # assistance is disabled for fine alignment
                path_length += backend.apply_velocity(executed)
                joystick_effort += float(np.linalg.norm(user_velocity)) * config.dt
            elif bool(getattr(user, "requires_explicit_confirmation", False)):
                update_confirmation = getattr(user, "update_confirmation", None)
                if update_confirmation is not None:
                    update_confirmation(backend.state, goals[selected_index])
            phase_elapsed += config.dt
            explicit = bool(getattr(user, "requires_explicit_confirmation", False))
            confirmed = bool(getattr(user, "confirm_requested", False)) if explicit else (
                phase_elapsed >= config.pregrasp_confirm_delay_sec)
            if confirmed and error <= config.user_alignment_tolerance_m:
                x_presses += 1
                phase = "auto_grasp"
                phase_elapsed = 0.0

        elif phase == "auto_grasp":
            time_sec += config.grasp_duration_sec
            phase = "lift_and_verify"

        elif phase == "lift_and_verify":
            time_sec += config.lift_duration_sec
            phase = "done"

        log.append({
            "step": step, "time_sec": time_sec, "phase": phase,
            "state_xy": backend.state.tolist(), "belief": policy.belief.tolist(),
            "top_index": top, "confidence": confidence, "margin": margin,
            "user_velocity_xy": user_velocity.tolist(), "executed_velocity_xy": executed.tolist(),
            "x_press_count": x_presses,
            "qmdp": dict(policy.last_qmdp_debug) if policy.last_qmdp_debug is not None else None,
        })
        if phase == "done":
            break
        time_sec += config.dt
        if phase not in ("auto_pregrasp", "auto_grasp", "lift_and_verify"):
            phase_elapsed += 0.0

    if selected_index is None:
        success, alignment_error, wrong_collision = False, None, False
    else:
        success, alignment_error, wrong_collision = backend.evaluate_grasp(selected_index, true_index)
    return {
        "policy": policy_name,
        "seed": int(seed),
        "true_goal": str(layout["objects"][true_index]["id"]),
        "selected_goal": str(layout["objects"][selected_index]["id"]) if selected_index is not None else "",
        "intent_correct": selected_index == true_index,
        "grasp_success": bool(success and phase == "done"),
        "completed": phase == "done",
        "final_phase": phase,
        "completion_time_sec": float(time_sec),
        "path_length_m": float(path_length),
        "joystick_effort": float(joystick_effort),
        "mean_control_conflict_deg": float(np.mean(conflicts)) if conflicts else 0.0,
        "max_control_conflict_deg": float(np.max(conflicts)) if conflicts else 0.0,
        "qmdp_intervention_fraction": (
            float(np.mean(np.asarray(conflicts) > 0.1)) if policy_name == "pomdp" and conflicts else 0.0),
        "wrong_confident_steps": int(wrong_confident),
        "first_correct_confident_sec": first_correct_confident_sec,
        "pregrasp_alignment_error_m": alignment_error,
        "wrong_object_collision": bool(wrong_collision),
        "x_press_count": int(x_presses),
        "log": log,
    }


def config_dict(config):
    return asdict(config)
