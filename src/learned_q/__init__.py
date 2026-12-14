"""Learned goal-Q training and inference support."""

__all__ = ["SawyerGoalQEnv"]


def __getattr__(name):
    if name == "SawyerGoalQEnv":
        from .sawyer_goal_q_env import SawyerGoalQEnv

        return SawyerGoalQEnv
    raise AttributeError(name)
