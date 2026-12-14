import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from shared_autonomy.virtual_user_state_machine import VirtualUserStateMachine


def test_full_x_confirm_pipeline():
    machine = VirtualUserStateMachine(commit_delay_sec=1.0, adjustment_sec=0.5,
                                      pregrasp_confirm_delay_sec=1.0, button_pulse_sec=0.1)
    assert machine.update(0.0, "wait_pregrasp_confirm", False, False)["drive_intent"]
    assert not machine.update(0.5, "wait_pregrasp_confirm", True, True)["button_x"]
    assert machine.update(1.5, "wait_pregrasp_confirm", True, True)["button_x"]
    assert not machine.update(1.7, "exec_pregrasp", False, True)["drive_intent"]
    assert machine.phase == machine.WAIT_PREGRASP
    assert machine.update(3.0, "wait_grasp_confirm", False, True)["adjust_pregrasp"]
    assert not machine.update(3.6, "wait_grasp_confirm", False, True)["button_x"]
    assert machine.update(4.0, "wait_grasp_confirm", False, True)["button_x"]
    machine.update(5.0, "grasp_complete:target", False, True)
    assert machine.phase == machine.DONE
