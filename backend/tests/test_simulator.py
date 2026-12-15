from app.simulator.world_simulator import WorldSimulator

def test_action():
    sim = WorldSimulator()
    sim.set_action("MOVE_FORWARD")
    assert sim.action == "MOVE_FORWARD"

def test_invalid_action():
    sim = WorldSimulator()
    sim.set_action("INVALID")
    assert sim.action == "NOOP"

def test_frame_shape():
    frame = WorldSimulator().render()
    assert frame.ndim == 3 and frame.shape[2] == 3
