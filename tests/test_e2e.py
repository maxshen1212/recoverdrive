"""End-to-end VLM monitor (option 2, 2026-11-22): the VLM isolates sensors itself; only the shield is rule-based."""

from fakes import FakeOpenAI, make_ctx

from recoverdrive.methods import E2EMonitor, build_methods
from recoverdrive.vlm import VLMClient

CFG = {"recovery": {}, "data": {"nominal_lidar_points": 34000}}


def answer(front="ok", lidar="ok", isolate=(), note="watching nothing"):
    return {"analysis": "a", "CAM_FRONT": front, "LIDAR_TOP": lidar, "fault_type": "none", "isolate": list(isolate),
            "confidence": 0.8, "note": note}


def text_of(req):
    return " ".join(p["text"] for m in req["messages"] if isinstance(m["content"], list)
                    for p in m["content"] if p.get("type") == "text")


def test_e2e_isolates_what_the_vlm_says_and_ignores_the_checks():
    replies = iter([answer(front="faulty", isolate=["CAM_FRONT"], note="front tilted"), answer()])
    fake = FakeOpenAI(lambda req: next(replies))
    m = E2EMonitor(VLMClient("http://x", "m", client=fake), CFG)
    out = m.step(make_ctx(flags=["lidar:low_points"]))["e2e_full"]  # the checks' flag is not used
    assert out.recovery.isolated_sensors == ["camera:CAM_FRONT"] and out.action.action == "slow_down"
    assert out.alarm and out.pred_sensor == "camera:CAM_FRONT" and out.n_calls == 1
    req = fake.calls[0]
    assert "Consistency report" not in text_of(req) and "first frame" in text_of(req)
    out2 = m.step(make_ctx())["e2e_full"]  # second frame: the VLM sees its own state, then restores the sensor
    assert "isolated sensors: CAM_FRONT" in text_of(fake.calls[1]) and "front tilted" in text_of(fake.calls[1])
    assert out2.recovery.final_state == "healthy" and not out2.alarm and out2.action.action == "continue"


def test_e2e_bad_format_is_reasked_then_unresolved():
    fake = FakeOpenAI(lambda req: {"oops": 1})
    m = E2EMonitor(VLMClient("http://x", "m", client=fake), CFG)
    out = m.step(make_ctx())["e2e_full"]
    assert out.n_calls == 3 and out.recovery.final_state == "unresolved" and out.action.action == "stop"
    assert [type(x).__name__ for x in build_methods(["e2e_full"], VLMClient("http://x", "m", client=fake), CFG)] \
        == ["E2EMonitor"]


def cam_answer(front="ok", isolate=()):
    return {"analysis": "a", "CAM_FRONT": front, "fault_type": "none", "isolate": list(isolate), "confidence": 0.8,
            "note": "n"}


def test_e2ecam_vlm_judges_cameras_and_point_count_rules_judge_the_lidar():
    fake = FakeOpenAI(lambda req: cam_answer())
    m = E2EMonitor(VLMClient("http://x", "m", client=fake), CFG, "e2ecam_full")
    out = m.step(make_ctx(flags=["lidar:low_points", "camera:CAM_FRONT:low_match"]))["e2ecam_full"]
    assert out.recovery.isolated_sensors == ["lidar"] and out.pred_sensor == "lidar"  # the camera flag is ignored
    req = fake.calls[0]
    props = req["response_format"]["json_schema"]["schema"]["properties"]
    assert "LIDAR_TOP" not in props and props["isolate"]["items"]["enum"] == ["CAM_FRONT"]
    assert "LiDAR top view" not in text_of(req) and "Night and low light" not in text_of(req)
    out2 = m.step(make_ctx(flags=["lidar:low_visibility"]))["e2ecam_full"]  # needs boxes: not one of the rules
    assert out2.recovery.final_state == "healthy"


def test_e2ecam_night_adds_the_night_guide():
    fake = FakeOpenAI(lambda req: cam_answer(front="faulty", isolate=["CAM_FRONT"]))
    m = E2EMonitor(VLMClient("http://x", "m", client=fake), CFG, "e2ecam_night_full")
    out = m.step(make_ctx())["e2ecam_night_full"]
    assert "Night and low light" in text_of(fake.calls[0]) and out.recovery.isolated_sensors == ["camera:CAM_FRONT"]
