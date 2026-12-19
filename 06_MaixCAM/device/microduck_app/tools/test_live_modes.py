"""Computer smoke tests for image processing, command lifetimes and the LAN API."""

import json
import os
import socket
import sys
from tempfile import TemporaryDirectory
import time
from pathlib import Path
from urllib.error import HTTPError
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cockpit_app import hotspot
from cockpit_ports import Ports, REMOTE_TTL
import gait_input
from live_modes import LiveModes
from mode_lan import Lan
from pc_modes import Duck
from track_vision import detect_track, red_center, red_offset


def synthetic(offset=0, curve=0, dark=False, blank=False):
    w, h = 160, 120
    img = bytearray()
    for y in range(h):
        center = 80 + offset + int(curve * (1 - y / h))
        for x in range(w):
            lane = not blank and abs(x - center) <= 17
            img.append(23 if lane == dark else 221)
    return img


def test_gait_socket():
    """Read actual UNIX datagrams with a deterministic command clock."""
    with TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "gait.sock")
        clock = [20.0]
        gait = gait_input.GaitInput(path)
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sender:
                with patch.object(gait_input, "time") as timer:
                    timer.monotonic.side_effect = lambda: clock[0]
                    packet = dict(stamp=20.0, twist_until=20.04, vx=0.25, vy=0,
                                  wz=0, head_pitch=0.1)
                    sender.sendto(json.dumps(packet).encode(), path)
                    obs = [0.0] * 61
                    gait.apply_velstand(obs)
                    assert obs[48] == 0.25 and obs[52] == 0.1
                    clock[0] = 20.04
                    gait.apply_velstand(obs)
                    assert obs[48] == 0 and obs[52] == 0.1
                    # A newer relay stamp with the old source deadline is already stale.
                    packet.update(stamp=20.03)
                    sender.sendto(json.dumps(packet).encode(), path)
                    assert gait.sample().is_zero()
                    clock[0] = 20.16
                    assert gait.sample_command().pose.head == (0.0,) * 4
                    # Rolling back the app preserves the local stream timeout.
                    packet.pop("twist_until")
                    packet.update(stamp=20.15)
                    sender.sendto(json.dumps(packet).encode(), path)
                    assert gait.sample().vx == 0.25
                    clock[0] = 20.28
                    assert gait.sample().is_zero()
        finally:
            gait.close()
    print("UNIX gait socket: source deadline, head pose and legacy fallback passed.")


def test_relay_integration():
    """Exercise the real APP sender, including missing receiver and reconnection."""
    with TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "gait.sock")
        with patch.dict(os.environ, {"MICRODUCK_COMMAND_SOCKET": path}):
            runtime = LiveModes()
        try:
            runtime.lan = Lan(runtime, "smoke-test", ("127.0.0.1", 0))
            session = runtime.select("remote")
            assert runtime.state()["command_link"] == "unavailable"
            stamp = time.monotonic()
            assert runtime.ports.remote(session, 1, stamp, 1, 0, True)
            with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as receiver:
                receiver.bind(path)
                receiver.settimeout(1)
                packet = json.loads(receiver.recv(1024))
                assert packet["session"] == session and packet["vx"] == 0.25
                assert packet["twist_until"] == stamp + REMOTE_TTL
                assert runtime.state()["command_link"] == "enqueued"
            Path(path).unlink()
            until = time.monotonic() + 1
            while runtime.state()["command_link"] != "unavailable":
                assert time.monotonic() < until
                time.sleep(0.01)
        finally:
            runtime.close()
    print("APP gait relay: deadline forwarding and disconnected socket status passed.")


def run():
    w, h = 160, 120
    straight = detect_track(synthetic(), w, h)
    assert abs(straight.error_px) < 1
    for offset in [-20, 20]:
        sample = detect_track(synthetic(offset), w, h)
        assert abs(sample.error_px - offset) < 1
    curved = detect_track(synthetic(curve=55), w, h)
    assert curved.error_px > 15
    assert detect_track(synthetic(-10, dark=True), w, h, dark=True).error_px < 0
    assert detect_track(synthetic(blank=True), w, h) is None
    assert red_offset(bytes(3 * w * h), w, h) is None
    rgb = bytearray(3 * w * h)
    for y in range(35, 55):
        for x in range(100, 125):
            rgb[3 * (y * w + x)] = 255
    assert red_offset(rgb, w, h) > 0

    clock = [20.0]
    ports = Ports(lambda: clock[0])
    session = ports.select("track")
    ports.track(session, 1, clock[0], True, curved.error_px, w)
    assert ports.sample().vx > 0 and ports.sample().wz < 0
    ports.track(session, 2, clock[0], False, 0, w)
    assert ports.sample().is_zero()
    voice = ports.select("voice")
    assert not ports.track(session, 3, clock[0], True, 20, w)
    assert ports.voice(voice, 1, clock[0], "左转") and ports.sample().wz > 0
    clock[0] += 0.51
    assert ports.sample().is_zero()

    # Tracking must never result in any locomotion command.
    gimbal = ports.select("vision")
    assert ports.vision(gimbal, 1, clock[0], True, 0.4, 0.35)
    target = ports.sample_command()
    assert target.twist.is_zero() and target.pose.head[1] > 0 > target.pose.head[2]
    clock[0] += 0.1
    assert ports.vision(gimbal, 2, clock[0], True, 0, 0)
    assert ports.sample_command().pose == target.pose
    clock[0] += 0.1
    assert ports.vision(gimbal, 3, clock[0], False, 0, 0)
    assert ports.sample_command().twist.is_zero()
    clock[0] += 2
    assert ports.sample_command().pose.head == (0.0,) * 4
    assert not ports.vision(gimbal, 4, clock[0] - 0.5, True, -0.4, -0.35)
    assert ports.vision(gimbal, 5, clock[0], True, -0.4, -0.35)
    assert ports.sample_command().pose.head[1] < 0 < ports.sample_command().pose.head[2]
    for i in range(20):
        clock[0] += 0.08
        assert ports.vision(gimbal, i + 6, clock[0], True, -0.95, -0.85)
    assert ports.sample_command().pose.head[1:3] == (-0.28, 0.42)
    ports.select("remote")
    assert ports.sample_command().pose.head == (0.0,) * 4
    x, y = red_center(rgb, w, h)
    assert x > 0 and y < 0

    with patch.dict(os.environ, {"MICRODUCK_COMMAND_SOCKET": ""}):
        runtime = LiveModes()
    runtime.token = ""
    lan = Lan(runtime, "smoke-test", ("127.0.0.1", 0))
    board = Duck("127.0.0.1", "smoke-test")
    board.base = "http://127.0.0.1:" + str(lan.server.server_port)
    try:
        session = runtime.select("remote")
        command = dict(session=session, seq=1, held=True, forward=0.9, turn=0.2)
        assert json.loads(board.request("/remote", command)[0])["ok"]
        assert board.state()["vx"] > 0
        try:
            board.request("/remote", command)
        except HTTPError as error:
            assert error.code == 409
        else:
            raise AssertionError("duplicate accepted")
        command.update(seq=2, held=False)
        board.request("/remote", command)
        assert board.state()["vx"] == 0
        board.token = "wrong"
        try:
            board.state()
        except HTTPError as error:
            assert error.code == 401
        else:
            raise AssertionError("no authentication")
        board.token = "smoke-test"
        assert board.state()["command_link"] == "unconfigured"

        sent = board.state()["board_time"] - 0.08
        mobile = dict(
            session=session, seq=3, held=True, forward=0.9, turn=0.2,
            client="test-mobile-one", board_time=sent,
        )
        reply = json.loads(board.request("/remote", mobile)[0])
        assert reply["ok"] and reply["command_link"] == "unconfigured"
        assert runtime.ports.deadline == runtime.mobile_deadline == sent + REMOTE_TTL
        try:
            board.request("/remote", {**mobile, "seq": 4, "client": "test-mobile-two"})
        except HTTPError as error:
            assert error.code == 409
        else:
            raise AssertionError("another phone took control during a hold")
        board.request("/remote", {**mobile, "seq": 4, "held": False})
        assert board.state()["vx"] == 0
        try:
            board.request("/remote", {**mobile, "seq": 5, "board_time": sent - 1})
        except HTTPError as error:
            assert error.code == 409
        else:
            raise AssertionError("accepted an out-of-date mobile packet")
        board.request("/remote/stop", {"session": session})
        assert board.state()["remote_locked"] and board.state()["session"] != session

        # Feed a synthetic capture ticket to exercise frame and intent over HTTP.
        runtime.close_event.set()
        runtime.cam_worker.join()
        session = runtime.select("vla")
        runtime.latest.append((session, 5, time.monotonic(), b"frame-5"))
        data, headers = board.request("/frame.jpg")
        assert data == b"frame-5" and int(headers["X-Duck-Frame"]) == 5
        board.request(
            "/intent",
            dict(session=session, frame=5, seq=1, vx=0.23, wz=-0.45, ttl_ms=1000),
        )
        assert board.state()["wz"] < 0
        runtime.latest.append((session, 6, time.monotonic() - 2, b"old-frame"))
        try:
            board.request(
                "/intent",
                dict(session=session, frame=6, seq=2, vx=0.23, wz=-0.45, ttl_ms=1000),
            )
        except HTTPError as error:
            assert error.code == 409 and board.state()["vx"] == 0
        else:
            raise AssertionError("accepted old camera frame")
    finally:
        lan.close()
        runtime.close()
    for i, mode in enumerate(("remote", "vla", "vision", "voice", "track")):
        assert hotspot("home", 39 + (i % 2) * 170, 260 + (i // 2) * 83) == mode
    print(
        "Track geometry, loss handling, voice, joystick and VLA HTTP smoke tests passed."
    )


if __name__ == "__main__":
    run()
    if os.name == "posix":
        test_gait_socket()
        test_relay_integration()
