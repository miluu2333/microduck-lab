"""PC USB/Bluetooth gamepad bridge and synchronous VLA policy adapter."""

import argparse
from importlib import import_module
import json
from os import environ
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class Duck:
    def __init__(self, board, token):
        self.base = f"http://{board}:8765"
        self.token = token

    def request(self, path, data=None):
        headers = {"Authorization": "Bearer " + self.token}
        payload = None
        if data is not None:
            payload = json.dumps(data, allow_nan=False).encode("ascii")
            headers["Content-Type"] = "application/json"
        with urlopen(
            Request(self.base + path, data=payload, headers=headers), timeout=0.8
        ) as reply:
            return reply.read(), reply.headers

    def state(self):
        return json.loads(self.request("/state")[0])


def gamepad(client, drive_axis, steer_axis, enable_button):
    import pygame

    pygame.display.init()
    pygame.joystick.init()
    if pygame.joystick.get_count() < 1:
        raise SystemExit("Connect a USB or Bluetooth gamepad first.")
    pad = pygame.joystick.Joystick(0)
    pad.init()
    session = None
    seq = 0
    try:
        while True:
            pygame.event.pump()
            if pygame.joystick.get_count() == 0:
                break
            if session is None:
                try:
                    state = client.state()
                except HTTPError as error:
                    if error.code == 401:
                        raise SystemExit("The board rejected the LAN token.") from error
                    time.sleep(0.2)
                    continue
                except (URLError, TimeoutError):
                    time.sleep(0.2)
                    continue
                if state["mode"] != "remote":
                    time.sleep(0.2)
                    continue
                session = state["session"]
                seq = max(seq, state["last_seq"])
            seq += 1
            forward, turn = -pad.get_axis(drive_axis), -pad.get_axis(steer_axis)
            try:
                client.request(
                    "/remote",
                    {
                        "session": session,
                        "seq": seq,
                        "forward": max(0, forward) if abs(forward) > 0.1 else 0,
                        "turn": turn * 0.6 if abs(turn) > 0.1 else 0,
                        "held": bool(pad.get_button(enable_button)),
                    },
                )
            except (URLError, TimeoutError):
                session = None
            time.sleep(0.05)
    finally:
        if session is not None:
            try:
                client.request(
                    "/remote",
                    {
                        "session": session,
                        "seq": seq + 1,
                        "forward": 0,
                        "turn": 0,
                        "held": False,
                    },
                )
            except (URLError, TimeoutError):
                pass
        pygame.quit()


def vla(client, infer, instruction):
    previous = None
    seq = 0
    session = None
    while True:
        try:
            frame, headers = client.request("/frame.jpg")
        except (URLError, TimeoutError):
            time.sleep(0.2)
            continue
        ticket = (int(headers["X-Duck-Session"]), int(headers["X-Duck-Frame"]))
        if ticket == previous:
            time.sleep(0.06)
            continue
        if ticket[0] != session:
            try:
                state = client.state()
            except (URLError, TimeoutError):
                continue
            if state["mode"] != "vla" or state["session"] != ticket[0]:
                continue
            session = ticket[0]
            seq = max(seq, state["last_seq"])
        previous = ticket
        vx, wz = infer(frame, instruction)
        seq += 1
        try:
            client.request(
                "/intent",
                {
                    "session": ticket[0],
                    "frame": ticket[1],
                    "seq": seq,
                    "vx": float(vx),
                    "wz": float(wz),
                    "ttl_ms": 1000,
                },
            )
        except HTTPError as error:
            if error.code != 409:
                raise
        except (URLError, TimeoutError):
            time.sleep(0.2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("board", help="Board Wi-Fi IPv4 address")
    sub = parser.add_subparsers(dest="mode", required=True)
    remote = sub.add_parser("remote")
    remote.add_argument("--drive-axis", type=int, default=1)
    remote.add_argument("--steer-axis", type=int, default=0)
    remote.add_argument("--enable-button", type=int, default=4)
    policy = sub.add_parser("vla")
    policy.add_argument(
        "adapter", help="module:function taking JPEG bytes and instruction"
    )
    policy.add_argument("instruction")
    args = parser.parse_args()
    token = environ.get("MICRODUCK_LAN_TOKEN")
    if not token:
        parser.error("Set MICRODUCK_LAN_TOKEN to match the board settings.")
    client = Duck(args.board, token)
    if args.mode == "remote":
        gamepad(client, args.drive_axis, args.steer_axis, args.enable_button)
    else:
        mod, func = args.adapter.split(":", 1)
        vla(client, getattr(import_module(mod), func), args.instruction)


if __name__ == "__main__":
    main()
