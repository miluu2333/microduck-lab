"""Check that a real board consumes LAN intents and times out stale commands."""
import argparse
import http.client
import json
import math
import os
import time


def check(host, port, token, intents=('turn_left', 'turn_right', 'stop')):
    assert tuple(intents) == ('turn_left', 'turn_right', 'stop')
    def request(method, path, body=None, expected=200):
        connection = http.client.HTTPConnection(host, port, timeout=2)
        try:
            connection.request(method, path, body, {'X-Bench-Token': token})
            response = connection.getresponse()
            result = json.loads(response.read())
            assert response.status == expected, (response.status, expected, result)
            return result
        finally:
            connection.close()

    def post(seq, intent, status=202):
        return request('POST', '/intent', json.dumps({'seq': seq, 'intent': intent}), status)

    def wait_state(seq, live, yaw):
        end = time.monotonic() + 2
        latest = {}
        while time.monotonic() < end:
            latest = request('GET', '/state')
            if (latest.get('seq'), latest.get('fresh'), latest.get('yaw_used')) == (seq, live, yaw):
                assert len(latest['actions']) == len(latest['goal_counts']) == 14
                assert all(math.isfinite(a) for a in latest['actions'])
                assert all(1800 <= q <= 2296 for q in latest['goal_counts'])
                return latest
            time.sleep(.015)
        raise AssertionError(f'seq={seq}, live={live}, yaw={yaw}: {latest}')

    post(1, intents[0])
    left = wait_state(1, True, .3)
    post(1, 'turn_right', 409)
    post(2, intents[1])
    right = wait_state(2, True, -.3)
    assert max(abs(a - b) for a, b in zip(left['actions'], right['actions'])) > .001
    assert left['goal_counts'] != right['goal_counts']
    expired = wait_state(2, False, 0.0)
    assert left['command_age_ms'] < 300 and right['command_age_ms'] < 300
    assert expired['command_age_ms'] >= 300
    post(3, 'invalid', 400)
    post(3, intents[2])
    stopped = wait_state(3, True, 0.0)
    print(json.dumps({'event': 'pc_intent_consumed', 'yaws': [left['yaw_used'], right['yaw_used'],
                      expired['yaw_used'], stopped['yaw_used']], 'targets_changed': True,
                      'duplicate_rejected': True, 'invalid_rejected': True,
                      'expired_sample_command_age_ms': round(expired['command_age_ms'], 2),
                      'phase': stopped['phase'], 'hz': stopped['hz']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('host')
    parser.add_argument('port', type=int)
    args = parser.parse_args()
    check(args.host, args.port, os.environ['MICRODUCK_BENCH_TOKEN'])
