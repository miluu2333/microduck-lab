"""Recognize one local keyword, then release the microphone by exiting."""
import json
import os
from pathlib import Path
import sys
import time

WORDS = ('前进', '左转', '右转', '停止')
PINYIN = ('qian2 jin4', 'zuo3 zhuan3', 'you4 zhuan3', 'ting2 zhi3')
MODEL = Path('/root/models/am_3332_192_int8.mud')


def recognize():
    if not MODEL.is_file():
        return {'status': 'model'}
    from maix import nn
    speech = nn.Speech(str(MODEL))
    speech.init(nn.SpeechDevice.DEVICE_MIC)
    result = {}

    def detected(scores, count):
        if result or count != len(WORDS):
            return
        best = sorted(range(count), key=lambda i: scores[i], reverse=True)
        if scores[best[0]] >= .75 and scores[best[0]] - scores[best[1]] >= .15:
            result.update(status='ok', word=WORDS[best[0]], stamp=time.monotonic())

    speech.kws(list(PINYIN), [.1] * len(WORDS), detected, True)
    end = time.monotonic() + 5
    while not result and time.monotonic() < end:
        if speech.run(1) < 1:
            break
    return result or {'status': 'quiet'}


if __name__ == '__main__':
    # Native SDK logs go to stderr; the UI reads one small JSON record.
    with os.fdopen(os.dup(sys.stdout.fileno()), 'w', encoding='utf8') as reply:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        try:
            result = recognize()
        except Exception as exc:
            print(repr(exc), file=sys.stderr)
            result = {'status': 'device'}
        print(json.dumps(result), file=reply)
