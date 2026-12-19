import json
import os
import subprocess
from pathlib import Path

folder = Path(__file__).resolve().parent
exe = Path.home()/'.local/bin/easyeda.exe'
window = '1b75b392-6326-4913-94a0-90782d91331b'
left, right, head, servo = '16beb76fd48a74ce','4700b65b0f49c798','a36eb9afa6a79e0a','31f5d04248f75875'
lib = '0819f05c4eef4c71ace90d822a990e87'

def run(*args, doc=None, label=None):
    command = [str(exe), *map(str,args), '--window',window]
    if doc:
        command.extend(['--doc',doc])
    completed = subprocess.run(command,capture_output=True,encoding='utf-8',errors='replace',timeout=90)
    if completed.returncode:
        raise RuntimeError(' '.join(command[1:])+ '\n'+completed.stderr+'\n'+completed.stdout)
    if label:
        (folder/f'{label}.json').write_text(completed.stdout,encoding='utf-8')
    try:
        response=json.loads(completed.stdout)
    except ValueError:
        return completed.stdout
    assert response.get('ok',True), response
    return response.get('result',response)

def place(page, ref, device, x, y):
    result=run('sch','place','--lib',lib,'--uuid',device,'--designator',ref,'--x',x,'--y',y,doc=page)
    assert result['component']['designator']==ref, result
    return result

def connect(page, refpin, net, kind, direction, offset):
    return run('sch','connect','--pin',refpin,'--net',net,'--kind',kind,'--direction',direction,'--offset',offset,doc=page)

def open_read(page, name):
    run('doc','open',page)
    data=run('sch','read',label=name)
    result={str(c['designator'])+':'+q['number']:q['net'] for c in data['components'] if c.get('designator') for q in c['pins']}
    return result

def save(page):
    run('sch','save',doc=page)

if __name__ == '__main__':
    place(left,'J6','4f157162dfd948088abecf15d05d4f0c',265,675)
    save(left)
    run('sch','list','--include-pins','--include-bbox',doc=left,label='battery-new-geometry')
    connect(head,'J17:1','+7V4_HEAD','power','left',45)
    connect(head,'J17:2','GND','ground','left',20)
    save(head)
    assert open_read(head,'head-output-repair').get('J17:1') == '+7V4_HEAD'
    place(servo,'U2','691bbfbb24ca43e9a52043411440b6d0',295,260)
    place(servo,'C3','f4744ff7405a46a48e360c2c6fadeca3',155,260)
    place(servo,'C4','f4744ff7405a46a48e360c2c6fadeca3',435,260)
    save(servo)
    run('sch','list','--include-pins','--include-bbox',doc=servo,label='ldo-new-geometry')
