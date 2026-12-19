from 修订原理图 import *
servo_target = {
    'J3:2':'+7V4_LEFT','J4:2':'+7V4_RIGHT','J5:2':'+7V4_HEAD',
    'C2:1':'+7V4_LEFT','C2:2':'GND',
    'U2:1':'GND','U2:2':'+3V3_LOGIC','U2:3':'MAG_5V_IN',
    'C3:1':'GND','C3:2':'MAG_5V_IN','C4:1':'GND','C4:2':'+3V3_LOGIC',
}
actual=open_read(servo,'servo-recovery')
print('servo remaining',[(pin,net,actual.get(pin)) for pin,net in servo_target.items() if net!=actual.get(pin)],flush=True)
for pin,net in servo_target.items():
    if actual.get(pin)==net:
        continue
    assert not actual.get(pin), (pin,actual.get(pin))
    direction = 'left' if pin in {'C2:1','C3:1','C4:1'} else 'right'
    kind = 'ground' if net=='GND' else 'net_label'
    connect(servo,pin,net,kind,direction,30)
save(servo)
checks={
    'SERVO':(servo,servo_target),
    'LEFT':(left,{'J6:1':'GND','J6:2':'VBAT_3S','F1:1':'VBAT_3S','J15:1':'+7V4_LEFT','J15:2':'GND'}),
    'RIGHT':(right,{'F2:1':'VBAT_3S','J16:1':'+7V4_RIGHT','J16:2':'GND'}),
    'HEAD':(head,{'F3:1':'VBAT_3S','J17:1':'+7V4_HEAD','J17:2':'GND'}),
}
for key,(pg,expected) in checks.items():
    print(run('doc','reload',pg),flush=True)
    current=open_read(pg,'after-'+key)
    assert all(current.get(pin)==net for pin,net in expected.items()), (key,current)
    print('verified',key,len(expected),flush=True)
