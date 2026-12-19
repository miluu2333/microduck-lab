from 修订原理图 import *

connect(left,'J6:1','GND','ground','left',45)
connect(left,'J6:2','VBAT_3S','power','left',110)
run('sch','no-connect','--designator','J6','--pin','3,4',doc=left)
save(left)

old = open_read(servo,'servo-before-final-wiring')
for ref, net in zip(('J3','J4','J5','C2'),('+7V4_LEFT','+7V4_RIGHT','+7V4_HEAD','+7V4_LEFT')):
    refpin=f'{ref}:2' if ref.startswith('J') else f'{ref}:1'
    assert old[refpin] == '+6V_SERVO', (refpin,old[refpin])
    run('sch','disconnect','--pin',refpin,doc=servo)
    connect(servo,refpin,net,'power','left',{'J3':185,'J4':45,'J5':45,'C2':45}[ref])

for refpin,net,kind,direction,length in [
    ('U2:1','GND','ground','left',40),
    ('U2:2','+3V3_LOGIC','net_label','left',50),
    ('U2:3','MAG_5V_IN','power','right',32),
    ('C3:1','GND','ground','left',25),
    ('C3:2','MAG_5V_IN','net_label','right',20),
    ('C4:1','GND','ground','left',25),
    ('C4:2','+3V3_LOGIC','net_label','right',55),
]:
    connect(servo,refpin,net,kind,direction,length)
save(servo)
