from bench import *
for form in ['walk','roll']:
    b=plant.make_plant('ft',form)
    print(form, b.names)
    for v in [.21,.1,.23,.16,.055]:
        b.reset()
        m,path,e,a=run(b,lambda s:(v,0,0,-.24),cap=2.3)
        print(form, v, 'end x %.3f drift %.2f max %.2f'%(path[-1,1],e[-1],m['max_mm']))
        if v in (.1,.21):
            for k in range(4,len(a),5):
                print('%4.2f x%6.1f y%6.1f yaw%6.1f vx%5.2f'%(path[k*4+4,0],path[k*4+4,1]*1e3,-e[k*4+4],a[k,4]*57.296,a[k,5]))
    b.close()
