from r4tools import *
f=read('ser0');w=[v for v in f['wires'] if v['net'].startswith('+7V4')];assert len(w)==4;st=[delete([v['primitiveId'] for v in w])];
for m in w:st.append(wire(m['net'][5:]+'_2S',*[round(m[k])for k in ['x0','y0','x1','y1']]))
st.extend([add4('C46550404','C21',745,410),add4('C46550404','C31',980,410)])
print(st[:5]);go('seredit',ser,st);snapshot('ser1',ser);show4('ser1',['U9','U2','U3','C21','C31','C2'])
