from r4tools import *
st=[];expect={}
def w(net,pts,keys):
 st.append(wire(net,*pts));expect.update({k:net for k in keys.split()})
w('GND',[150,690,90,690],'J6.1');w('VBAT_2S',[150,680,90,680],'J6.2');w('GND',[435,715,435,750,380,750],'U4.1');w('PWR_SW',[445,715,445,775,525,775],'U4.2');w('VBAT_2S',[655,685,580,685],'R8.1');w('PWR_GATE',[695,685,770,685],'R8.2');w('PWR_SW',[885,685,820,685],'R9.1');w('PWR_GATE',[925,685,1010,685],'R9.2')
for j,y in enumerate([540,410,280,150]):
 q='Q'+str(j+1);f='F'+str(j+1);p='J'+str(15+j);name=['LEFT','RIGHT','HEAD','AUX'][j];out=name+'_2S';dn='SW_'+name if j<3 else out
 w('PWR_GATE',[270,y,190,y],q+'.4')
 w('VBAT_2S',[300,y-20,300,y-45,320,y-45,320,y-20],q+'.1 '+q+'.3');w('VBAT_2S',[310,y-20,310,y-45],q+'.2');w('VBAT_2S',[300,y-45,210,y-45],'')
 w(dn,[300,y+20,300,y+45,330,y+45,330,y+20],q+'.5 '+q+'.8');w(dn,[310,y+20,310,y+45],q+'.6');w(dn,[320,y+20,320,y+45],q+'.7')
 if j<3:
  w(dn,[330,y+45,470,y+45,470,y,590,y],f+'.1');w(out,[630,y,770,y,770,y+10,930,y+10],f+'.2 '+p+'.1');w('GND',[930,y-10,845,y-10],p+'.2')
 else:w(dn,[330,y+45,505,y+45],'')
def validate():
 m=check('disread',dist);err=[(k,v,m.get(k))for k,v in expect.items()if m.get(k)!=v];print('mismatch',err);assert not err;save(dist,'dis');print('verified pins',len(expect))
if __name__=='__main__':
 active(dist);assert not read('dbefore')['wires'];print('steps',len(st));go('powerbus',dist,st);validate()
