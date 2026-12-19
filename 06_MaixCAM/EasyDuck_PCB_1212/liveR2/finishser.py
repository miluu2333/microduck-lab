from r4tools import *
p=pinrows('R4/serprobe');assert 'C21' in p and 'C31' not in p
st=[delete(['60de8df779790eec']),wire('TTL_IO',450,675,515,675,515,685,530,685),wire('TTL_IO',450,685,465,685,465,675),wire('TTL_IO',495,685,495,675),wire('RIGHT_2S',725,410,660,410),wire('GND',765,410,780,410),add4('C46550404','C31',980,410),wire('HEAD_2S',960,410,910,410),wire('GND',1000,410,1040,410)]
if __name__=='__main__':
 go('serfinish',ser,st);m=check('serread',ser);print(m);assert all(m[k]=='TTL_IO'for k in ['U1.2','U1.3','R17.1','R7.1']);assert m['C21.1']==m['U2.2']=='RIGHT_2S' and m['C31.1']==m['U3.2']=='HEAD_2S';save(ser,'serdone');switch(dist);snapshot('dbefore',dist);show4('dbefore',['Q1','U7','J6','F1','J15'])
