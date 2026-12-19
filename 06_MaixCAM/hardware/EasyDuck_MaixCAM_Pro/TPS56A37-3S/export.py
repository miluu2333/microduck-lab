from interface import *
for i,p in enumerate(pages):
 run('sch','export-image','--format','svg','--out',D/(N[i]+'.svg'),p=p,raw=True);check(i)
run('project','export','--project-uuid','a4b16487bf9f45ee9432eb75375280d4','--out',D/'EasyDuck-3S-7V4.epro2');print('exports complete')
