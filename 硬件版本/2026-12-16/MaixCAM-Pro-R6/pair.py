from fixnc import *
from placepic import place
p='b';place(p,'picB','poseOnly');nc(p,'picB','ncOnly')
pl=book(p,'poseB')
for tag in ('poseOnly','ncOnly'):
 for st in read(tag+'.book.json')['steps']:push(pl,st['action'].split('.',1)[1],**st['payload'])
save('poseB.book.json',pl)
