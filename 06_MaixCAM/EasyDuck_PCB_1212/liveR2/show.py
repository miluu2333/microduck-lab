from base import *
def show(fn):
 c=json.load(open(fn+'.json',encoding='utf-8-sig'))['result']['components'];
 for m in c:
  if m['componentType']=='sheet':continue
  print(m.get('designator') or m.get('name') or m['componentType'],m['primitiveId'],m['x'],m['y'],m['rotation'], ' '.join('%s=%s@%s,%s%s'%(p['pinNumber'],p['net'],p['x'],p['y'],'NC' if p['noConnected']else '')for p in m.get('pins',[])))
if __name__=='__main__':show(sys.argv[1])
