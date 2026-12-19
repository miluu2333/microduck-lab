from cu5 import *
pal={g:'#1d544f',R:'#ff8541',pa:'#c36cf3',pb:'#eb6bae',l:'#3093e7',r:'#1bb5be',aux:'#acd569',s5:'#efc14e',v:'#f05654',ma:'#f395ba',fan:'#6ae1be','SW_LEFT':'#b32464','SW_RIGHT':'#b32464','DATA':'#cbe950','SERVO_TX':'#cbe950','TOF_SPI4_SCK':'#e9e96f','TOF_SPI4_MOSI':'#f884cb','TOF_SPI4_MISO':'#90acf8','TOF_SPI4_CS':'#f7b44b','':'#636675'}
def plot(b,la,tag,preview=None,grd=True,ext=None):
 import matplotlib
 matplotlib.use('Agg')
 from shapely.plotting import patch_from_polygon
 import matplotlib.pyplot as plt
 from matplotlib.collections import PatchCollection
 fig,ax=plt.subplots(figsize=(12.8,9.7),dpi=100,facecolor='#0a1926')
 def add(z,fc,ec='none',lw=0):
  grid.append(patch_from_polygon(sh.orient_polygons(z),fc=fc,ec=ec,lw=lw))
 grid=[]
 add(board,'#122335','#c1d3cf',.8)
 order=['poured','spoke','fill','line','td','pad','via']
 for o in sorted(b.obs,key=lambda x:order.index(x['ty'])if x['ty']in order else 0):
  if o['l']not in [la,12]:continue
  t,n=o['ty'],o['n'];hz=o['geom']
  add(hz.simplify(.012),pal.get(n,'#e0ecd9'),'#adcebd' if t in ('pad','via')else 'none',.42)
 for z in holes+list(drills.values())+[P(o['d'][0]).buffer(o['d'][2]/2)for o in b.obs if o['ty']=='via']:add(z,'#06131c')
 if preview:
  for x,y in preview: add(P(x,y).buffer(.31),'#99ff91','#ffffff',.65)
 ax.add_collection(PatchCollection(grid,match_original=True))
 ax.set_aspect('equal');ax.set_facecolor('#0a1926')
 if grd:
  ax.set_xticks(range(0,63,2));ax.set_yticks(range(0,47,2));ax.grid(True,alpha=.18,linestyle=':');ax.tick_params(colors='#a7bebe')
 else:ax.axis('off')
 ax.set_xlim(-.5,63.2);ax.set_ylim(-.7,46.9)
 if ext:ax.set_xlim(ext[0],ext[2]);ax.set_ylim(ext[1],ext[3])
 fig.tight_layout(pad=.15);fig.savefig(f'{tag}-L{la}.png',facecolor=fig.get_facecolor());plt.close(fig)
if __name__=='__main__':
 b=normalize(sys.argv[1])
 for ll in (list(map(int,sys.argv[2:]))or layers):plot(b,ll,sys.argv[1])

