import bpy,math,sys,json
from pathlib import Path
from mathutils import Vector
root=Path(__file__).resolve().parent
bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene
scene.render.engine='CYCLES'
scene.cycles.samples=7
scene.cycles.use_denoising=True
scene.cycles.max_bounces=4
scene.render.resolution_percentage=100
scene.render.image_settings.file_format='PNG'
scene.render.film_transparent=True
scene.view_settings.view_transform='AgX'
scene.view_settings.look='AgX - Medium High Contrast'
scene.world=bpy.data.worlds.new('Softbox')
scene.world.use_nodes=True
scene.world.node_tree.nodes['Background'].inputs[0].default_value=(.76,.84,1,1)
scene.world.node_tree.nodes['Background'].inputs[1].default_value=.68
items=json.loads((root/'03-Visual/parts.json').read_text())
def color(h):
 return tuple(((v/255+.055)/1.055)**2.4 for v in bytes.fromhex(h))+(1.,)
obs=[]
for tag,src,c,g in items:
 if tag=='Carrier':src='02-CAD/02-Carrier.stl'
 if tag=='Face':src='02-CAD/01-Face.stl'
 bpy.ops.wm.stl_import(filepath=str(root/src))
 ob=bpy.context.active_object
 ob.name=tag
 mat=bpy.data.materials.new(tag)
 mat.use_nodes=True
 p=mat.node_tree.nodes['Principled BSDF']
 p.inputs['Base Color'].default_value=color(c)
 p.inputs['Roughness'].default_value=.15 if 'Glass' in tag else .37
 if tag.startswith(('Screw','Cap','Nut')):p.inputs['Metallic'].default_value=.6
 ob.data.materials.append(mat)
 if tag in ('Top','Base','Bill'):
  mod=ob.modifiers.new('edge','BEVEL');mod.width=.16;mod.segments=2;mod.limit_method='ANGLE'
  mod=ob.modifiers.new('normal','WEIGHTED_NORMAL')
 obs.append((ob,g))
def at(obj,target):
 obj.rotation_euler=(Vector(target)-obj.location).to_track_quat('-Z','Y').to_euler()
for pos,pow,size in [((135,-85,180),450000,130),((-80,85,110),300000,100),((170,100,10),120000,105)]:
 bpy.ops.object.light_add(type='AREA',location=pos)
 l=bpy.context.object;l.data.energy=pow;l.data.shape='DISK';l.data.size=size;at(l,(0,0,0))
bpy.ops.object.camera_add()
scene.camera=camera=bpy.context.object
camera.data.type='ORTHO';camera.data.clip_end=2000
def shot(name,w,h,target,delta,scale,offsets,groups):
 for ob,g in obs:
  ob.location.x=offsets[g]
  ob.hide_render=g not in groups
 camera.location=Vector(target)+Vector(delta);at(camera,target)
 camera.data.ortho_scale=scale
 scene.render.resolution_x=w;scene.render.resolution_y=h
 scene.render.filepath=str(root/('03-Visual/'+name+'.png'))
 bpy.ops.render.render(write_still=True)
if 'explode-only' not in sys.argv:shot('hero',1160,830,(-33,6,-3),(320,-185,98),162,[0]*6,range(6))
if 'explode-only' not in sys.argv:shot('front',1050,730,(0,0,-3),(365,0,0),107,[0]*6,range(6))
shot('explode',1640,740,(-14,0,-2),(254,-401,162),304,[-54,6,49,94,75,119],range(6))
if 'explode-only' not in sys.argv:shot('empty',1020,640,(0,0,1),(380,-103,125),102,[0]*6,[1,2])


shot('back',1080,720,(0,0,0),(-340,-95,90),98,[0]*6,[2,3,4,5])
shot('bare',1050,708,(0,0,3.7),(400,0,0),73,[0]*6,[2])
