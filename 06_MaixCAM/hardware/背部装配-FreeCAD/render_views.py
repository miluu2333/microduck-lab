import bpy, sys, json, struct
from mathutils import Vector
from pathlib import Path
import numpy as np
root=Path(sys.argv[sys.argv.index('--')+1]); folder=root/'preview-mesh'
bpy.ops.wm.read_factory_settings(use_empty=True)
s=bpy.context.scene;s.render.engine='BLENDER_WORKBENCH';s.render.resolution_percentage=100
sh=s.display.shading;sh.type='RENDERED';sh.light='STUDIO';sh.studiolight_rotate_z=0.35;sh.color_type='OBJECT';sh.show_shadows=True;sh.show_cavity=True;sh.cavity_type='BOTH';sh.curvature_ridge_factor=1.20;sh.curvature_valley_factor=1.02;sh.background_type='WORLD';sh.show_object_outline=True;sh.object_outline_color=(0.15,0.19,0.22)
s.world=bpy.data.worlds.new('Backdrop');s.world.color=(0.92,0.94,0.95);s.render.film_transparent=True;s.display.render_aa='16';s.render.image_settings.file_format='PNG';s.render.image_settings.color_mode='RGBA'
for name,file,color,_ in json.loads((folder/'index.json').read_text()):
 raw=(folder/file).read_bytes();nv,nf=struct.unpack_from('<II',raw)
 verts=np.frombuffer(raw,dtype='<f4',count=3*nv,offset=8).copy()
 faces=np.frombuffer(raw,dtype='<i4',count=3*nf,offset=8+12*nv).copy()
 mesh=bpy.data.meshes.new(name);mesh.vertices.add(nv);mesh.vertices.foreach_set('co',verts)
 mesh.loops.add(3*nf);mesh.loops.foreach_set('vertex_index',faces)
 mesh.polygons.add(nf);mesh.polygons.foreach_set('loop_start',np.arange(0,3*nf,3,dtype=np.int32));mesh.update(calc_edges=True)
 obj=bpy.data.objects.new(name,mesh);s.collection.objects.link(obj);obj.color=(*color,1)
cam=bpy.data.cameras.new('AssemblyReview');camera=bpy.data.objects.new('AssemblyReview',cam);s.collection.objects.link(camera);s.camera=camera;cam.type='ORTHO';cam.clip_start=1;cam.clip_end=1000
views=[('01-rear',(-1,0,.02),(-10,0,137),245,950,1170),('02-side',(-.03,1,.015),(-1,0,137),258,1000,1150),('03-detail',(-.80,.60,.24),(-46,0,127),119,1300,1050),('04-assembly',(-.86,.50,.19),(-5,0,137),255,1100,1250)]
for name,axis,focus,scale,w,h in views:
 camera.location=Vector(focus)+Vector(axis).normalized()*450
 camera.rotation_euler=(Vector(focus)-camera.location).to_track_quat('-Z','Y').to_euler()
 cam.ortho_scale=scale*(h/w if h>w else 1);s.render.resolution_x=w;s.render.resolution_y=h;s.render.filepath=str(root/(name+'.png'))
 bpy.ops.render.render(write_still=True)
