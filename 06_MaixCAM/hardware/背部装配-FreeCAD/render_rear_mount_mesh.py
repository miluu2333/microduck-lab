from pathlib import Path
import sys, json, struct
import FreeCAD as App
root=Path(sys.argv[1]); doc=App.openDocument(str(root/'MicroDuck-MaixCAM-Pro-Rear-Mount.FCStd'))
colors=json.loads((root/'rear-mount-colors.json').read_text())
export=root/'rear-mount-preview-mesh';export.mkdir(exist_ok=True)
meta=[]
for name,color in colors.items():
 obj=doc.getObject(name)
 local_to_world=obj.getGlobalPlacement().multiply(obj.Placement.inverse())
 if obj.TypeId=='Mesh::Feature':
    pts,faces=obj.Mesh.Topology
 else:
    pts,faces=obj.Shape.tessellate(.27)
 if not faces: continue
 file=name+'.tri'
 with open(export/file,'wb') as out:
  out.write(struct.pack('<II',len(pts),len(faces)))
  for v in pts: out.write(struct.pack('<3f',*local_to_world.multVec(v)))
  for f in faces: out.write(struct.pack('<3I',*f))
 meta.append((name,file,color,len(faces)))
(export/'index.json').write_text(json.dumps(meta))
print(len(meta),sum(it[3] for it in meta))

