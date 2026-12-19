import FreeCAD as App, Import, Part, pathlib,sys
p=pathlib.Path(sys.argv[1]);doc=App.newDocument('StepAudit');Import.insert(str(p/'MaixCAM-Pro-official.step'),doc.Name);doc.recompute()
with open(p/'step-audit.txt','w',encoding='utf-8') as f:
 for ob in doc.Objects:
  shape=getattr(ob,'Shape',None)
  bbox=shape.BoundBox if shape and not shape.isNull() else None
  def bb_vector(bbox):return [(round(getattr(bbox,a+'Min'),3),round(getattr(bbox,a+'Max'),3)) for a in 'XYZ']
  print(ob.Name,ob.Label,ob.TypeId,'parent',','.join(x.Name for x in ob.InList),'solids',len(shape.Solids) if bbox else '-',bb_vector(bbox) if bbox else ob.Placement if hasattr(ob,'Placement') else '-',file=f)
