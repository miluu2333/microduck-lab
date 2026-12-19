from build import *
from zipfile import ZipFile,ZIP_DEFLATED
from lxml import etree as E
ns='http://schemas.microsoft.com/3dmanufacturing/core/2015/02'
model=E.Element('model',nsmap={None:ns},unit='millimeter')
for name,value in [('Title','MicroDuck FT RGB-D Fit v2'),('Designer','Pollen Robotics / 机械行者 Robo / MicroDuck FT head adapter'),('LicenseTerms','CC BY-NC-SA 4.0')]:
 E.SubElement(model,'metadata',name=name).text=value
res=E.SubElement(model,'resources');b=E.SubElement(model,'build')
for i,(n,y) in enumerate([('00-Gauge',25),('01-Face',71),('02-Carrier',125)],1):
 m=tm.load(out/(n+'.stl'));o=E.SubElement(res,'object',id=str(i),type='model',name=n);mesh=E.SubElement(o,'mesh')
 vs=E.SubElement(mesh,'vertices');fs=E.SubElement(mesh,'triangles')
 for p in m.vertices:E.SubElement(vs,'vertex',**dict(zip('xyz',map(str,p))))
 for f in m.faces:E.SubElement(fs,'triangle',**dict(zip(('v1','v2','v3'),map(str,f))))
 E.SubElement(b,'item',objectid=str(i),transform='1 0 0 0 1 0 0 0 1 90 '+str(y)+' 0')
target=out/'FT-Head-v2.3mf'
with ZipFile(target,'w',ZIP_DEFLATED) as z:
 z.writestr('3D/3dmodel.model',E.tostring(model,encoding='UTF-8',xml_declaration=True))
 z.writestr('_rels/.rels','<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
 z.writestr('[Content_Types].xml','<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')
with ZipFile(target) as z:
 assert z.testzip() is None
 root=E.fromstring(z.read('3D/3dmodel.model'))
 for obj in root.findall('.//{*}object'):
  m=tm.Trimesh([[v.get(k) for k in 'xyz'] for v in obj.findall('.//{*}vertex')],[[v.get(k) for k in ('v1','v2','v3')] for v in obj.findall('.//{*}triangle')])
  print(obj.get('name'),m.is_volume,m.bounds.round(2)); assert m.is_volume and abs(m.bounds[0,2])<1e-4
