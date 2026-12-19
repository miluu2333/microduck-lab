from pathlib import Path
import json, sys, math
import FreeCAD as A, Part, Mesh, Import

root=Path(sys.argv[1]); hw=root.parent / 'EasyDuck_MaixCAM_Pro'
read=lambda p: json.loads(p.read_text(encoding='utf-8-sig'))
eda=read(hw/'PCB-mechanical-only-readback.json')
ref=read(hw/'machining-reference.json')
robotdata=read(root/'robot-parts.json')
servodata=read(root/'hd1910-triangles.json')
vec=A.Vector

doc=A.newDocument('MicroDuckRearAssembly')
doc.Label='MicroDuck 飞特版 · MaixCAM Pro 背部叠装'
presentation={}

def group(internal,label,parent=None):
    result=doc.addObject('App::Part',internal);result.Label=label
    if parent is not None: parent.addObject(result)
    return result

def style(obj,color):
    presentation[obj.Name]=color
    return obj

def component(parent,name,label,shape,color):
    item=doc.addObject('Part::Feature',name); item.Label=label; item.Shape=shape; parent.addObject(item)
    assert not shape.isNull(),label
    return style(item,color)

def note(obj,field,text):
    obj.addProperty('App::PropertyString',field,'Reference');setattr(obj,field,text)

def box(x,y,z,dx,dy,dz): return Part.makeBox(dx,dy,dz,vec(x,y,z))

def mesh_obj(parent,name,label,mesh,color):
    item=doc.addObject('Mesh::Feature',name);item.Label=label;item.Mesh=mesh;parent.addObject(item)
    return style(item,color)

robot=group('Robot','原机 · 飞特 HD1910M 站姿')
note(robot,'GeometrySource','本地 MicroDuck robot_allcollisions.xml 站姿及原始 CAD 网格，HD1910M 采用飞特复刻配套模型')
body=group('Trunk','躯干 · 后壳 · 电池',robot)
head=group('Head','头部 · 摄像头 · 颈部',robot)
left=group('LeftLeg','左腿',robot); right=group('RightLeg','右腿',robot)
servos=group('Servos','飞特 HD1910M × 15',robot)
limbs=set(['yaw2roll','hip_l','upper_leg_left','leg','ankle_left'])
head_bodies=set(['neck','neck_pitch','yaw_roll_motion','jaw_soft'])
body_names={'trunk_base':'躯干底座','left_shell':'左躯干外壳','right_shell':'右躯干外壳','power_support':'电池支架','np_f970':'原机 NP-F970 电池','banana_pcb_locker':'电池上方触点固定架','top_head_shell':'头部上壳','bottom_head_shell':'头部下壳','jaw':'下喙','lens':'头部摄像头 · 镜头','noenoeil':'头部摄像头 · 眼框','m12_lens_holder':'头部摄像头 · M12 支架','speaker':'扬声器','upper_leg_left':'左腿 · 上壳','upper_leg_right':'右腿 · 上壳'}
cream=(0.91,0.86,0.73); brown=(0.88,0.49,0.21); graphite=(0.29,0.34,0.38)
solid_cream={'left_shell','right_shell','top_head_shell','bottom_head_shell','upper_leg_left','upper_leg_right','ankle_left','ankle_right'}
orange={'face_part','jaw','jaw_soft','soft_mouth_top','foot_left','foot_right'}
servo_faces=[]
for elem in servodata:
    idx=elem['indices']; vertices=elem['positions']
    for i in range(0,len(idx),3):servo_faces.append([vertices[idx[i]],vertices[idx[i+1]],vertices[idx[i+2]]])
min_rear=0
servo_count=0
for i,data in enumerate(robotdata):
    bn=data['body']; mn=data['mesh']
    if mn=='xl330':
        transform=data['servo_xform']
        def xf(p): return vec(*(1000*(sum(transform[n][j]*p[j] for j in range(3))+transform[n][3]) for n in range(3)))
        servo_count+=1
        item=mesh_obj(servos,'Servo'+str(servo_count),f'HD1910M · {bn} · {servo_count:02d}',Mesh.Mesh([[xf(p) for p in face] for face in servo_faces]),(0.22,0.26,0.31))
    else:
        parent=(body if bn=='trunk_base' else head if bn in head_bodies else left if bn in limbs else right)
        color=(cream if mn in solid_cream else brown if mn in orange else (0.17,0.18,0.21) if mn in {'np_f970','speaker','noenoeil','lens'} else graphite if min(data['rgba'][:3])<0.55 else (0.57,0.64,0.68))
        item=mesh_obj(parent,f'RobotMesh{i:02d}',body_names.get(mn,mn),Mesh.Mesh(str(root/'robot-parts'/data['file'])),color)
    min_rear=min(min_rear,item.Mesh.BoundBox.XMin)
assert servo_count==15

pack=group('RearPack','背部叠装 · 后视竖屏')
rotation=A.Rotation(vec(0,0,1),vec(0,-1,0),vec(1,0,0),'ZXY')
assert (rotation.multVec(vec(0,0,1))-vec(1,0,0)).Length < 1e-6
pack.Placement=A.Placement(vec(-69,ref['board_size_mm'][1]/2,96),rotation)
note(pack,'Fit','位置按原机背部站姿预览。背部支架与电池拔插行程待定。屏幕外侧为世界 -X。')
main=group('MaixCAM','MaixCAM Pro · Sipeed 60174',pack)
addon=group('Expansion','EasyDuck 扩展板 · 机械布局',pack)
lcd=group('TouchDisplay','MaixCAM Pro · 竖向触屏外形',pack)
spacers=group('Spacers','板间隔柱 · 尺寸暂定',pack)

# Import Sipeed 60174 native STEP in a temporary document and preserve the original part geometry.
src=A.newDocument('SipeedSource');Import.insert(str(root/'MaixCAM-Pro-official.step'),src.Name);src.recompute()
pcb_assembly=src.getObject('PCBModel'); assert pcb_assembly is not None
board_src=next(x for x in src.Objects if x.Label=='Board' and x.TypeId=='Part::Feature').Shape
b=board_src.BoundBox
assert abs(b.XLength-ref['board_size_mm'][0])<0.005 and abs(b.YLength-ref['board_size_mm'][1])<0.005
step_offset=vec(-b.XMin,-b.YMin,-b.ZMin)
def pcbcoords(shape):
    s=shape.copy();s.translate(step_offset);return s
component(main,'MainPCB','60174 · 原始 PCB',pcbcoords(board_src),(0.09,0.38,0.47))
parts_by_color={}
for part in pcb_assembly.Group:
    if part.TypeId!='App::Part' or not part.Label.startswith('gZ8z-'):continue
    match=part.Label.split('-',1)[1]
    shape=pcbcoords(part.Shape)
    if match in {'H2','H3','USB2','FPC5','FPC1','FPC2','FPC4','CARD2'}:
        labels={'H2':'H2 · 2×4 排母','H3':'H3 · 2×6 排母','USB2':'原机 USB-C','FPC5':'FPC5','FPC1':'FPC1','FPC2':'FPC2','FPC4':'FPC4','CARD2':'TF 卡座'}
        color=(0.18,0.20,0.22) if match in {'H2','H3'} else (0.74,0.77,0.79) if match in {'USB2','CARD2'} else (0.66,0.47,0.29)
        component(main,'Maix'+match,labels[match],shape,color)
    else:
        key='Shield' if match in {'CN1','U17'} else 'Fasteners' if match.startswith('N') else 'Chips' if match.startswith('U') else 'Passives'
        parts_by_color.setdefault(key,[]).append(shape)
for key,shapes in parts_by_color.items():
    colors={'Passives':(0.45,0.43,0.35),'Chips':(0.19,0.21,0.23),'Shield':(0.69,0.73,0.78),'Fasteners':(0.70,0.55,0.23)}
    names={'Passives':'PCB 无源器件','Chips':'主控及其他 IC','Shield':'屏蔽壳及连接件','Fasteners':'金属安装件'}
    component(main,'Maix'+key,names[key],Part.makeCompound(shapes),colors[key])
A.closeDocument(src.Name);A.setActiveDocument(doc.Name)
assert doc.getObject('MaixH2') and doc.getObject('MaixH3')

# STEP lacks the display module. The 2.4-inch, 4:3 active rectangle is derived from the Sipeed display specification.
active_u=2.4*25.4*4/5;active_v=2.4*25.4*3/5
lcd_u,lcd_v=54,41
cx,cy=ref['board_size_mm'][0]/2,ref['board_size_mm'][1]/2
lcd_x,lcd_y=cx-lcd_u/2,cy-lcd_v/2
component(lcd,'DisplayBezel','触屏 · 外框包络 54 × 41 mm（暂定）',box(lcd_x,lcd_y,-4.3,lcd_u,lcd_v,2.0),(0.105,0.124,0.145))
component(lcd,'DisplayFace','触屏 · 2.4 英寸有效区',box(cx-active_u/2,cy-active_v/2,-4.46,active_u,active_v,0.16),(0.115,0.206,0.265))
note(lcd,'Envelope','官方规格 2.4 英寸，640×480。外框、厚度及相对 PCB 的偏移为预览建模值。')

# Read the editor's mechanical-only contour and the official hole geometry, at 1:1 scale.
board_bottom=13.3; thickness=1.6
points=[vec(x*.0254,y*.0254,board_bottom) for x,y in eda['outline']['points']]
if (points[-1]-points[0]).Length>1e-5: points.append(points[0])
board=Part.Face(Part.makePolygon(points)).extrude(vec(0,0,thickness))
for hole in ref['holes_mm']:
    board=board.cut(Part.makeCylinder(hole['diameter']/2,thickness+0.20,vec(hole['x'],hole['y'],board_bottom-.1)))
raw_headers={item['designator']:item for item in eda['components']}
for refname,p in raw_headers.items():
    for pad in p['pads']:
        px,py=pad['x']*.0254,pad['y']*.0254
        board=board.cut(Part.makeCylinder(.5,thickness+.20,vec(px,py,board_bottom-.1)))
assert board.isValid() and len(board.Solids)==1
component(addon,'ExtensionPCB','EasyDuck · PCB_1 板框和定位孔',board,(0.13,0.46,0.35))
note(addon,'GeometrySource','在线 EasyDuck PCB_1 机械布局回读，包含原板框、四孔，及 J1/J2/J10 排针。板厚暂用 1.6 mm。')
for refname in ('J1','J2','J10'):
    pdata=raw_headers[refname]; coords=[(pad['x']*.0254,pad['y']*.0254) for pad in pdata['pads']]
    px,py=zip(*coords)
    is_top=refname=='J10'
    zbase=board_bottom+thickness if is_top else board_bottom-2
    base=box(min(px)-1.27,min(py)-1.27,zbase,max(px)-min(px)+2.54,max(py)-min(py)+2.54,2)
    label='上侧 ToF 12 针引出' if is_top else 'MaixCAM 配对排针'
    component(addon,'Header'+refname,refname+' · '+label,base,(0.17,0.19,0.21))
    zpin=board_bottom-.3 if is_top else board_bottom-6.2
    pins=Part.makeCompound([box(px-.32,py-.32,zpin,.64,.64,8.0) for px,py in coords])
    component(addon,'Pins'+refname,refname+' · 金属针',pins,(0.78,0.59,0.26))
for i,hole in enumerate(ref['holes_mm'],1):
    pt=vec(hole['x'],hole['y'],2.0)
    shape=Part.makeCylinder(2.4,board_bottom-pt.z,pt).cut(Part.makeCylinder(1.6,board_bottom-pt.z,pt))
    component(spacers,'Spacer'+str(i),f'隔柱 {i} · Ø4.8 / Ø3.2 mm',shape,(0.63,0.67,0.71))

# Fit check against the original body in its rear installation zone. Out-of-zone head/feet surfaces are excluded.
install_z0=pack.Placement.Base.z; install_z1=install_z0+ref['board_size_mm'][0]
rear_body=min((item.Mesh.BoundBox.XMin for item in body.Group if item.Mesh.BoundBox.ZMax>install_z0 and item.Mesh.BoundBox.ZMin<install_z1),default=0)
stack_front=pack.Placement.Base.x+max(board_bottom+thickness+2,board_bottom-.3+8)
panel_rear=pack.Placement.Base.x-4.46
assert stack_front<rear_body,(stack_front,rear_body)
report={'board_mm':ref['board_size_mm'],'motion_pose':'standing','rear_axis':'-X','screen':'portrait','assembly_origin_mm':list(pack.Placement.Base),'proposed_pcb_thickness_mm':thickness,'extension_base_from_main_board_ref_mm':board_bottom,'clearance_rear_body_to_electronics_x_mm':round(rear_body-stack_front,2),'electronics_depth_mm':round(stack_front-panel_rear,2),'screen_face_to_rearmost_body_mm':round(rear_body-panel_rear,2),'holes':ref['holes_mm'],'header_pair_pad_counts':{r:len(raw_headers[r]['pads']) for r in raw_headers},'servos':servo_count}
(root/'fit-check.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
(root/'view-colors.json').write_text(json.dumps(presentation),encoding='utf-8')
doc.recompute(); doc.saveAs(str(root/'MicroDuck-MaixCAM-Pro-Rear.FCStd'))
print(json.dumps(report,ensure_ascii=False))
