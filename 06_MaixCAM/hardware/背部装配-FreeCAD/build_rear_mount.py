from pathlib import Path
import FreeCAD as App, Part, Mesh, math, json, sys

root = Path(sys.argv[1])
read = lambda path: json.loads(path.read_text(encoding='utf-8-sig'))
doc = App.openDocument(str(root/'MicroDuck-MaixCAM-Pro-Rear.FCStd'))
doc.Label = 'MicroDuck · MaixCAM Pro 背部安装与散热'
V = App.Vector
colors = read(root/'view-colors.json')
colors.pop('RobotMesh05', None)


def box(x, y, z, depth, width, height):
    return Part.makeBox(depth, width, height, V(x, y, z))


def part(container, name, label, shape, color):
    obj = doc.addObject('Part::Feature', name)
    obj.Label = label
    obj.Shape = shape
    container.addObject(obj)
    colors[obj.Name] = color
    return obj


def ax_hole(diameter, begin, end, y, z):
    return Part.makeCylinder(diameter/2, end-begin, V(begin,y,z), V(1,0,0))


def group(container, name, label):
    obj = doc.addObject('App::Part', name)
    obj.Label = label
    container.addObject(obj)
    return obj


def note(obj, name, value):
    obj.addProperty('App::PropertyString', name, 'Design'); setattr(obj, name, value)


def solid_from_mesh(path):
    mesh = Mesh.Mesh(str(path))
    shape = Part.Shape()
    shape.makeShapeFromMesh(mesh.Topology,.02)
    solid = Part.makeSolid(shape.Shells[0])
    assert solid.isValid() and solid.Volume > 0
    return solid

pack = doc.RearPack
placement = pack.Placement
placement.Base = placement.Base + V(-12,0,0)
pack.Placement = placement
board_ref = read(root.parent/'EasyDuck_MaixCAM_Pro'/'machining-reference.json')
board_data = read(root.parent/'EasyDuck_MaixCAM_Pro'/'PCB-rear-layout-verified.json')
xy_world = lambda u,v: (placement.Base.y-v, placement.Base.z+u)
axial_end = placement.Base.x + 14.9
bracket = group(doc.Trunk,'RearMount','电池托架 · 背部 PCB 安装')
support_path = root/'robot-parts'/'010-power_support.stl'
battery_path = root/'robot-parts'/'012-np_f970.stl'
support = solid_from_mesh(support_path)
battery = solid_from_mesh(battery_path)
arm_set=[]
mounting_set=[]
for side in (-1,1):
    # Anchor in the side flange at Z=106…115 below the original rear shell. The forward
    # arm surface remains outside the battery body and its straight insertion envelope.
    Y=lambda lo,hi: (lo if side>0 else -hi,hi-lo)
    edge, width = Y(19.75,27.3)
    flange = box(-60.5,edge,106,33.35,width,9)
    inside, rail_width = Y(22.65,27.3)
    rail = box(-63.5,inside,95,4.5,rail_width,64.8)
    arm_set += [flange, rail]
    for hx,hy in [(h['x'],h['y']) for h in board_ref['holes_mm']]:
        wy,wz = xy_world(hx,hy)
        if wy*side <= 0: continue
        lo,boss_width=Y(17.15,27.3)
        boss = box(axial_end,lo,wz-3.4,-59.0-axial_end,boss_width,6.8)
        mounting_set.append((wy,wz,boss))

arms = arm_set[0].multiFuse(arm_set[1:]+[q[2] for q in mounting_set]).removeSplitter()
assert arms.isValid()
attached = support.fuse(arms).removeSplitter()
assert attached.isValid() and len(attached.Solids)==1, len(attached.Solids)
for wy,wz,_ in mounting_set:
    attached = attached.cut(ax_hole(3.2,axial_end-.3,-58.5,wy,wz))
assert attached.isValid() and len(attached.Solids)==1
added = attached.cut(support)
assembly_support = part(bracket,'ModifiedPowerSupport','黑色电池托架 · 4 × Ø3.2 mm PCB 孔',attached,(.20,.24,.28))
note(assembly_support,'HolePattern','56.478 × 41.074 mm, 4 × Ø3.2; axis X')
note(assembly_support,'Geometry','One-piece modified printable battery carrier; original battery shape and mating interface retained')
removed = doc.getObject('RobotMesh05')
doc.removeObject(removed.Name)

fan_group=group(bracket,'FanGroup','摄像头侧 · 5 V 轴流风扇')
fan_y0, fan_z0=xy_world(17.5,35.55)
fan_yc=fan_y0+12.5; fan_zc=fan_z0+12.5
rear_face=axial_end+4
front_face=rear_face+7
fan_body=box(rear_face,fan_y0,fan_z0,7,25,25).cut(ax_hole(22,rear_face-.1,front_face+.1,fan_yc,fan_zc))
for y in (fan_yc-10,fan_yc+10):
    for z in (fan_zc-10,fan_zc+10): fan_body=fan_body.cut(ax_hole(2.3,rear_face-.1,front_face+.1,y,z))
fan_obj=part(fan_group,'FanEnvelope','5 V 风扇占位 · 25 × 25 × 7 mm',fan_body,(.17,.57,.59))
note(fan_obj,'Airflow','+X toward the camera-facing side; nominal 20 × 20 mm mounting pattern')
rotor=Part.makeCylinder(4.5,2,V(rear_face+2.3,fan_yc,fan_zc),V(1,0,0))
blades=[]
for i in range(7):
    a=i*2*math.pi/7
    vs=[]
    for rad,angle in [(3.3,a-.10),(9.8,a+.27),(10.5,a-.08),(4.6,a-.34)]:
        vs.append(V(rear_face+3,fan_yc+rad*math.cos(angle),fan_zc+rad*math.sin(angle)))
    blades.append(Part.Face(Part.makePolygon(vs+[vs[0]])).extrude(V(.95,0,0)))
part(fan_group,'FanRotor','风扇叶轮 · 示意',Part.makeCompound([rotor]+blades),(.08,.30,.34))
# Two removable crossbars hold the fan on its corners; the fan fasteners stay off the PCB.
for i, z in enumerate((fan_zc-10,fan_zc+10),1):
    bar = box(rear_face-1.5,-27.3,z-2,2.0,54.6,4)
    for y in (fan_yc-10,fan_yc+10):
        bar = bar.cut(ax_hole(2.3,rear_face-2.1,rear_face+.5,y,z))
    # Two clearance screws from the top enter the printed carrier rails.
    for y in (-24.7,24.7):
        bar = bar.cut(Part.makeCylinder(1.15,4.2,V(rear_face-1,y,z-2.1),V(0,0,1)))
    part(fan_group,'FanBar'+str(i),'风扇横梁 '+str(i)+' · 25 mm 风扇 M2 孔',bar,(.28,.35,.39))

connectors = group(doc.Expansion,'ConnectorEnvelopes','PCB 布局 · 接口与主要器件包络')
connectors.Label = 'PCB 布局 · 接口与器件占位'
connector_heights={'J3':5.6,'J4':5.6,'J5':5.6,'J6':8.0,'J7':5.8,'J8':5.8,'J9':5.8,'J11':4.2,'J12':3.3,'J13':5.8,'J14':5.8,'C2':8.0}
connector_labels={'J3':'舵机 1','J4':'舵机 2','J5':'舵机 3','J6':'舵机电源 · 弯脚 XT30','J7':'风扇 5 V','J8':'5 V AUX','J9':'5 V AUX','J11':'蓝牙 UART','J12':'USB-C','J13':'磁吸 5 V','J14':'方向信号','C2':'舵机电源滤波'}
rough_clearance=[]
for item in board_data['components']:
    ref=item['designator']
    if ref in ('J1','J2','J10'): continue
    bounds=item['bbox']; x,y=[bounds[k]*.0254 for k in ('minX','minY')]
    dx,dy=bounds['maxX']*.0254-x,bounds['maxY']*.0254-y
    h=connector_heights.get(ref,1.1)
    face=14.9 if item['layer']==1 else 13.3-h
    envelope=box(x,y,face,dx,dy,h)
    tint=(.22,.32,.35) if ref.startswith('J') else (.13,.16,.18)
    if ref in ('J3','J4','J5'): tint=(.82,.55,.23)
    if ref=='J7': tint=(.17,.58,.62)
    if ref=='J6': tint=(.92,.67,.25)
    if ref=='J12': tint=(.70,.74,.78)
    part(connectors,'Layout'+ref,ref+' · '+connector_labels.get(ref,item['device']),envelope,tint)
    if ref in connector_heights:
        rough_clearance.append((ref,envelope))
note(connectors,'Geometry','Footprint envelope from the verified online PCB. Component heights are placeholders pending connector and harness measurements.')

# Check the modeled hazards, including swept battery Y bounds on the near-body arms.
battery_collision=added.common(battery).Volume
shell_check={}
for i in ('002','016'):
    shell=solid_from_mesh(next((root/'robot-parts').glob(i+'-*.stl')))
    shell_check[i]=round(added.common(shell).Volume,6)
assert battery_collision < .001 and max(shell_check.values()) < .001,(battery_collision,shell_check)
clearance_battery=fan_body.distToShape(battery)[0]
board_d=doc.ExtensionPCB.Shape.copy();board_d.Placement=pack.Placement.multiply(board_d.Placement)
assert abs(axial_end-board_d.BoundBox.XMax)<.005
assert all(ax_hole(2.95,axial_end-.2,-58.8,y,z).common(added).Volume < .001 for y,z,_ in mounting_set)
assert min(abs(a[0]) for a in mounting_set)>20.5
report={'pcb_offset_rear_mm':12,'pcb_size_mm':board_ref['board_size_mm'],'carrier_hole_mm':3.2,'carrier_holes_world_yz_mm':[[y,z] for y,z,_ in mounting_set],'fan_nominal_mm':[25,25,7],'fan_axial_direction':'+X / head','fan_front_gap_to_battery_min_mm':round(clearance_battery,3),'fan_rear_gap_to_pcb_mm':round(rear_face-axial_end,3),'battery_common_added_mount_mm3':battery_collision,'shell_common_added_mount_mm3':shell_check,'fan_envelope_x_mm':[rear_face,front_face],'modified_support_valid_solid':True}
(root/'rear-mount-check.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
(root/'rear-mount-colors.json').write_text(json.dumps(colors),encoding='utf8')
Mesh.export([assembly_support],str(root/'MicroDuck-Rear-Battery-Mount.stl'))
doc.recompute()
doc.saveAs(str(root/'MicroDuck-MaixCAM-Pro-Rear-Mount.FCStd'))
print(json.dumps(report,indent=2),flush=True)


