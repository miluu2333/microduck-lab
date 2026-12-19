"""Run with the bundled FreeCAD Python: python build_tattu_tray.py."""

import json
from pathlib import Path

import FreeCAD as App
import Mesh
import Part


ROOT = Path(__file__).resolve().parent
STEM = "MicroDuck-Rear-Tattu-450-clearance"
V = App.Vector
TRAY_PLACEMENT = App.Placement(V(-39.1, 0, 86), App.Rotation(V(0, 1, 0), -14.036))
FAN_SHIFT = V(-1.5, 0, -20.5)


def box(x0, x1, y0, y1, z0, z1):
    return Part.makeBox(x1 - x0, y1 - y0, z1 - z0, V(x0, y0, z0))


def mesh_solid(obj):
    shape = Part.Shape()
    shape.makeShapeFromMesh(obj.Mesh.Topology, 0.02)
    return Part.makeSolid(shape.Shells[0])


def common_volume(a, b):
    if not a.BoundBox.intersect(b.BoundBox):
        return 0.0
    return round(a.common(b).Volume, 5)


def feature(doc, name, label, shape, parent=None):
    obj = doc.addObject("Part::Feature", name)
    obj.Label = label
    obj.Shape = shape
    if parent:
        parent.addObject(obj)
    return obj


def in_tray_coordinates(shape):
    shape.Placement = TRAY_PLACEMENT.multiply(shape.Placement)
    return shape


def battery_box(z, length=62.5, width=16.2, thickness=14.7):
    half_t, half_w = thickness / 2, width / 2
    return in_tray_coordinates(box(-half_t, half_t, -half_w, half_w, z, z + length))


def tray_geometry():
    low_x, high_x, half_y = -8.5, 8.5, 9.35
    floor_z, top_z, wall = 0, 49.0, 1.8
    outer_x0, outer_x1, outer_y = low_x - wall, high_x + wall, half_y + wall
    # One broad face is open between the side rails for the fan.
    tray = box(outer_x0, outer_x1, -outer_y, outer_y, -3.6, top_z)
    tray = tray.cut(box(low_x, high_x, -half_y, half_y, floor_z, top_z + 1))
    tray = tray.cut(box(outer_x0 - 1, low_x + 0.1, -7.0, 7.0, 6, top_z + 1))
    # Trim the fan-facing corners while retaining the full side-wall length.
    tray = in_tray_coordinates(tray).cut(box(-62.5, -55.2, -12.6, 12.6, 91, 120.5))
    tray.Placement = TRAY_PLACEMENT.inverse().multiply(tray.Placement)
    for side in (-1, 1):
        bottom, top = sorted((side * (half_y - 0.3), side * (outer_y + 0.3)))
        tray = tray.cut(box(-6.0, 6.0, bottom, top, 43, 45.4))
    # Smooth inner lead-in with a ruled loft widening toward the mouth.
    def rectangle(x0, x1, y, z):
        corners = [V(x0, -y, z), V(x1, -y, z), V(x1, y, z), V(x0, y, z)]
        return Part.makePolygon(corners + [corners[0]])

    mouth = Part.makeLoft(
        [rectangle(low_x, high_x, half_y, top_z - 1.3),
         rectangle(low_x - .7, high_x + .7, half_y + .7, top_z + .01)],
        True, True,
    )
    tray = tray.cut(mouth)
    bridge = box(-42, -19.8, -8.5, 8.5, 83.0, 84.2)
    return in_tray_coordinates(tray).fuse(bridge).removeSplitter(), (high_x - low_x, 2 * half_y, floor_z, top_z)


def main():
    doc = App.openDocument(str(ROOT / "MicroDuck-MaixCAM-Pro-Rear-Mount.FCStd"))
    print("Loaded stock assembly", flush=True)
    carrier = doc.ModifiedPowerSupport
    doc.FanGroup.Placement.Base = FAN_SHIFT
    doc.recompute()
    mount, slot = tray_geometry()
    screw_pads = []
    screw_holes = []
    # The new bar screw axes sit behind the original rails. Extend the rails
    # below the relocated bars, and keep the existing PCB mounting holes clear.
    for y in (-24.7, 24.7):
        for z in (95, 115):
            screw_pads.append(box(-65.8, -61.0, y - 2.0, y + 2.0, z - 3.2, z))
            screw_holes.append(Part.makeCylinder(0.8, 3.22, V(-64.6, y, z - 3.21)))
    additions = Part.makeCompound([mount, *screw_pads])
    adapted = carrier.Shape.multiFuse([mount, *screw_pads]).removeSplitter()
    adapted = adapted.cut(Part.makeCompound(screw_holes)).removeSplitter()
    assert adapted.isValid() and len(adapted.Solids) == 1, "tray must join the stock carrier"
    added = additions.cut(carrier.Shape)
    enclosure = [doc.RobotMesh01, doc.RobotMesh08, doc.RobotMesh02]
    obstruction = {}
    for obj in enclosure:
        solid = mesh_solid(obj)
        assert solid.isValid(), obj.Name
        obstruction[obj.Name] = solid
    def global_shape(obj):
        shape = obj.Shape.copy()
        shape.Placement = obj.getGlobalPlacement()
        return shape

    for name in ("FanEnvelope", "FanRotor", "FanBar1", "FanBar2", "ExtensionPCB", "LayoutJ6"):
        obstruction[name] = global_shape(doc.getObject(name))
    assembled_collision = {name: common_volume(added, shape) for name, shape in obstruction.items()}
    print("Tray contacts", assembled_collision, flush=True)
    assert max(assembled_collision.values()) < .001, assembled_collision

    seated_z = 0.8
    physical_battery = battery_box(seated_z)
    fit_dummy = battery_box(seated_z, length=64, width=17.6, thickness=16)
    sweep_length = 64 + 85
    insertion_sweep = battery_box(seated_z, length=sweep_length, width=17.6, thickness=16)
    insertion_blockers = {**obstruction, "Tray": adapted}
    for name in ("RobotMesh42", "RobotMesh48", "RobotMesh50"):
        solid = mesh_solid(doc.getObject(name))
        if solid.isValid():
            insertion_blockers[name] = solid
    insertion_checks = {
        name: common_volume(insertion_sweep, shape) for name, shape in insertion_blockers.items()
    }
    assert max(insertion_checks.values()) < .001, insertion_checks
    assert common_volume(fit_dummy, adapted) == 0
    assert adapted.Volume > carrier.Shape.Volume

    carrier.Shape = adapted
    carrier.Label = "背部 PCB 支架 · Tattu 450 顶插电池槽"
    carrier.Geometry = "Original body interface and PCB ears with a top-entry cell cradle"
    doc.removeObject("RobotMesh06")
    marker = feature(doc, "TattuBattery", "Tattu 2S 450 mAh · XT30 长版外廓", physical_battery, doc.RearMount)
    marker.addProperty("App::PropertyString", "SKU", "Reference")
    marker.SKU = "TA-95C-450-2S1P-L-XT30, 62.5 x 16.2 x 14.7 mm nominal"
    doc.Label = "MicroDuck · Tattu 2S 450 顶插电池槽"
    doc.recompute()
    doc.saveAs(str(ROOT / (STEM + ".FCStd")))
    Mesh.export([carrier], str(ROOT / (STEM + "-carrier.stl")))
    report = {
        "sku_reference": marker.SKU,
        "nominal_battery_length_width_thickness_mm": [62.5, 16.2, 14.7],
        "trial_block_length_width_thickness_mm": [64, 17.6, 16],
        "slot_width_depth_mm": [round(slot[1], 2), round(slot[0], 2)],
        "slot_guide_height_mm": slot[3] - slot[2],
        "modeled_battery_above_tray_mm": round(seated_z + 62.5 - slot[3], 2),
        "battery_to_fan_mm": round(physical_battery.distToShape(obstruction["FanEnvelope"])[0], 2),
        "carrier_to_fan_mm": round(adapted.distToShape(obstruction["FanEnvelope"])[0], 2),
        "insertion_tilt_back_deg": 14.036,
        "extraction_travel_mm": sweep_length - 64,
        "fan_shift_world_x_y_z_mm": list(FAN_SHIFT),
        "fan_crossbar_new_mounts": 4,
        "added_tray_collision_mm3": assembled_collision,
        "battery_sweep_collision_mm3": insertion_checks,
        "original_pcb_hole_pattern": carrier.HolePattern,
        "strap_slots_mm": [12, 2.4],
        "fit_state": "CAD with reference dimensions; verify actual cell, leads and plugs before final print.",
    }
    (ROOT / (STEM + "-check.json")).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
