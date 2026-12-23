"""Blender -b --factory-startup -P cycles.py -- job.json. Preferences are set for this process only, never saved."""

import json
import math
import sys
import time

import bpy
import numpy as np
from mathutils import Vector

start = time.perf_counter()
with open(sys.argv[sys.argv.index("--") + 1]) as handle:
    job = json.load(handle)

bpy.context.preferences.use_preferences_save = False
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"

preferences = bpy.context.preferences.addons["cycles"].preferences
preferences.compute_device_type = "METAL"
preferences.get_devices()
for device in preferences.devices:
    device.use = device.type == "METAL"
preferences.metalrt = "ON" if job["metalrt"] else "OFF"

cycles = scene.cycles
cycles.device = "GPU"
cycles.use_adaptive_sampling = False
cycles.use_denoising = False
cycles.use_auto_tile = False
# Cycles counts the bounces after the first hit: 11 is Photon's 12 lit surfaces.
for name in ("max_bounces", "diffuse_bounces", "glossy_bounces", "transmission_bounces"):
    setattr(cycles, name, job["maxBounces"] - 1)
cycles.transparent_max_bounces = job["maxBounces"]
cycles.sample_clamp_direct = 0
cycles.sample_clamp_indirect = 0
cycles.blur_glossy = 0
cycles.light_sampling_threshold = 0
cycles.caustics_reflective = True
cycles.caustics_refractive = True
# Cycles' Gaussian has a sigma of a quarter of this width: half a pixel, as in Photon.
cycles.pixel_filter_type = "GAUSSIAN"
cycles.filter_width = 2.0

scene.render.resolution_x = job["width"]
scene.render.resolution_y = job["height"]
scene.render.resolution_percentage = 100
# With persistent data a later render can come back without the samples asked for: each render starts afresh.
scene.render.use_persistent_data = False
scene.render.film_transparent = False
scene.render.image_settings.file_format = "OPEN_EXR"
scene.render.image_settings.color_depth = "32"


def z_up(v):
    return Vector((v[0], -v[2], v[1]))


def fix_volume(material, desc):
    """The importer makes a linear absorption; glTF asks for colour ** (distance / attenuationDistance)."""
    node = next((n for n in material.node_tree.nodes if n.type == "VOLUME_ABSORPTION"), None)
    if node is None or desc["attenuationDistance"] <= 0:
        return
    sigma = [-math.log(max(c, 1e-6)) / desc["attenuationDistance"] for c in desc["attenuationColor"]]
    density = max(sigma)
    node.inputs["Color"].default_value = [1 - s / density if density else 1 for s in sigma] + [1]
    node.inputs["Density"].default_value = density


bpy.ops.import_scene.gltf(filepath=job["glb"])
for material in bpy.data.materials:
    if material.name.startswith("material-"):
        fix_volume(material, job["materials"][int(material.name.split("-")[1].split(".")[0])])
for camera in [o for o in bpy.data.objects if o.type == "CAMERA"]:
    bpy.data.objects.remove(camera)

lens = job["meta"]["camera"]
data = bpy.data.cameras.new("camera")
data.sensor_fit = "VERTICAL"
data.sensor_height = 24
data.lens = 12 / math.tan(lens["fovY"] / 2)
data.clip_start = 0.001
data.clip_end = 1000
if lens["lensRadius"] > 0:
    data.dof.use_dof = True
    data.dof.focus_distance = lens["focusDistance"]
    data.dof.aperture_fstop = data.lens / 1000 / (2 * lens["lensRadius"])
    data.dof.aperture_blades = 0
camera = bpy.data.objects.new("camera", data)
camera.location = z_up(lens["position"])
camera.rotation_euler = (z_up(lens["target"]) - camera.location).to_track_quat("-Z", "Y").to_euler()
scene.collection.objects.link(camera)
scene.camera = camera

world = bpy.data.worlds.new("world")
scene.world = world
world.use_nodes = True
nodes, links = world.node_tree.nodes, world.node_tree.links
background = next(n for n in nodes if n.type == "BACKGROUND")
environment = job["meta"]["environment"]
if environment is None:
    background.inputs["Color"].default_value = (0, 0, 0, 1)
else:
    coordinates = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    mapping.inputs["Rotation"].default_value = (0, 0, environment["rotation"] - math.pi / 2)
    texture = nodes.new("ShaderNodeTexEnvironment")
    texture.image = bpy.data.images.load(job["root"] + environment["url"])
    links.new(coordinates.outputs["Generated"], mapping.inputs["Vector"])
    links.new(mapping.outputs["Vector"], texture.inputs["Vector"])
    links.new(texture.outputs["Color"], background.inputs["Color"])
    background.inputs["Strength"].default_value = environment["intensity"]


def render(samples, seed=0):
    cycles.samples = samples
    cycles.seed = seed
    before = time.perf_counter()
    bpy.ops.render.render()
    return (time.perf_counter() - before) * 1000


def save(path):
    """Linear RGB floats, rows from the top."""
    exr = path + ".exr"
    bpy.data.images["Render Result"].save_render(exr)
    image = bpy.data.images.load(exr, check_existing=False)
    pixels = np.empty(job["width"] * job["height"] * 4, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    pixels.reshape(job["height"], job["width"], 4)[::-1, :, :3].tofile(path)
    bpy.data.images.remove(image)


result = {"devices": [d.name for d in preferences.devices if d.use], "metalrt": preferences.metalrt}
render(1)
result["loadMs"] = (time.perf_counter() - start) * 1000
result["warmLoadMs"] = render(1)
if job.get("timeSamples"):
    render(job["timeSamples"][0])
    result["timings"] = [{"samples": n, "ms": render(n)} for n in job["timeSamples"]]
for shot in job.get("renders", []):
    render(shot["samples"], shot["seed"])
    save(shot["out"])
with open(job["result"], "w") as handle:
    json.dump(result, handle)
