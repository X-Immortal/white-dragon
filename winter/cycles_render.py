"""Select a render device for the current Blender process and write the animation frames."""

import bpy


def select_device(scene):
    prefs = bpy.context.preferences.addons["cycles"].preferences
    backends = {entry[0] for entry in prefs.get_device_types(bpy.context)}
    devices = []
    if "OPTIX" in backends:
        prefs.compute_device_type = "OPTIX"
        devices = prefs.get_devices_for_type("OPTIX")
    for d in devices:
        d.use = d.type == "OPTIX"
    gpu = any(d.use for d in devices)
    scene.cycles.device = "GPU" if gpu else "CPU"
    scene.cycles.denoising_use_gpu = gpu
    scene.render.compositor_device = "GPU" if gpu else "CPU"


if __name__ == "__main__":
    scene = bpy.context.scene
    select_device(scene)
    print(f"Cycles {scene.cycles.device}, {scene.cycles.samples} samples per pixel", flush=True)
    bpy.ops.render.render(animation=True)
