import os 


def get_down_sample_density():

    DYDENSITY = float(os.environ.get("DYDENSITY", "0.01"))
    
    STILLDENSITY = float(os.environ.get("STILLDENSITY", "0.08"))
    return DYDENSITY, STILLDENSITY
def get_world_scale():

    world_scale = os.environ.get("WORLD_SCALE", "1")
    world_scale = float(world_scale)
    return world_scale