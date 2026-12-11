"""Generate beveled rough terrain while preserving the original square course."""

from pathlib import Path
import xml.etree.ElementTree as ET


BEVELS_MM = (12, 24)
HALF_DEPTH = .035
FACES = '0 1 2 0 2 3 4 6 5 4 7 6 0 4 5 0 5 1 1 5 6 1 6 2 2 6 7 2 7 3 3 7 4 3 4 0'
ASSET_ROOT = Path(__file__).parent / 'assets'


def make_ridge_model(output, *, bevel_mm=None, bevel_side='both'):
    """Keep boxes plus training meshes, or replace boxes for an evaluation."""
    if bevel_side not in ('both', 'entry', 'exit') or (bevel_mm is None and bevel_side != 'both'):
        raise ValueError('Single-sided bevels require an explicit evaluation bevel')
    tree = ET.parse(ASSET_ROOT / 'balance_bot_continuous.xml')
    root = tree.getroot()
    assets = root.find('asset')
    world = root.find('worldbody')
    for link in ('balance_bot.xml', 'terrain.xml', 'urdf_source'):
        (output / link).symlink_to(ASSET_ROOT / link)
    for index in range(12):
        name = f'continuous_bump_{index}'
        box = world.find(f"geom[@name='{name}']")
        x = float(box.attrib['pos'].split()[0])
        half_width = .055 if index % 3 == 1 else 1.
        y = -15.
        if index % 3 == 1:
            y += .08 if index % 2 else -.08
        height = .008 if index % 2 else .018
        for bevel in BEVELS_MM if bevel_mm is None else (bevel_mm,):
            mesh_name = f'lesson_bump_{bevel}_{index}' if bevel_mm is None else name
            edge = bevel / 1000.
            entry = edge if bevel_side in ('both', 'entry') else 0.
            exit = edge if bevel_side in ('both', 'exit') else 0.
            section = [(-HALF_DEPTH, 0), (HALF_DEPTH, 0), (HALF_DEPTH-exit, height),
                       (-HALF_DEPTH+entry, height)]
            points = [(px, py, z) for py in (-half_width, half_width) for px, z in section]
            ET.SubElement(assets, 'mesh', name=mesh_name, face=FACES,
                          vertex=' '.join(str(v) for point in points for v in point))
            attributes = dict(type='mesh', mesh=mesh_name, pos=f'{x} {y} 0')
            if bevel_mm is None:
                # MuJoCo must compile these as collidable even when their
                # contact masks will be cleared for most lessons.
                attributes['pos'] = f'{x} 30 0'
                ET.SubElement(world, 'geom', name=mesh_name, rgba=box.attrib['rgba'], **attributes)
            else:
                box.attrib.update(attributes)
                del box.attrib['size']
    path = output / ('ridge_curriculum.xml' if bevel_mm is None else 'beveled_course.xml')
    tree.write(path, encoding='unicode')
    return path
