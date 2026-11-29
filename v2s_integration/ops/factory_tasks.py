"""Prepare native rollout tasks from an exported 3DCodeFactory input manifest."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image


def verified_file(folder, name, expected_hash):
    path = (folder / name).resolve()
    if not path.is_relative_to(folder) or hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError(f'Factory input path or SHA-256 mismatch: {name}')
    return path


def prepare(manifest, initial_blend, output, blender_bin='blender', longest_side=640):
    manifest, initial_blend, output = map(Path, (manifest, initial_blend, output))
    if not initial_blend.is_file() or longest_side < 1:
        raise ValueError('Supply an existing initial .blend and a positive preview size')
    if output.exists():
        raise FileExistsError(output)
    tasks = json.loads(manifest.read_text())['tasks']
    if not tasks:
        raise ValueError('Factory manifest contains no tasks')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        ready = Path(staging) / 'tasks'
        ready.mkdir()
        for entry in tasks:
            case = entry['case_id']
            if not case or Path(case).name != case or case in {'.', '..'}:
                raise ValueError(f'Invalid Factory case ID: {case!r}')
            folder = (manifest.resolve().parent / case).resolve()
            brief = verified_file(folder, entry['brief_file'], entry['brief_sha256']).read_text()
            references = []
            for index, ref in enumerate(entry['reference_images']):
                image = verified_file(folder, ref['file'], ref['sha256'])
                image_id = f'ref:{index}'
                references.append({'id': image_id, 'image': str(image)})
                if ref.get('source_file_path'):
                    brief = brief.replace(ref['source_file_path'], image_id)
            if not references:
                raise ValueError(f'{case} has no reference image')
            with Image.open(references[0]['image']) as first:
                width, height = (max(1, round(side * longest_side / max(first.size))) for side in first.size)
            task = dict(id=case, group='blender', instruction=brief, references=references,
                        initial_blend=str(initial_blend.resolve()), blender_bin=str(blender_bin),
                        allow_camera_light_edits=True, episode_workdir=True, inspection_cpu_cycles=True,
                        perception_profile='active_3d_v1', max_images=max(5, len(references) + 2),
                        render_mode={'method': 'active_camera', 'width': width, 'height': height},
                        budget={'max_wall_seconds': 10800})
            with (ready / f'{case}.json').open('x') as handle:
                json.dump(task, handle, indent=2, ensure_ascii=False)
                handle.write('\n')
        ready.rename(output)
    return len(tasks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--initial-blend', required=True, help='Shared starting scene for the new runs')
    parser.add_argument('--output', required=True, help='New directory for the native task manifests')
    parser.add_argument('--blender-bin', default='blender')
    parser.add_argument('--longest-side', type=int, default=640)
    args = parser.parse_args()
    count = prepare(args.manifest, args.initial_blend, args.output, args.blender_bin, args.longest_side)
    print(f'{count} tasks in {args.output}')


if __name__ == '__main__':
    main()
