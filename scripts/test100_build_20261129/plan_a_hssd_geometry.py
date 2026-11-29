"""Pure helpers for conservative reverse-face detection (no Blender import)."""
from collections import defaultdict, deque
from itertools import permutations
import math

EPS = 1e-4
UV_EPS = 1e-5
# Post-weld comparisons keep the old UV/color precision, but compare numeric
# values rather than rounded-bin equality. Reverse-side conflict detection
# above retains its existing UV_EPS and is not loosened by this check.
POST_UV_EPS = 1e-6
POST_COLOR_EPS = 1e-5


def quantized_point(point, tolerance=EPS):
    return tuple(round(float(v) / tolerance) for v in point)


def triangle_key(positions, tolerance=EPS):
    return tuple(sorted(quantized_point(p, tolerance) for p in positions))


def _distance(a, b):
    return math.sqrt(sum((x-y)**2 for x, y in zip(a, b)))


def match_positions(a, b, tolerance=EPS):
    matches = [order for order in permutations(range(3))
               if all(_distance(a[i], b[order[i]]) <= tolerance for i in range(3))]
    return min(matches) if matches else None


def reverse_groups(records, tolerance=EPS):
    """Return exact two-face reverse groups; preserve attribute conflicts.

    Records have index, three world positions, normalized world normal,
    material signature, smooth flag, and per-corner UV/color arrays.
    Quantization is a candidate lookup, then Euclidean distance is checked.
    """
    groups = defaultdict(list)
    for record in records:
        groups[triangle_key(record['positions'], tolerance)].append(record)
    eligible, conflicts = [], []
    for group in groups.values():
        if len(group) < 2:
            continue
        reverse = [(a, b) for i, a in enumerate(group) for b in group[i+1:]
                   if sum(x*y for x, y in zip(a['normal'], b['normal'])) < -.999
                   and match_positions(a['positions'], b['positions'], tolerance) is not None]
        if not reverse:
            continue
        if len(group) != 2:
            conflicts.append(dict(faces=[r['index'] for r in group], reason='ambiguous_face_multiplicity'))
            continue
        a, b = reverse[0]
        order = match_positions(a['positions'], b['positions'], tolerance)
        reason = None
        if a['material'] != b['material']:
            reason = 'opposite_sides_have_different_material_binding'
        elif a['smooth'] != b['smooth']:
            reason = 'opposite_sides_have_different_smooth_flags'
        elif len(a['uv']) != len(b['uv']) or len(a['colors']) != len(b['colors']):
            reason = 'opposite_sides_have_different_attribute_layers'
        else:
            for name in ['uv', 'colors']:
                for layer_a, layer_b in zip(a[name], b[name]):
                    if any(_distance(layer_a[i], layer_b[order[i]]) > UV_EPS for i in range(3)):
                        reason = 'opposite_sides_have_different_' + name
                        break
                if reason:
                    break
        if reason:
            conflicts.append(dict(faces=[a['index'], b['index']], reason=reason))
        else:
            eligible.append(dict(faces=[a['index'], b['index']], vertex_correspondence=list(order),
                                 max_position_distance=max(_distance(a['positions'][i], b['positions'][order[i]]) for i in range(3))))
    return eligible, conflicts


def _augment(start, adjacency, matched_slot, matched_record):
    """Iterative augmenting path: preserve multiplicity without greedy traps."""
    pending=deque([start]);seen_records={start};parents={}
    while pending:
        record=pending.popleft()
        for slot in adjacency[record]:
            if slot in parents:
                continue
            parents[slot]=record
            if slot not in matched_slot:
                while slot is not None:
                    record=parents[slot];previous=matched_record.get(record)
                    matched_slot[slot]=record;matched_record[record]=slot;slot=previous
                return True
            other=matched_slot[slot]
            if other not in seen_records:
                seen_records.add(other);pending.append(other)
    return False


def _corner_attribute_distance(expected, actual, field, expected_corner, actual_corner):
    if len(expected[field])!=len(actual[field]):
        return math.inf
    distance=0.
    for a,b in zip(expected[field],actual[field]):
        va,vb=a[expected_corner],b[actual_corner]
        if len(va)!=len(vb):
            return math.inf
        delta=_distance(va,vb)
        if not math.isfinite(delta):
            return math.inf
        distance=max(distance,delta)
    return distance


def match_face_attributes(expected, actual, tolerance=EPS,
                          uv_tolerance=POST_UV_EPS,color_tolerance=POST_COLOR_EPS):
    """Match corners by physical distance and their real UV/material values.

    Winding and polygon indices may change after a local BMesh weld. Material
    binding and smooth flag may not. Corner attributes must match an original
    corner at the same position; averaging a UV seam does not pass this test.
    """
    n=len(expected['positions'])
    if n!=len(actual['positions']) or tuple(expected['material'])!=tuple(actual['material']) or expected['smooth']!=actual['smooth']:
        return None
    edges={};metrics={}
    for i,a in enumerate(expected['positions']):
        candidates=[]
        for j,b in enumerate(actual['positions']):
            geometric=_distance(a,b)
            if not math.isfinite(geometric) or geometric>tolerance:
                continue
            uv=_corner_attribute_distance(expected,actual,'uv',i,j)
            color=_corner_attribute_distance(expected,actual,'colors',i,j)
            if uv<=uv_tolerance and color<=color_tolerance:
                candidates.append(j);metrics[i,j]=(geometric,uv,color)
        if not candidates:
            return None
        edges[i]=sorted(candidates,key=lambda j:metrics[i,j])
    matched_slot={};matched_record={}
    for i in sorted(range(n),key=lambda k:len(edges[k])):
        if not _augment(i,edges,matched_slot,matched_record):
            return None
    values=[metrics[i,j] for i,j in matched_record.items()]
    return dict(max_position_distance=max((v[0] for v in values),default=0.),
                max_uv_distance=max((v[1] for v in values),default=0.),
                max_color_distance=max((v[2] for v in values),default=0.))


def compare_face_multiset(before, after, removed_pairs, tolerance=EPS):
    """One-to-one match of all retained faces, with duplicate alternatives.

    Each approved reverse pair contributes exactly one retained face. Either
    original side may survive BMesh; retained corner values must still match
    that actual original side, rather than an average of the two UV maps.
    Every unrelated face contributes one independent slot, preserving face
    multiplicity. Centroid grid cells only accelerate lookup: neighbouring
    cells are searched and acceptance uses Euclidean corner distances.
    """
    by_index={r['index']:r for r in before};paired=set();slots=[]
    for pair in removed_pairs:
        indices=pair['faces']
        if len(indices)!=2 or any(i not in by_index or i in paired for i in indices):
            return dict(pass_gate=False,reason='invalid_removed_pair_plan')
        paired.update(indices);slots.append([by_index[i] for i in indices])
    slots.extend([r] for r in before if r['index'] not in paired)
    summary=dict(expected_retained_faces=len(slots),actual_faces=len(after),position_tolerance_m=tolerance,
                 uv_tolerance=POST_UV_EPS,color_tolerance=POST_COLOR_EPS,
                 matching_method='one-to-one geometric face/corner match; original UV/material/color values')
    if len(slots)!=len(after):
        return dict(summary,pass_gate=False,reason='retained_face_count_mismatch')
    grid=defaultdict(set)
    def cell(record):
        positions=record['positions'];n=len(positions)
        return tuple(math.floor(sum(p[i] for p in positions)/n/tolerance) for i in range(3))
    def bucket(record):
        return tuple(record['material']),record['smooth'],len(record['positions'])
    try:
        for slot,variants in enumerate(slots):
            for variant in variants:
                grid[bucket(variant),cell(variant)].add(slot)
        adjacency={};edge_metrics={}
        for index,record in enumerate(after):
            xyz=cell(record);possible=set()
            for dx in [-1,0,1]:
                for dy in [-1,0,1]:
                    for dz in [-1,0,1]:
                        possible.update(grid.get((bucket(record),(xyz[0]+dx,xyz[1]+dy,xyz[2]+dz)),()))
            choices=[]
            for slot in sorted(possible):
                values=[value for variant in slots[slot]
                        if (value:=match_face_attributes(variant,record,tolerance)) is not None]
                if values:
                    best=min(values,key=lambda v:(v['max_position_distance'],v['max_uv_distance'],v['max_color_distance']))
                    choices.append(slot);edge_metrics[index,slot]=best
            adjacency[index]=sorted(choices,key=lambda slot:tuple(edge_metrics[index,slot].values()))
    except (ValueError,OverflowError,ZeroDivisionError):
        return dict(summary,pass_gate=False,reason='nonfinite_or_invalid_face_geometry')
    matched_slot={};matched_record={}
    for index in sorted(range(len(after)),key=lambda i:len(adjacency[i])):
        _augment(index,adjacency,matched_slot,matched_record)
    unmatched=[after[i]['index'] for i in range(len(after)) if i not in matched_record]
    values=[edge_metrics[i,slot] for i,slot in matched_record.items()]
    return dict(summary,pass_gate=not unmatched,reason='all_retained_faces_preserved' if not unmatched else 'unmatched_retained_face_attributes_or_geometry',
                matched_faces=len(matched_record),unmatched_after_indices=unmatched[:20],
                unmatched_expected_slots=[i for i in range(len(slots)) if i not in matched_slot][:20],
                max_matched_position_distance_m=max((v['max_position_distance'] for v in values),default=0.),
                max_matched_uv_distance=max((v['max_uv_distance'] for v in values),default=0.),
                max_matched_color_distance=max((v['max_color_distance'] for v in values),default=0.))


def material_property_provenance(matches):
    """Resolve properties independently of an exact source material index."""
    result=dict(candidate_source_indices=[m['index'] for m in matches],source_index_unique=len(matches)==1,
                source_property_values={},properties_consistent=False,provenance='no_source_name_match')
    if not matches:
        return result
    for name in ['doubleSided','alphaMode']:
        values={m[name] for m in matches}
        result['source_property_values'][name]=next(iter(values)) if len(values)==1 else None
    result['properties_consistent']=all(value is not None for value in result['source_property_values'].values())
    result['provenance']=('unique_source_index' if len(matches)==1 else 'property_values_consistent_index_ambiguous') if result['properties_consistent'] else 'conflicting_source_property_values'
    return result


def foreground_metrics(center_hits, full_hits):
    """Distance/edge metrics; near room-boundary planes are not furniture."""
    def fraction(items, distance):
        return sum(h['distance'] is not None and h['distance']<distance and not h.get('architectural_boundary',False)
                   for h in items)/max(1,len(items))
    close=[h for h in full_hits if h['distance'] is not None and h['distance']<1 and not h.get('architectural_boundary',False)]
    objects=defaultdict(int)
    for hit in close:
        objects[hit['object']]+=1
    edges=[h for h in full_hits if h.get('edge',False)]
    boundary=defaultdict(int)
    for hit in full_hits:
        if hit.get('architectural_boundary',False):
            boundary[hit['object']]+=1
    n=max(1,len(full_hits))
    return dict(center_near_foreground_fraction_0_5m=fraction(center_hits,.5),
        center_very_near_fraction_0_25m=fraction(center_hits,.25),
        full_near_foreground_fraction_0_5m=fraction(full_hits,.5),
        full_near_foreground_fraction_1m=fraction(full_hits,1.),
        full_mid_foreground_fraction_0_5to1m=fraction(full_hits,1.)-fraction(full_hits,.5),
        edge_near_foreground_fraction_1m=fraction(edges,1.),
        max_single_object_foreground_fraction_1m=max(objects.values(),default=0)/n,
        near_foreground_object_fractions_1m={name:count/n for name,count in sorted(objects.items(),key=lambda x:-x[1])[:5]},
        room_boundary_surface_fraction=sum(boundary.values())/n,
        max_single_room_boundary_surface_fraction=max(boundary.values(),default=0)/n)


def inside_polygon(point, polygon):
    x, y = point
    inside = False
    j = len(polygon)-1
    for i, a in enumerate(polygon):
        b = polygon[j]
        if (a[1] > y) != (b[1] > y) and x < (b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0]:
            inside = not inside
        j = i
    return inside
