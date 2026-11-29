"""Bind image inspection to the same public renders that the model can inspect."""
from v2s_integration.agent.context_policy import select_observations


def sync_public_render_slots(env, sources=None, selected=None):
    if sources is None:
        _, sources, selected, _ = select_observations(env)
    renders = [source for key, source in sources.items() if key in selected and source['kind'] == 'render']
    slots = env.session.public_render_slots
    slots.clear()
    for source in renders:
        slots[source['source_id']] = source['ref']['path']
    if renders:
        latest = max(renders, key=lambda r: (r['generated_step'], r['ordinal']))
        slots['render:latest'] = latest['source_id']
