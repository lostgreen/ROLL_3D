"""Map registry names to the native function names used on the API wire."""
import re


def api_tool_name(name):
    """Convert a registry function name to its provider-compatible spelling."""
    return re.sub(r'[^a-zA-Z0-9_-]', '_', name)


def format_api_tool_names(text, aliases):
    """Translate only complete registered names in model-facing usage instructions."""
    renamed = {name: alias for alias, name in aliases.items() if alias != name}
    if not renamed:
        return text
    pattern = '|'.join(re.escape(name) for name in sorted(renamed, key=len, reverse=True))
    return re.sub(r'(?<![\w.])(?:' + pattern + r')(?!\w|\.[\w])',
                  lambda match: renamed[match.group()], text)
