"""Provider transport only: Qwen SSE preserves reasoning; DS nonstream does."""
from pathlib import Path
import sys
sys.path.insert(0,'/m2v_intern/xuboshen/zgw/ROLL')
from v2s_integration.agent.api_transport import invoke as sse_invoke
from nonstream_transport import invoke as nonstream_invoke

def invoke(base_url,key,payload,folder,timeout=900):
    if payload['model'].startswith('deepseek'):
        return nonstream_invoke(base_url,key,payload,folder,timeout)
    try:
        message,record=sse_invoke(base_url,key,payload,folder,timeout)
        record['transport']='native_chat_sse_v1'
        return message,record
    except Exception:
        # First decision of recovered scene001 has already consumed two real
        # failed HTTP attempts. Never send a fourth attempt after SSE fails.
        folder=Path(folder)
        marker=folder.parent.parent/'transport_recovery.json'
        if folder.parent.name=='decision_001' and marker.exists():
            raise RuntimeError('FIRST_DECISION_REAL_TRANSPORT_BUDGET_EXHAUSTED') from None
        raise
