"""Real image/native-reasoning/tool roundtrip through the existing credential."""
from pathlib import Path
import base64, io, json, sys, time, urllib.request, urllib.error
from PIL import Image, ImageDraw
REPO=Path('/m2v_intern/xuboshen/zgw/ROLL'); OUT=Path('/data/zgw/teacher_comparison_20261128')
sys.path.insert(0,str(REPO))
from v2s_integration.agent.api_transport import invoke, dump
cfg=json.loads((REPO/'artifacts/indoor_qwen_200rollout_20261121/config.json').read_text()); key=Path(cfg['key_file']).read_text().strip()
im=Image.new('RGB',(256,256));d=ImageDraw.Draw(im)
for box,color in [((0,0,127,127),'purple'),((128,0,255,127),'orange'),((0,128,127,255),'cyan'),((128,128,255,255),'green')]:d.rectangle(box,fill=color)
im.save(OUT/'probe_image.png');b=io.BytesIO();im.save(b,format='PNG')
url='data:image/png;base64,'+base64.b64encode(b.getvalue()).decode()
tools=[{'type':'function','function':{'name':'report_observation','description':'Record actual image observations.','parameters':{'type':'object','properties':{'top_left':{'type':'string'},'top_right':{'type':'string'},'bottom_left':{'type':'string'},'bottom_right':{'type':'string'}},'required':['top_left','top_right','bottom_left','bottom_right']}}}]
models=[('ds','deepseek-v4-1-flash-261017',{'thinking':{'type':'enabled'},'reasoning_effort':'high'}),('qwen','qwen3.8-max@alibaba_bailian',{'enable_thinking':True,'thinking_budget':512})]
results=[]
for label,model,extras in models:
    folder=OUT/'capability'/label;folder.mkdir(parents=True,exist_ok=True)
    messages=[{'role':'system','content':'Use the report_observation tool to report the four quadrant colors seen in the image. Then after receiving tool feedback, finish with a short confirmation.'},{'role':'user','content':[{'type':'text','text':'Inspect the attached image. Report colors in their actual positions using the tool.'},{'type':'image_url','image_url':{'url':url,'detail':'high'}}]}]
    payload=dict(model=model,messages=messages,tools=tools,max_tokens=2048,stream=True,stream_options={'include_usage':True},tool_choice='auto',parallel_tool_calls=False,**extras)
    result=dict(label=label,requested_model=model,parameters=extras)
    try:
        msg,meta=invoke(cfg['base_url'],key,payload,folder/'call_1',timeout=240)
        calls=msg.get('tool_calls',[]); args=json.loads(calls[0]['function']['arguments']) if len(calls)==1 else {}
        colors={'top_left':'purple','top_right':'orange','bottom_left':'cyan','bottom_right':'green'}
        correct=sum(colors[k] in str(args.get(k,'')).lower() or (k=='top_left' and 'violet' in str(args.get(k,'')).lower()) for k in colors)
        result.update(image_correct=correct,image_passed=correct==4,reasoning_chars=len(msg.get('reasoning_content','')+msg.get('reasoning','')),native_tools=len(calls),metadata=meta)
        if len(calls)==1:
            messages.extend([msg,{'role':'tool','tool_call_id':calls[0]['id'],'content':'Recorded four quadrant colors. The observation tool succeeded.'}])
            payload.update(messages=messages)
            msg2,meta2=invoke(cfg['base_url'],key,payload,folder/'call_2',timeout=240)
            result.update(roundtrip_passed=True,second_reasoning_chars=len(msg2.get('reasoning_content','')+msg2.get('reasoning','')),second_metadata=meta2)
    except Exception as e:
        result.update(error_type=type(e).__name__,error=str(e).replace(key,'[redacted]')[:250])
    results.append(result);dump(OUT/'capability_results.json',results)
    print(json.dumps({k:v for k,v in result.items() if k not in ['metadata','second_metadata']},ensure_ascii=False),flush=True)
