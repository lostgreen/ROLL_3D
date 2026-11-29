"""Render reviewer overlays from private candidate annotations; never agent input."""
from pathlib import Path
import json
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).parents[1]
SOURCE=ROOT.parents[1]/'artifacts/capability_week_20261107/remote_results/phase2/data_bench/candidates'
font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',20)
for ident,name in [('OBS-01','night_colonnade_reference.jpg'),('GEO-01','dormitory_aisle_reference.jpg')]:
    a=json.loads((ROOT/'private_oracle'/ident/'anchor_candidate.json').read_text())['annotation']
    im=Image.open(SOURCE/name).convert('RGB');w,h=im.size;d=ImageDraw.Draw(im)
    d.rectangle([int(v*(w if i%2==0 else h)) for i,v in enumerate(a['bbox_xyxy'])],outline='#FF3060',width=4)
    for label,xy in a['points'].items():
        x,y=xy[0]*w,xy[1]*h;d.ellipse((x-6,y-6,x+6,y+6),fill='#00caff');d.text((x+10,y),label,font=font,fill='#00caff')
    for i,line in enumerate(a['segments']):d.line([(x*w,y*h) for x,y in line],fill='#00caff' if i<2 else '#ffba00',width=5)
    d.rectangle((0,0,w,44),fill='#172b4d');d.text((12,10),f'{ident}: AGENT-REVIEWED 2D ANNOTATION - NOT 3D GT',font=font,fill='white')
    im.save(ROOT/'reports'/f'{ident}_annotation_candidate.png')
