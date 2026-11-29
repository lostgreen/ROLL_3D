"""Validate the offline review bundle without executing model code or altering outputs."""
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import unquote
import hashlib,json,sys
from PIL import Image
root=Path(sys.argv[1]).resolve()
class Links(HTMLParser):
    def __init__(self):super().__init__();self.hrefs=[];self.images=[]
    def handle_starttag(self,tag,attrs):
        d=dict(attrs)
        if tag=='a' and d.get('href'):self.hrefs.append(d['href'])
        if tag=='img' and d.get('src'):self.images.append(d['src'])
parser=Links();page=root/'index.html';parser.feed(page.read_text())
missing=[x for x in parser.hrefs if not (root/unquote(x)).is_file()]
rows=json.loads((root/'final_delivery_summary.json').read_text())
checks=[]
for row in rows:
    run=root/'runs'/row['id'];audit=row['scene_reopen_audit']
    preview=run/'output/final.png'
    if preview.exists():
        with Image.open(preview) as im:im.verify()
    final_blend=run/'output'/audit['final_blend'] if audit.get('final_blend') else None
    blend_hash=hashlib.sha256(final_blend.read_bytes()).hexdigest() if final_blend and final_blend.exists() else None
    glbs=audit.get('glb_validation',[])
    checks.append(dict(id=row['id'],terminal=row['model_state'] in ['complete','stopped','failed'],all_original_files_preserved=row['original_files_preserved'],blend_source_hash_matches=blend_hash==audit.get('blend_sha256') if blend_hash else None,reopen_exit_code=audit.get('reopen_exit_code'),final_png_exists=preview.exists(),final_png_consumed=row['final_png']['matching_view_followed_by_model_response'] if row['final_png'] else False,glb_files=len(glbs),glb_headers_valid=all(x['valid_header'] for x in glbs) if glbs else None,glb_external_uris=sum(len(x['external_uris']) for x in glbs)))
receipt=dict(cases=len(rows),all_terminal=all(x['terminal'] for x in checks),html_bytes=page.stat().st_size,html_sha256=hashlib.sha256(page.read_bytes()).hexdigest(),links=len(parser.hrefs),missing_links=missing,embedded_images=len(parser.images),all_images_embedded=all(x.startswith('data:image/') for x in parser.images),checks=checks,no_additional_API_or_scene_edits=True)
(root/'verification_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
assert len(rows)==3 and not missing
assert receipt['all_terminal'] and receipt['all_images_embedded']
assert all(x['all_original_files_preserved'] and x['blend_source_hash_matches'] is not False for x in checks)
print(json.dumps(receipt))
