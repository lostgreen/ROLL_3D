"""Render the exact domain denominators and overlapping, task-level implementation hits."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
import numpy as np

p=Path(__file__).resolve().parents[2]/'artifacts/3dcodefactory_domain_tools_20261128'
summary=json.loads((p/'tool_summary.json').read_text())
domains={'indoor':'室内场景','outdoor_arch':'室外与建筑','product_mech':'产品与机械','nature_bio':'自然与生物','other':'其他主题','unknown':'题面待定'}
columns={'ref_batch_crop':'参考图\n批量裁剪','ref_color':'参考区域\n取色','project':'相机\n投影','raycast':'像素\n射线','spatial_check':'包围盒等\n空间检查','material_inspect':'材质节点\n检查','ref_overlay':'参考与渲染\n叠图'}
rows=[(label,summary['by_domain'][slug]) for slug,label in domains.items() if summary['by_domain'][slug]['n']]
rows.append(('全部任务',summary['all']))
matrix=np.array([[data['tags'].get(tag,0)/data['n'] for tag in columns] for _,data in rows])
font=FontProperties(fname='/System/Library/Fonts/Supplemental/Arial Unicode.ttf')
plt.rcParams.update({'font.family':'Arial','axes.spines.top':False,'axes.spines.bottom':False,'axes.spines.left':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(10.3,0.63*len(rows)+1.9))
fig.subplots_adjust(left=.17,right=.99,bottom=.085,top=.78)
ax.imshow(matrix,vmin=0,vmax=1,cmap=LinearSegmentedColormap.from_list('diagnostics',['#f6f9fc','#b4d0ec','#538bc5','#104477']),aspect='auto')
ax.set_xticks(range(len(columns)),columns.values(),fontproperties=font,fontsize=11)
ax.set_yticks(range(len(rows)),[label for label,_ in rows],fontproperties=font,fontsize=11)
ax.xaxis.tick_top();ax.tick_params(length=0,pad=7)
for i,(_label,data) in enumerate(rows):
    for j,tag in enumerate(columns):
        val=data['tags'].get(tag,0)
        ax.text(j,i,f'{val}/{data["n"]}',ha='center',va='center',fontsize=11,color='#fff' if matrix[i,j]>.58 else '#12263a')
for i in range(1,len(rows)):ax.axhline(i-.5,color='white',lw=1.2 if i<len(rows)-1 else 3)
for j in range(1,len(columns)):ax.axvline(j-.5,color='white',lw=1)
fig.text(.015,.965,'公开 Blender 轨迹中，Teacher 在哪些任务里自己写了诊断工具？',fontproperties=font,fontsize=17,va='top')
fig.text(.015,.025,'同一任务可命中多列。格内为命中题数 / 本领域总题数，颜色对应比例。',fontproperties=font,fontsize=10,color='#465566')
fig.savefig(p/'domain_tools.png',dpi=185,facecolor='white')
