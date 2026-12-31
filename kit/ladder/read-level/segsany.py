"""letter lines picked by eye on several sheets, laid by hand and read. python3 segsany.py LIST.json <processes>   LIST: {"dir","scroll","mm","depths":["+0","+4","-4"],"out","segs":{"j22a":["j22-whole",x0,y0,x1,y1],...}}   mm counted from the papyrus' own top left corner"""
import sys,subprocess,glob,cv2,numpy as np,json,os
RL=os.path.join(os.path.dirname(os.path.abspath(__file__)),'readlevel.py'); Q=json.load(open(sys.argv[1])); D,s,mm,O=Q['dir'],Q['scroll'],Q['mm'],Q['out']; os.makedirs(O,exist_ok=True); P=sys.argv[2]; b='['+''.join(sorted({d[0] for d in Q['depths']}))+'][' +''.join(sorted({d[1] for d in Q['depths']}))+']'
if '+' in b and '-' in b: b='[+-]['+b.split('][')[1]
for n,(j,x0,y0,x1,y1) in Q['segs'].items():
    if os.path.exists(O+n+'.read.pkl'): continue
    g=lambda e:f'{D}{s}__{j}__*__{e}__{b}.png'; F=sorted(glob.glob(g('rev'))); assert len(F)==2*len(Q['depths']),(j,len(F)); A=[cv2.imread(f,0) for f in F]; ok=np.min(A,0)>0; ox=np.flatnonzero(ok.any(0))[0]*mm; oy=np.flatnonzero(ok.any(1))[0]*mm
    subprocess.run([sys.executable,RL,'lay',O+n,'--rev',g('rev'),'--fwd',g('fwd'),'--mm',str(mm),'--line',f'{x0+ox},{y0+oy},{x1+ox},{y1+oy}'],capture_output=True)
    r=subprocess.run([sys.executable,RL,'read',O+n,P],capture_output=True,text=True); print(n,(x0,y0,x1,y1),r.stdout.strip().split('\n',1)[-1] if r.returncode==0 else r.stderr[-200:],flush=True)
print('done')
