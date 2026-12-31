"""does a stretch hold on each ink reader and on parts of the depths? python3 partseg.py DIR SCROLL mm sheet segname 'x0,y0,x1,y1' 'places' procs [PHRASE..]   (line in mm from the papyrus' own corner; laid with the same line each time)"""
import sys,glob,cv2,numpy as np,subprocess,os
RL=os.path.join(os.path.dirname(os.path.abspath(__file__)),'readlevel.py'); D,s,mm,j,n,line,at,P=sys.argv[1:9]; mm=float(mm); ph=sys.argv[9:]; O=D+'part/'; os.makedirs(O,exist_ok=True)
F=[f for f in glob.glob(f'{D}{s}__{j}__*__rev__*.png')]; ok=np.min([cv2.imread(f,0) for f in F],0)>0; ox=np.flatnonzero(ok.any(0))[0]*mm; oy=np.flatnonzero(ok.any(1))[0]*mm; x0,y0,x1,y1=[float(v) for v in line.split(',')]
V={'depth 0':'*__FACE__+0.png','0, 4, -4':'*__FACE__[+-][04].png','V3':'v3*__FACE__*.png','V5':'v5*__FACE__*.png'}
for nm,g in V.items():
    o=O+n+'_'+nm.replace(' ','').replace(',','_'); g=f'{D}{s}__{j}__'+g
    if not os.path.exists(o+'.read.pkl'):
        subprocess.run([sys.executable,RL,'lay',o,'--rev',g.replace('FACE','rev'),'--fwd',g.replace('FACE','fwd'),'--mm',str(mm),'--line',f'{x0+ox},{y0+oy},{x1+ox},{y1+oy}'],check=True,capture_output=True); subprocess.run([sys.executable,RL,'read',o,P],check=True,capture_output=True)
    r=subprocess.run([sys.executable,RL,'word',o,'0',at]+ph,capture_output=True,text=True).stdout.split('\n'); print(n,nm,'|',r[0].replace('Greek row, mirror, back ',''),'|',' ; '.join(x.strip()[:60] for x in r[4:] if x.strip()),flush=True)
