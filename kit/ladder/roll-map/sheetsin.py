"""Which part of which joined sheet lies in which window or column of the roll: sheetsin.py SCROLL POSDIR COLUMNS.csv OUT.csv"""
import sys,csv,numpy as np; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__))); from roll import Roll
sc,pd,cf,out=sys.argv[1:5]; R=Roll(sc,pd,()); C=[(int(r['column']),float(r['S_left_mm']),float(r['S_right_mm']),float(r['strength']),int(r['shuffles_as_good_of_40'])) for r in csv.DictReader(open(cf))]
w=csv.writer(open(out,'w')); w.writerow('set,sheet,cm2,column,x_from_mm_on_the_sheet,x_to_mm,height_low_mm,height_high_mm,S_at_left,S_at_right,lines_shown_in_that_column'.split(',')); n=0
for j in sorted(R.J,key=lambda q:int(q[1:])):
    S,z,ok=R.pos(j); S=np.asarray(S,float); W=ok.shape[1]; mm=.0376*2; a=ok.sum()*mm*mm/100; c=ok.sum(0)
    for k,l,r,st,q in C:
        t=(S<=l)&(S>=r)&(c>0)
        if c[t].sum()*mm*mm<20: continue
        x=np.flatnonzero(t); h=z[:,t][ok[:,t]]; w.writerow(['flat-6',j,round(a,1),k,round(x[0]*mm,1),round(x[-1]*mm,1),round(float(h.min()),1),round(float(h.max()),1),round(float(S[x[0]]),1),round(float(S[x[-1]]),1),'yes' if q==0 and st>=5 else '']); n+=1
print(n,'parts')
