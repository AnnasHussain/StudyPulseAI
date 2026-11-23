"""Reproducible UCI-subset -> sklearn classifier -> standalone TFLite FlatBuffer exporter.
This environment has no TensorFlow or native LiteRT Python runtime; the generated
model graph is structurally checked and mathematics is verified in numpy.
The subset is 94 transcribed UCI Mathematics rows 24..117, CC BY 4.0.
Do not describe this as training on the entire 395-row original dataset.
"""
from pathlib import Path
import json, hashlib, struct
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'model_tools/uci_subset.csv'
ASSETS=ROOT/'app/src/main/assets'; ASSETS.mkdir(parents=True, exist_ok=True)
df=pd.read_csv(DATA)
assert len(df)==94 and list(df.uci_line)==list(range(24,118))
assert (df.studytime.between(1,4) & df.failures.between(0,4) & df.absences.between(0,93) & df.G1.between(0,20) & df.G2.between(0,20) & df.G3.between(0,20)).all()
# Exact order and fixed scaling must match the Android Java code.
columns=['studytime','failures','absences','G1','G2']
scale=np.array([4,4,93,20,20],dtype=np.float32)
X=df[columns].to_numpy(dtype=np.float32)/scale
Y=np.where(df.G3<10,0,np.where(df.G3<15,1,2))
train,test=train_test_split(np.arange(len(Y)),test_size=0.25,random_state=19,stratify=Y)
clf=LogisticRegression(C=15,solver='lbfgs',max_iter=3000,tol=1e-9)
clf.fit(X[train],Y[train])
pred=clf.predict(X[test]); accuracy=float(accuracy_score(Y[test],pred))
print('Held out:',len(test),'of',len(Y),'accuracy',accuracy)
print('Confusion matrix:',confusion_matrix(Y[test],pred).tolist())
print(classification_report(Y[test],pred,target_names=['Needs support','On track','Strong'],zero_division=0))
W=clf.coef_.astype('<f4'); bias=clf.intercept_.astype('<f4');assert W.shape==(3,5) and bias.shape==(3,)
class FB:
    def __init__(self): self.b=bytearray(b'\0\0\0\0TFL3')
    def align(self,n=4):
        while len(self.b)%n:self.b.append(0)
    def patch_u(self,pos,target):
        assert target>pos
        struct.pack_into('<I',self.b,pos,target-pos)
    def table(self, fields):
        # fields: dictionary slot -> ('u'|'int'|'byte'|'float', value or None)
        n=max(fields.keys())+1 if fields else 0
        self.align(4)
        vt=len(self.b);self.b.extend(struct.pack('<HH',4+2*n,4+4*n))
        for i in range(n):self.b.extend(struct.pack('<H',4+4*i if i in fields else 0))
        self.align(4);t=len(self.b);self.b.extend(b'\0'*(4+4*n))
        struct.pack_into('<i',self.b,t,t-vt)
        for i,(kind,val) in fields.items():
            p=t+4+4*i
            if kind=='u':
                if val is not None:self.patch_u(p,val)
            elif kind=='int':struct.pack_into('<I',self.b,p,val)
            elif kind=='byte':struct.pack_into('<B',self.b,p,val)
            elif kind=='float':struct.pack_into('<f',self.b,p,val)
            else:raise ValueError(kind)
        return t
    def vector_int(self,seq):
        self.align(4);p=len(self.b);self.b.extend(struct.pack('<I',len(seq)))
        for v in seq:self.b.extend(struct.pack('<i',v))
        return p
    def vec_refs(self,n):
        self.align(4);p=len(self.b);self.b.extend(struct.pack('<I',n));self.b.extend(b'\0'*(4*n));return p
    def setref(self,vector,i,target):self.patch_u(vector+4+4*i,target)
    def text(self,s):
        self.align(4);s=s.encode('utf8');p=len(self.b);self.b.extend(struct.pack('<I',len(s))+s+b'\x00');return p
    def bytesvec(self,data):
        # Force payload to 16-byte alignment required by TFLite Buffer schema.
        while (len(self.b)+4)%16: self.b.append(0)
        p=len(self.b);self.b.extend(struct.pack('<I',len(data)));self.b.extend(data);return p

fb=FB()
root=fb.table({0:('int',3),1:('u',None),2:('u',None),3:('u',None),4:('u',None)})
fb.patch_u(0,root)
codevec=fb.vec_refs(2);fb.patch_u(root+4+4*1,codevec)
for i,code in enumerate((9,25)):
    op=fb.table({0:('byte',code),2:('int',1),3:('int',code)})
    fb.setref(codevec,i,op)
sgvec=fb.vec_refs(1);fb.patch_u(root+4+4*2,sgvec)
sg=fb.table({0:('u',None),1:('u',None),2:('u',None),3:('u',None),4:('u',None)})
fb.setref(sgvec,0,sg)
tv=fb.vec_refs(5);fb.patch_u(sg+4,tv)
shapes=[[1,5],[3,5],[3],[1,3],[1,3]]
names=['student_features','weights','bias','logits','probabilities']
for i,shape in enumerate(shapes):
    t=fb.table({0:('u',None),1:('byte',0),2:('int',[0,1,2,0,0][i]),3:('u',None)})
    fb.setref(tv,i,t);fb.patch_u(t+4,fb.vector_int(shape))
    fb.patch_u(t+4+4*3,fb.text(names[i]))
fb.patch_u(sg+4+4*1,fb.vector_int([0]))
fb.patch_u(sg+4+4*2,fb.vector_int([4]))
ov=fb.vec_refs(2);fb.patch_u(sg+4+4*3,ov)
for i,(opcode,ins,outs,typ) in enumerate(((0,[0,1,2],[3],8),(1,[3],[4],9))):
    op=fb.table({0:('int',opcode),1:('u',None),2:('u',None),3:('byte',typ),4:('u',None)})
    fb.setref(ov,i,op);fb.patch_u(op+4+4,fb.vector_int(ins));fb.patch_u(op+4+4*2,fb.vector_int(outs))
    opt=fb.table({0:('float',1.0)} if i==1 else {})
    fb.patch_u(op+4+4*4,opt)
fb.patch_u(sg+4+4*4,fb.text('student_classifier'))
fb.patch_u(root+4+4*3,fb.text('UCI student Mathematics subset, 94 rows, logistic regression with softmax; educational demo'))
bv=fb.vec_refs(3);fb.patch_u(root+4+4*4,bv)
fb.setref(bv,0,fb.table({}))
for idx,payload in enumerate((W.tobytes(order='C'),bias.tobytes(order='C')),1):
    b=fb.table({0:('u',None)})
    fb.setref(bv,idx,b);fb.patch_u(b+4,fb.bytesvec(payload))
path=ASSETS/'student_performance.tflite';path.write_bytes(fb.b)
meta={
 'description':'Student performance category classification - experimental educational demonstrator',
 'source':'Cortez & Silva 2008, UCI Student Performance - Mathematics, https://doi.org/10.24432/C5TG7T',
 'license':'CC BY 4.0', 'subset':'Exactly original CSV record lines 24 to 117 inclusive, copied from public raw-file viewer; 94 rows (not all 395)',
 'training_count':len(train), 'held_out_count':len(test),'held_out_accuracy':accuracy,'confusion_matrix':confusion_matrix(Y[test],pred).tolist(),
 'random_state':19, 'features':columns, 'feature_scales':scale.tolist(),
 'input_shape':[1,5], 'input_dtype':'FLOAT32', 'output_shape':[1,3], 'output_dtype':'FLOAT32',
 'labels':['Needs Support','On Track','Strong Performance'], 'target_cutoffs':'G3: 0-9, 10-14, 15-20',
 'operators':['FULLY_CONNECTED v1','SOFTMAX v1'],
 'model_format':'TFLite FlatBuffer model schema v3 generated locally (not by TensorFlow converter)',
 'testing_limit':'No actual native LiteRT runtime or Android build/device testing in this environment. The held-out score is sklearn-only.',
 'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
}
(ASSETS/'model_info.json').write_text(json.dumps(meta,indent=2))
# Assert all FlatBuffer references and tensor metadata can be traversed.
b=path.read_bytes();u32=lambda p:struct.unpack_from('<I',b,p)[0]
i32=lambda p:struct.unpack_from('<i',b,p)[0];u16=lambda p:struct.unpack_from('<H',b,p)[0]
def fld(t,idx):
    vt=t-i32(t);assert 0<=vt<len(b)
    if (4+2*idx)>=u16(vt):return None
    off=u16(vt+4+2*idx);return t+off if off else None
def deref(pos):return pos+u32(pos)
def vec(pos):
    v=deref(pos);return [v+4+i*4 for i in range(u32(v))]
r=u32(0);assert b[4:8]==b'TFL3' and u32(fld(r,0))==3
sub=deref(vec(fld(r,2))[0]);tensor=[deref(i) for i in vec(fld(sub,0))]
assert len(tensor)==5
for obj,shape in zip(tensor,shapes):
    assert [i32(i) for i in vec(fld(obj,0))]==shape
    assert b[fld(obj,1)]==0 # FLOAT32
assert len(vec(fld(sub,3)))==2
assert len(vec(fld(r,4)))==3
print('FlatBuffer graph/tensors verified:',len(b),'bytes; SHA256',meta['sha256'])
# Confirm exported FLOAT32 weights reproduce the sklearn model via a separate numpy path.
manual=X[test] @ W.T+bias
p= np.exp(manual-manual.max(axis=1,keepdims=True));p/=p.sum(axis=1,keepdims=True)
assert np.max(np.abs(p-clf.predict_proba(X[test])))<1e-5
assert np.allclose(p.sum(axis=1),1,atol=1e-6)
print('NumPy parity test against sklearn predict_proba: PASSED (not native LiteRT).')
