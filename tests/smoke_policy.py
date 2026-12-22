"""CPU wiring test. Deliberately invalid fixed input on an already used pilot map."""
from experiments.training.evaluate import *
import os, tempfile
class Fake(Online):
 def __init__(self):
  from transformers import AutoTokenizer
  self.tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
 def gen(self,ps,kind,cap):
  if self.shared is not None:return super().gen(ps,kind,cap)
  self.i+=1
  text='<choice>NONE</choice>' if kind=='select' else '[]'
  ids=self.ids(ps[0]);out=self.tok.encode(text)
  self.usage[0]+=len(ids);self.usage[1]+=len(out)
  self.last=dict(req=self.i,context=self.context.copy(),prompt=ps[0],ids=ids,outids=out,kind=kind,cap=cap,text=text,finish='stop',seconds=0.,train=False)
  log(self.path/'calls.jsonl',**self.last)
  return [self.last]
if __name__=='__main__':
 home=P.cwd()
 with tempfile.TemporaryDirectory(dir=home) as tmp:
  os.chdir(tmp)
  for name in ['smoke','train1','train2','trainF1','trainF2']:
   P(name).symlink_to(home/('trainF1' if name=='trainF2' else name))
  rows=table(home/'reserved.csv')
  with open('reserved.csv','x') as f:
   w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader()
   w.writerow(dict(rows[0],split='test'));w.writerow(next(x for x in rows if x['split']=='train'))
  plan('dummy1',62261,1,'ABCD');plan('dummy2',62262,1,'BCD','dummy1')
  e=Fake()
  for name in ['dummy1','dummy2']:
   p=P(name)
   evaluate(e,p)
   assert paired.score(p,read(p/'locked.json')['lock_id'])['complete_cases']==1
  print('mock pipeline passed')
  os.chdir(home)
