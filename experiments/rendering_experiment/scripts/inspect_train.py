import sys, io, collections
import pandas as pd
from PIL import Image
import numpy as np
df = pd.read_parquet(sys.argv[1])
print(df.shape, df.columns.tolist())
print(df.id.head(5).tolist(), df.id.nunique())
r = df.iloc[0]
print(repr(r.question)); print(repr(r.answer)); print(repr(r.messages)[:600])
print(type(r.image), r.image.keys() if isinstance(r.image, dict) else None)
fmts = collections.Counter(); shapes = collections.Counter()
for i in range(0, len(df), 50):
    b = df.iloc[i].image['bytes']
    im = Image.open(io.BytesIO(b)); fmts[im.format]+=1; shapes[(im.size, im.mode)]+=1
print(fmts, shapes, df.iloc[0].image.get('path'))
a = np.array(Image.open(io.BytesIO(r.image['bytes'])))
print(a.shape, a.dtype, a.min(), a.max(), a.mean())
print(collections.Counter(i.rsplit('_',2)[1]+'_'+i.rsplit('_',2)[2] for i in df.id))
