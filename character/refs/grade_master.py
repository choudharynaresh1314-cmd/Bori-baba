import cv2, numpy as np, sys
src = cv2.imread('/home/claude/bori-baba/character/avatar_master.png')
sheet = cv2.imread('/home/claude/bori-baba/character/refs/sheet_official.png')
ref = sheet[0:430, 0:1536]                      # top row of full-body panels, labels excluded
def lab(i): return cv2.cvtColor(i, cv2.COLOR_BGR2LAB).astype(np.float32)
s, r = lab(src), lab(ref)
out = s.copy()
for c in range(3):
    sm, ss = s[...,c].mean(), s[...,c].std()
    rm, rs = r[...,c].mean(), r[...,c].std()
    out[...,c] = (s[...,c]-sm)*(rs/ss)+rm
strength = float(sys.argv[1]) if len(sys.argv)>1 else 0.8
out = s*(1-strength) + out*strength
res = cv2.cvtColor(np.clip(out,0,255).astype(np.uint8), cv2.COLOR_LAB2BGR)
cv2.imwrite('avatar_master_natural.png', res)
for name,i in [('master',s),('sheet',r),('graded',lab(res))]:
    print(name, [round(float(i[...,c].mean()),1) for c in range(3)], [round(float(i[...,c].std()),1) for c in range(3)])
# side-by-side: original | graded | sheet panel
h=900
def fit(i): return cv2.resize(i,(int(i.shape[1]*h/i.shape[0]),h))
panel = sheet[0:430, 0:360]
sbs = np.hstack([fit(src), np.full((h,12,3),20,np.uint8), fit(res), np.full((h,12,3),20,np.uint8), fit(panel)])
cv2.imwrite('compare.jpg', sbs, [cv2.IMWRITE_JPEG_QUALITY, 88])
