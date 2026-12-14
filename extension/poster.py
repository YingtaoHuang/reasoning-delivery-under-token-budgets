"""Run after compiling poster_math.tex and generating Figure_1.pdf."""
from fig1 import *
from io import BytesIO
from pypdf import PdfReader,PdfWriter,Transformation
PW,PH=2560,1540
buf=BytesIO()
p=Canvas(buf,pagesize=(PW,PH))
def box(x,y,w,h,color):
    p.setFillColor(HexColor(color));p.rect(x,PH-y-h,w,h,stroke=0,fill=1)
def t(x,y,s,n=26,f='R',color=ink,end=None):
    length=fm.stringWidth(s,f,n)
    if x+length>(end or PW-28):print('overflow',s,x+length)
    p.setFillColor(HexColor(color));p.setFont(f,n);p.drawString(x,PH-y,s)
def head(y,s,col=base):
    t(1746,y,s,34,'B',col)
def sub(y,s):
    t(1746,y,s,26)
box(0,0,PW,118,ink)
t(36,73,'Learning to Stop',59,'B',white)
t(555,71,'Delivering Answers from Reasoning Models Under Hard Token Budgets',37,'R',white,2200)
t(2220,51,'Huang Yingtao',30,'B',white)
t(2220,89,'IERG5050    /    Fall 2026',24,'R',mint)
t(40,171,'The model wrote 202, kept thinking and timed out. Can we teach it when to answer?',37,'B',ink,1690)
p.saveState();p.translate(58,PH-188-H*1.32);p.scale(1.32,1.32);draw(p);p.restoreState()
t(45,1160,'Fig. 1.',25,'B',ink)
t(135,1160,'The blue solver keeps its original reasoning states. Our Gated Writer (green) reads a draft at a checkpoint we supply.',26,'T')
t(135,1189,'The training objectives are from the submitted study. We added the writer, activation swaps and policy tests after submission.',26,'T')
box(1710,118,850,1350,ice)
box(1710,118,5,1350,divider)
head(173,'What did we change?',green)
sub(216,'We train the writer with the same gate used at readout.')
sub(253,'The frozen projection W stays active at every position.')
sub(368,'At k − 1, the adapter predicts the first suffix token k.')
sub(404,'The caller decides when to ask for a draft.')
t(1746,459,'Does adding a gate to an existing adapter work?',28,'B',green)
t(1746,498,'30 open dev traces at 1,024 tokens   /   64-token readout',24,'R',gray)
for i,(name,finish,correct) in enumerate([('Adapter and readout','Finished','Correct'),('Suffix only, always on','30','20'),('Same adapter, gate added','25','17'),('Trained and read with gate','30','20')]):
    y=544+40*i
    if i==3:box(1737,y-29,775,39,mint)
    for x,st in [(1746,name),(2220,finish),(2398,correct)]:
        t(x,y,st,25,'B' if i in (0,3) else 'R',green if i==3 else ink)
box(1746,553,765,1,divider)
sub(712,'The trained writer matches the always-on result while')
sub(748,'preserving the base prefix. It can still be wrong.')
box(1746,781,765,2,divider)
head(834,'Can we trigger a close?',stop)
sub(875,'Mix the failed adapter’s MLP 16 output with the base')
sub(909,'output at the last position. Keep input tokens fixed.')
sub(1014,'At full replacement, a newline gives 99 closes and a')
sub(1049,'comma gives 0. A close means </think> ranks first.')
box(1746,1085,765,2,divider)
head(1139,'Should we submit the draft?',purple)
sub(1181,'A separate policy uses a fixed cue to get a draft.')
sub(1219,'It weighs expected gain against extra tokens.')
t(1746,1372,'Policy vs continuation   /   99 open Hard-100 traces',26,'B',purple)
sub(1413,'At 1,024 tokens and λ = 0.1, both solve 19. The policy')
sub(1447,'uses 295 extra tokens on average vs 501 to continue.')
box(36,1200,1644,2,divider)
t(40,1246,'How many answers arrive?',30,'B',base)
t(40,1282,'MATH-500 subset   /   100 questions   /   2,048 tokens',23,'R',gray)
for i,(name,n,col) in enumerate([('Natural',23,base),('External cue',67,gray),('Direct',70,ink)]):
    y=1307+49*i
    t(40,y+22,name,25,'B',col)
    box(216,y,420,24,'#E5EDF2');box(216,y,n*4.2,24,col)
    t(650,y+22,str(n),25,'B',col)
box(758,1224,2,220,divider)
t(788,1246,'Where does the closing signal change?',30,'B',stop)
t(788,1282,'Change in close log odds after a donor swap   /   32 dev prefixes',23,'R',gray)
data=read('fig1_data.json')
for j,(name,key) in enumerate([('Attention','self_attn'),('MLP','mlp')]):
    y=1326+34*j
    t(788,y+24,name,23,'B')
    for i in range(28):
        v=data[key][i]
        x=907+i*27
        if not j and (i%2==0 or i==27):t(x+2,1317,str(i),20,'B' if i in (14,16) else 'R')
        p.setFillColor(blend(v));p.setStrokeColor(HexColor(ink));p.setLineWidth(2.4)
        p.rect(x,PH-y-31,25,31,fill=1,stroke=int(j and i in (14,16)))
t(788,1434,'−10',22,'B',base)
for i in range(100):
    p.setFillColor(blend((i-50)/5));p.rect(836+i*1.5,PH-1433,1.7,18,fill=1,stroke=0)
t(1002,1434,'+10 nats',22,'B',stop)
t(1127,1434,'MLP 16 alone triggers 30/32 closes.',23,'B',ink)
box(0,1468,PW,72,ink)
t(40,1515,'</think> ends reasoning. EOS ends output. Strict success requires a correct box and autonomous completion.',28,'B',white)
t(1770,1515,'External cues measure answer content separately.',28,'R',mint)
p.showPage();p.save()
page=PdfReader(buf).pages[0]
eqs=PdfReader(ROOT/'poster_math.pdf')
for e,y,s in zip([eqs.pages[i] for i in (3,2,4)],[277,938,1240],[3.35,3.4,2.9]):
    page.merge_transformed_page(e,Transformation().scale(s).translate(tx=1746-3*s,ty=PH-y-(float(e.mediabox.height)-3)*s))
out=PdfWriter();out.add_page(page);out.add_metadata({'/Title':'Learning to Stop | Huang Yingtao | IERG5050'})
out.write(ROOT/'Learning_to_Stop_Poster.pdf')
