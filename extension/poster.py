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
t(135,1160,'PADT and CF-DPO train separate adapters on the same verified traces. The bars in PADT illustrate next-token probabilities.',26,'T')
t(135,1189,'After submission, we traced premature closure, tested a Gated Writer and evaluated a separate policy on fixed-cue drafts.',26,'T')
box(1710,118,850,1350,ice)
box(1710,118,5,1350,divider)
head(170,'Two ways to teach stopping',ink)
t(1746,213,'PADT    Match the base on earlier tokens.',27,'B',green)
t(1746,309,'CF-DPO    Rank two endings of the same prefix.',27,'B',purple)
t(1746,416,'How do accuracy and cost change?',30,'B',ink)
for i,row in enumerate([['Method','MATH','Hard-100','Mean tokens'],['Base thinking','23%','14%','3,896'],['PADT','57.3%','21%','1,432'],['CF-DPO','55.3%','28%','3,514']]):
    y=459+i*40
    for x,label in zip([1746,2001,2171,2356],row):t(x,y,label,24,'B' if i!=1 else 'R',[gray,ink,green,purple][i])
box(1746,469,765,1,divider)
t(1746,621,'Strict accuracy at 2,048 (MATH) and 4,096 tokens (Hard-100).',24,'R',gray)
t(1746,653,'MATH adapters average 3 seeds. Tokens refer to Hard-100.',24,'R',gray)
box(1746,679,765,2,divider)
head(727,'Can one MLP trigger a close?',stop)
t(1746,767,'Suffix-only training solved 1/32 on dev. We used that adapter',25,'R')
t(1746,800,'as the donor. A close means </think> ranks first.',25,'R')
t(1746,847,'Hard-100   /   MLP 16   /   immediate closes out of 100',25,'B',stop)
def stroke(x,y,x2,y2,col,w=2):
    p.setStrokeColor(HexColor(col));p.setLineWidth(w);p.line(x,PH-y,x2,PH-y2)
for v in [0,50,100]:
    y=1027-v*1.49
    stroke(1810,y,2475,y,divider,1.4);t(1746,y+7,str(v),22,'R',gray)
for i in range(5):t(1803+159*i,1060,str(i*25)+'%',22,'R',gray)
for stem,col in [('okay_nl',stop),('okay_comma',base)]:
    data=read('fig1_data.json');pts=[]
    for i,key in enumerate(['base','quarter','half','threequarter','donor']):
        v=data[stem][i]
        pts.append((1815+i*159,1027-v*1.49))
    for a,b in zip(pts,pts[1:]):stroke(*a,*b,col,4)
    for x,y in pts:
        if col==base:box(x-5,y-5,10,10,col)
        else:p.setFillColor(HexColor(col));p.circle(x,PH-y,6,fill=1,stroke=0)
t(1832,917,'Okay + newline',24,'B',stop);t(2466,887,'99',24,'B',stop)
t(2207,1012,'Okay + comma',24,'B',base);t(2481,1033,'0',24,'B',base)
t(1974,1094,'Share of donor activation',24,'B')
t(1746,1133,'With “Okay” + newline, swapping MLP 14 gives 34 closes.',25,'R')
t(1746,1165,'Restoring base MLP 16 leaves 3. Longer prefixes can reverse the effect.',22,'R')
box(1746,1190,765,2,divider)
head(1237,'Can we trust a completed draft?',base)
t(1746,1280,'At token 1,024 the gated writer finished all 30 open dev',25,'R')
t(1746,1313,'traces. Only 20 answers were correct.',25,'R')
t(1746,1361,'Separate fixed-cue test   /   30 open dev traces',25,'B',purple)
t(1746,1415,'Commit 19',25,'B')
box(1906,1379,167,49,stop);box(2073,1379,200,49,green)
t(1938,1413,'−5 lost',25,'B',white);t(2100,1413,'+6 repaired',25,'B',white)
t(2303,1415,'Continue 20',25,'B')
box(36,1200,1644,2,divider)
t(40,1246,'How many answers are correct?',30,'B',base)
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
for e,y,s in zip(eqs.pages[:2],[230,328],[3.1,3.1]):
    page.merge_transformed_page(e,Transformation().scale(s).translate(tx=1746-3*s,ty=PH-y-(float(e.mediabox.height)-3)*s))
out=PdfWriter();out.add_page(page);out.add_metadata({'/Title':'Learning to Stop | Huang Yingtao | IERG5050'})
out.write(ROOT/'Learning_to_Stop_Poster.pdf')
