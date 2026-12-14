"""Shared vector artwork for the IEEE article and the widescreen poster."""
from pathlib import Path
from statistics import mean
import json, math
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor, Color
from reportlab.lib.utils import simpleSplit

ROOT=Path(__file__).resolve().parent
import os
fonts=Path(os.getenv('FIG_FONT_DIR','/System/Library/Fonts'))
for idx,face in enumerate(['R','B','I']):
    fm.registerFont(TTFont(face,str(fonts/'Helvetica.ttc'),subfontIndex=idx))
for face,name in [('M','Times New Roman Italic'),('T','Times New Roman')]:
    fm.registerFont(TTFont(face,str(fonts/'Supplemental'/(name+'.ttf'))))
W,H=1200,718
ink='#102C45'; gray='#455F73'; base='#225A93'; pale='#E5EFF9'; white='#FFFFFF'
stop='#AE4226'; warm='#FCEADE'; green='#006D62'; mint='#DCF2EB'; divider='#B5C6CF'
purple='#65408C'; lilac='#F0EAF8'; ice='#F3F7FA'
def read(f):return json.loads((ROOT/f).read_text())
def dot(x,y,r,col):
    c.setFillColor(HexColor(col));c.circle(x,H-y,r,stroke=0,fill=1)
def rect(x,y,w,h,col,edge=None,r=0,lw=1.4):
    c.setFillColor(HexColor(col));c.setStrokeColor(HexColor(edge or col));c.setLineWidth(lw)
    c.roundRect(x,H-y-h,w,h,r,fill=1,stroke=int(bool(edge)))
def txt(x,y,s,size=17,font='R',col=ink,align='left',maxw=None):
    if '→' in s:
        left,right=s.split('→')
        gap=size*1.15
        boundary=x+fm.stringWidth(left,font,size)
        txt(x,y,left,size,font,col)
        path([(boundary,y-size*.32),(boundary+gap,y-size*.32)],col,1.5,True)
        txt(boundary+gap,y,right,size,font,col)
        return
    assert all(ord(char) in fm.getFont(font).face.charToGlyph for char in s),s
    length=fm.stringWidth(s,font,size)
    if maxw and length>maxw: raise ValueError((s,length,maxw))
    x-=length*{'left':0,'mid':.5,'right':1}[align]
    assert x>=-1 and x+length<=W+1,(s,x,length)
    c.setFillColor(HexColor(col)); c.setFont(font,size); c.drawString(x,H-y,s)
def mid(x,y,s,size=17,font='B',col=ink,maxw=None):txt(x,y,s,size,font,col,'mid',maxw)
def path(pts,col=gray,lw=1.8,arrow=False,dash=False):
    c.saveState();c.setStrokeColor(HexColor(col));c.setLineWidth(lw);c.setLineJoin(1)
    if dash:c.setDash([5,4])
    p=c.beginPath();p.moveTo(pts[0][0],H-pts[0][1])
    for x,y in pts[1:]:p.lineTo(x,H-y)
    c.drawPath(p)
    if arrow:
        x0,y0=pts[-2];a=math.atan2(y-y0,x-x0)
        p=c.beginPath();p.moveTo(x,H-y)
        for b in [a+.46,a-.46]:p.lineTo(x-9*math.cos(b),H-y+9*math.sin(b))
        p.close();c.setFillColor(HexColor(col));c.drawPath(p,stroke=0,fill=1)
    c.restoreState()
def arrow(x,y,u,v,col=gray):path([(x,y),(u,v)],col,2,True)
def node(x,y,w,s,fill=pale,col=base,size=17,h=32):
    rect(x,y,w,h,fill,col,5,1.3);mid(x+w/2,y+h/2+size*.34,s,size,'B',col,w-8)
def blend(v):
    a=HexColor('#EEF2F5');b=HexColor(stop if v>=0 else base);w=min(abs(v)/10,1)
    return Color(*[(1-w)*getattr(a,k)+w*getattr(b,k) for k in ('red','green','blue')])
def swatch(x,y,w,h,v):
    c.setFillColor(blend(v));c.rect(x,H-y-h,w,h,stroke=0,fill=1)
def label(x,y,letter,s):
    txt(x,y,letter,19,'B')
    txt(x+26,y,s,16.3,'B')
def chip(x,y,w,s,bg=pale,stroke=base,h=31,size=16):
    rect(x,y,w,h,bg,stroke,4,1.25)
    mid(x+w/2,y+h/2+size*.34,s,size,'B',ink,w-6)
def fork(x,y,dx,ys,col=base):
    path([(x,y),(dx-15,y)],col)
    path([(dx-15,min(*ys,y)),(dx-15,max(*ys,y))],col)
    dot(dx-15,y,3.5,col)
    for yy in ys:arrow(dx-15,yy,dx,yy,col)
def levels(x,y,values,stroke,fill,w=18,h=22):
    for i,color in enumerate(values):
        rect(x+i*(w+3),y,w,h,fill if color else white,stroke,2,1.2)

def snow(x,y,r=10):
    for i in range(6):
        a=i*math.pi/3;u,v=math.cos(a),math.sin(a)
        path([(x,y),(x+r*u,y+r*v)],base,1.7)
        for d in [-1,1]:
            path([(x+.55*r*u,y+.55*r*v),(x+r*(.79*u+d*.24*v),y+r*(.79*v-d*.24*u))],base,1.35)
def poly(pts,col):
    c.setFillColor(HexColor(col));p=c.beginPath();p.moveTo(pts[0][0],H-pts[0][1])
    for x,y in pts[1:]:p.lineTo(x,H-y)
    p.close();c.drawPath(p,stroke=0,fill=1)
def plus(x,y,col=ink):
    dot(x,y,10,col);dot(x,y,8.4,white)
    for a,b in [(5,0),(0,5)]:path([(x-a,y-b),(x+a,y+b)],col,1.6)
def mat(x,y,n,m,col,step=7,causal=False):
    for i in range(n):
        for j in range(m):
            if not causal or j<=i:rect(x+j*step,y+i*step,step-1,step-1,col if (i*3+j)%4 else divider)
colors=dict(a=base,b=green,c=ink,d=stop,e=purple)
def mark(x,y,k,r=11):
    dot(x,y,r,colors[k]);mid(x,y+5,k,16,'B',white)
def section(x,y,k,title):
    mark(x+12,y-6,k,12)
    txt(x+33,y,title,19,'B',colors[k])
def op(x,y,sign):
    dot(x,y,9,ink);dot(x,y,7.7,white);mid(x,y+5,sign,16,'B')
def vector(x,y,col):
    for i,c0 in enumerate([col,divider,col,col,divider,col]):rect(x+i*7,y,6,10,c0)
def wedge(x,y,w=24,h=14):
    for j,ax in enumerate([x,x+w+12]):
        l,r=(h,5) if not j else (5,h)
        poly([(ax,y-l),(ax+w,y-r),(ax+w,y+r),(ax,y+l)],green)
    arrow(x+w,y,x+w+12,y,green)
def lossrow(x,y,n,w,bg,edge,caption,c0):
    for i in range(n):
        rect(x+i*w,y,w-1,22,bg,edge,1,.6)
    sw=fm.stringWidth(caption,'B',14.5)
    rect(x+(w*n-sw)/2-3,y+1,sw+6,20,bg)
    mid(x+w*n/2,y+16,caption,14.5,'B',c0)
def draw(canvas):
    global c
    c=canvas;c.saveState()
    rect(0,0,W,H,white)
    section(4,24,'a','Existing model')
    c.drawImage(str(ROOT/'qwen-logo.png'),192,H-34,101,30,mask='auto')
    txt(285,24,'3-1.7B',17,'B')
    snow(387,18);txt(404,24,'Frozen decoder   × 28',16,'B',base)
    path([(1179,58),(1191,58),(1191,18),(618,18),(618,36),(146,36),(146,47)],base,1.5,True)
    rect(734,6,355,23,white);mid(911,24,'Append the next token until EOS or timeout',15,'B',base)
    txt(10,65,'… 1 + 201 = 202',18,'B')
    arrow(153,59,180,59)
    for i,col in enumerate((base,'#7495B1',base)):vector(187,42+i*12,col)
    arrow(238,59,275,59)
    mat(282,40,6,6,base,6,True)
    txt(329,65,'Attention',17,'B',base)
    arrow(416,59,475,59)
    for i in range(3):
        for j in range(4):path([(481,47+12*i),(510,41+12*j),(539,47+12*i)],divider,1)
        dot(481,47+12*i,3.8,base);dot(539,47+12*i,3.8,base)
    for i in range(4):dot(510,41+12*i,4,base)
    txt(552,65,'MLP',17,'B',base)
    arrow(603,59,678,59)
    txt(690,65,'LM head',17,'B')
    arrow(771,59,805,59)
    for i,w in enumerate([45,21,10,15,8]):rect(811,40+i*8,w,6,base)
    arrow(863,59,904,59)
    txt(915,64,'“But wait…”   →   keep thinking',17,'B',base)
    txt(915,92,'Then time runs out at token 2,048.',16,'B',stop)
    mid(74,94,'Reasoning prefix',15,'R',gray);mid(209,94,'Embedding',15,'R',gray)
    mid(365,94,'Q, K, V, O',15,'R',base);mid(527,94,'Gate, up, down',15,'R',base)
    mid(828,94,'Logits',15,'R',gray)
    path([(305,80),(305,105),(604,105),(604,80)],base,1.3)
    arrow(453,105,453,122,green)
    # Primary contribution. The gate multiplies the LoRA update only.
    rect(1,123,1198,328,'#F1FAF7',green,8,1.6)
    mark(22,146,'b',13)
    txt(45,154,'Our Gated Writer',24,'B',green)
    txt(271,153,'Gate only the LoRA update at all seven projections in every block.',18,'B')
    txt(1175,152,'Post-submission',15,'B',green,'right')
    path([(22,166),(1178,166)],'#A4CFC4',1.3)
    txt(21,190,'What changes inside a projection?',18,'B')
    mid(28,261,'x',21,'M')
    path([(43,254),(65,254),(65,218),(121,218)],base,1.9,True)
    dot(65,254,4,base)
    rect(125,202,125,33,pale,base,4)
    snow(142,218,9);txt(161,224,'Frozen',16,'B',base);txt(221,225,'W',19,'M',base)
    path([(251,218),(366,218),(366,241)],base,1.8,True)
    path([(65,254),(65,286),(100,286)],green,2,True)
    wedge(104,286,34,19)
    mid(116,292,'A',16,'M',white);mid(171,292,'B',16,'M',white)
    arrow(188,286,254,286,green)
    dot(270,286,15,green);mid(270,293,'×',21,'B',white)
    path([(286,286),(366,286),(366,266)],green,2,True)
    plus(366,254);arrow(377,254,407,254)
    mid(264,256,'Gate  g(j)',17,'B',green)
    arrow(270,259,270,271,green)
    mid(143,323,'Rank-16 LoRA',15.5,'B',green)
    txt(215,323,'New gate on this path only',15,'R',green)
    path([(429,178),(429,330)],'#A4CFC4',1.4)
    txt(450,190,'When does the writer turn on?',18,'B')
    txt(1177,190,'First suffix token at k = 6',16,'B',green,'right')
    for i in range(8):
        x=670+i*64
        mid(x,215,str(i+1),15.5,'B',green if i in [4,5] else gray)
    txt(450,215,'Token position',15.5,'R',gray)
    for y,label,start,col,bright,early,late in [
        (222,'Answer loss',5,ink,'#DDE5EC','Masked','Supervised'),
        (252,'Standard LoRA',0,stop,warm,'','Active at every position'),
        (282,'Our writer',4,green,mint,'Off  /  base KV','On  /  write suffix')]:
        txt(450,y+17,label,16,'B',col)
        if start:lossrow(638,y,start,64,white,divider,early,gray)
        lossrow(638+64*start,y,8-start,64,bright,col,late,col)
    path([(893,205),(893,247)],green,1.8,False,True)
    path([(893,278),(893,309)],green,1.8,False,True)
    path([(925,307),(925,320),(988,320),(988,307)],green,1.8,True)
    txt(639,327,'Position 5 predicts token 6.',16,'B',green)
    path([(22,339),(1178,339)],'#A4CFC4',1.3)
    snow(34,394,11)
    for i in range(3):mat(57+i*4,374+i*7,3,12,[divider,'#83ACC8',base][i],7)
    txt(168,389,'Base KV cache',17,'B',base)
    txt(168,410,'Through k − 2',16,'R',base)
    path([(303,395),(338,395),(338,368),(378,368)],base,2,True)
    path([(338,395),(338,421),(378,421)],green,2.2,True)
    dot(338,395,4,base)
    txt(389,374,'Solver',17,'B',base)
    txt(389,427,'Writer',17,'B',green)
    arrow(458,368,502,368,base);arrow(458,421,502,421,green)
    txt(517,374,'Keep LoRA off',16.5,'B',base)
    txt(517,427,'Enable LoRA',16.5,'B',green)
    arrow(679,368,714,368,base);arrow(679,421,714,421,green)
    txt(726,374,'Preserve original states',16.5,'B',base)
    txt(726,427,'Replay token k − 1',16.5,'B',green)
    arrow(930,368,968,368,base);arrow(930,421,968,421,green)
    txt(980,374,'Continue reasoning',17,'B',base)
    txt(980,427,'Draft from token k',17,'B',green)
    # Supporting studies are independent of the readout computation.
    section(4,481,'c','Submitted training objectives')
    mid(186,509,'Reasoning prefix',14.5,'B',base);mid(308,509,'Suffix',14.5,'B',green)
    path([(256,513),(256,575)],gray,1.2,False,True)
    for y,l,cap,bg,ed,co in [(519,'Suffix only','No loss',ice,divider,gray),(552,'PADT','Match base (KL)',pale,'#9BB8D6',base)]:
        txt(8,y+16,l,15.5,'B',stop if y==519 else green)
        lossrow(109,y,7,20.5,bg,ed,cap,co)
        lossrow(262,y,4,22,mint,'#90C6B7','Fit (CE)',green)
    txt(8,613,'CF-DPO',15.5,'B',purple)
    for j,y in enumerate([597,635]):
        txt(111,y+5,['Early','Ready'][j],14,'B',gray)
        for i in range(3):rect(159+i*7,y-6,5,12,purple)
        for branch,label0 in enumerate(['Continue','Stop']):
            yy=y-8+16*branch
            path([(181,y),(192,yy),(208,yy)],purple,1.35,True)
            chosen=branch==j
            txt(216,yy+5,label0,14.5,'B' if chosen else 'R',green if chosen else gray)
            if chosen:path([(297,yy),(301,yy+4),(310,yy-5)],green,2.5)
            else:
                for side in (-1,1):path([(299,yy+4*side),(307,yy-4*side)],stop,2)
    txt(8,679,'MATH accuracy   /   3 seeds',15,'R',gray)
    txt(8,705,'PADT  57.3%',16,'B',green);txt(173,705,'CF-DPO  55.3%',16,'B',purple)
    path([(370,466),(370,713)],divider,1)
    section(384,481,'d','What triggers a close?')
    txt(387,508,'Transfer the suffix-only adapter’s MLP 16 output.',15)
    for v in [0,50,100]:
        y=621-v*.93
        path([(429,y),(765,y)],divider,1)
        txt(418,y+5,str(v),14,'R',gray,'right')
    for i in range(5):mid(434+i*79,641,str(i*25)+'%',14,'R')
    for stem,col in [('okay_nl',stop),('okay_comma',base)]:
        data=read('fig1_data.json');pts=[]
        for i,key in enumerate(['base','quarter','half','threequarter','donor']):
            v=data[stem][i]
            pts.append((434+i*79,621-v*.93))
        path(pts,col,2.6,False,stem=='okay_comma')
        for x,y in pts:
            if stem=='okay_comma':rect(x-3,y-3,6,6,col)
            else:dot(x,y,4,col)
    txt(445,555,'Okay + newline',15,'B',stop);txt(758,531,'99',15,'B',stop)
    txt(586,608,'Okay + comma',15,'B',base);txt(761,622,'0',15,'B',base)
    mid(591,664,'Donor share   /   closes out of 100',15)
    txt(387,687,'Hard-100, newline   •   Swap MLP 14 alone',15)
    txt(765,687,'34',16,'B',stop,'right')
    txt(387,709,'Also restore base MLP 16',15)
    txt(765,709,'3',16,'B',base,'right')
    path([(791,466),(791,713)],divider,1)
    section(806,481,'e','Should we trust a draft?')
    txt(811,508,'Separate test with a fixed cue, no writer',15.5,'B',purple)
    txt(811,542,'Draft',16,'B');arrow(859,536,882,536,purple)
    txt(893,542,'Predict gain and cost',16,'B',purple)
    fork(1063,536,1090,[523,546,569,592],purple)
    for i,l in enumerate(['Commit','Continue','Verify','Restart']):txt(1097,529+23*i,l,15.5,'B')
    txt(811,574,'30 open dev traces',15,'B')
    txt(811,595,'at token 1,024',15,'R',gray)
    txt(811,630,'Commit',15.5,'B');txt(1105,630,'Continue',15.5,'B')
    rect(897,611,87,26,stop);rect(984,611,104,26,green)
    mid(940,630,'−5 lost',15,'B',white);mid(1036,630,'+6 fixed',15,'B',white)
    txt(810,660,'19 correct',16,'B');arrow(903,654,1079,654,purple);txt(1094,660,'20 correct',16,'B')
    txt(811,686,'Circle maximum   37 → 73',15.5,'B',green)
    txt(811,709,'Tetrahedron volume   150 → 300',15.5,'B',stop)
    c.restoreState()
if __name__=='__main__':
    pdf=Canvas(str(ROOT/'Figure_1.pdf'),pagesize=(W,H))
    pdf.setTitle('Learning to Stop | Figure 1');draw(pdf);pdf.showPage();pdf.save()
